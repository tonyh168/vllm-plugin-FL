# SPDX-License-Identifier: Apache-2.0
"""Model-scoped PPU BF16 DSA plan; leave other models and platforms unchanged."""

from functools import wraps
import os

import torch
from vllm.platforms import current_platform

from vllm_fl.activation import (
    ActivationPlan,
    MoEDispatchDefaults,
    PendingPatch,
    bind_patches,
    register_plan_provider,
)

_FINGERPRINT = (
    "deepseek_v32_ppu_bf16_indexer_piecewise64_norm_cacheprefix_admission48_v4@vllm0.24"
    if os.environ.get("VLLM_FL_PPU_BF16_PIECEWISE_GRAPH", "0") == "1"
    else "deepseek_v32_ppu_bf16_indexer_long64_eval_v1@vllm0.24"
)


_INT8_W8A8 = False


def _restore_native_triton_scaled_mm():
    """Undo the FlagGems scaled_mm override for INT8.

    PPU FlagGems' scaled_mm implements FP8 only, so routing vLLM's
    triton_scaled_mm there makes every INT8 GEMM raise and fall back. vLLM's
    own pure-Triton INT8 kernel is the supported path on this platform.
    """
    import sys

    import vllm.model_executor.kernels.linear.scaled_mm.triton as mm_mod

    current = getattr(mm_mod, "triton_scaled_mm", None)
    original = getattr(current, "_fl_original", None)
    if original is None:
        return
    mm_mod.triton_scaled_mm = original
    for module in list(sys.modules.values()):
        if module is not None and getattr(module, "triton_scaled_mm", None) is current:
            module.triton_scaled_mm = original


def _enable_ppu_int8_routing():
    """Enable sunrise/PTPU native INT8 routing on PPU 810E.

    The plugin gates these patches on device_type == "ptpu", but PPU 810E
    reports device_type == "cuda", so compressed-tensors W8A8 never gets the
    Triton activation-quant / INT8 kernel routing.
    """
    from vllm_fl.dispatch.backends.vendor.sunrise.patches import patch_int8_native

    ok_kernel = patch_int8_native._register_oot_int8_kernel()
    ok_quant = patch_int8_native._patch_scaled_int8_quant()
    ok_moe_act = patch_int8_native._patch_moe_per_token_quant_int8()
    patch_int8_native._patch_int8_moe_oracle()
    patch_int8_native._ensure_dynamic_w8a8_quant_config()
    _restore_native_triton_scaled_mm()
    if not (ok_kernel and ok_quant and ok_moe_act):
        raise RuntimeError("PPU INT8 W8A8 routing could not be installed")


def _apply():
    if _INT8_W8A8:
        _enable_ppu_int8_routing()
    from vllm import _custom_ops
    from vllm.model_executor.models import deepseek_v2
    from vllm.model_executor.layers.attention import mla_attention
    from flaggems_vllm import concat_mla_q

    from .bf16_indexer import Bf16IndexerBackend, indexer_forward

    if os.environ.get("VLLM_FL_PPU_BF16_PIECEWISE_GRAPH", "0") == "1":
        # Register the public torch.library opaque metadata/cache boundary before
        # model tracing. Attention NEVER and communication exclusions stay active.
        from . import graph_boundary  # noqa: F401
        from vllm_fl.ops.layernorm import enable_ppu_graph_rms_norm

        enable_ppu_graph_rms_norm()

    original_cache = deepseek_v2.DeepseekV32IndexerCache

    class Bf16IndexerCache(original_cache):
        def __init__(self, head_dim, dtype, prefix, cache_config):
            if head_dim != 132 or dtype != torch.uint8:
                raise ValueError("Unsupported DeepSeek V3.2 indexer cache contract")
            super().__init__(128, torch.bfloat16, prefix, cache_config)

        def get_attn_backend(self):
            return Bf16IndexerBackend

    original_concat = _custom_ops.concat_mla_q

    @wraps(original_concat)
    def query_concat(q_nope, q_pe, q_out):
        return concat_mla_q(q_nope, q_pe, q_out)

    original_prefill = mla_attention.get_mla_prefill_backend

    @wraps(original_prefill)
    def prefill_backend(vllm_config):
        if vllm_config.attention_config.mla_prefill_backend is not None:
            return original_prefill(vllm_config)
        from .prefill import PpuMLAPrefillBackend

        return PpuMLAPrefillBackend

    entries = (
        (deepseek_v2, "DeepseekV32IndexerCache", Bf16IndexerCache),
        (deepseek_v2.Indexer, "forward", indexer_forward),
        (_custom_ops, "concat_mla_q", query_concat),
        (mla_attention, "get_mla_prefill_backend", prefill_backend),
    )
    bind_patches(
        [
            PendingPatch(
                target=f"{owner.__name__}.{attr}",
                owner=owner,
                attr=attr,
                replacement=replacement,
                pristine=getattr(owner, attr),
                fingerprint=_FINGERPRINT,
            )
            for owner, attr, replacement in entries
        ]
    )


def _attention(*, use_mla, use_sparse):
    if use_mla and use_sparse:
        return "vllm_fl.dispatch.backends.flaggems.impl.mla.FlagGemsSparseMLABackend"
    return None


def _provider(vllm_config):
    if os.environ.get("VLLM_FL_DEEPSEEK_V32_PPU_BF16", "0") != "1":
        return None
    model = getattr(vllm_config, "model_config", None)
    architectures = getattr(model, "architectures", ())
    if "DeepseekV32ForCausalLM" not in architectures:
        return None
    if getattr(current_platform, "vendor_name", None) != "thead":
        return None
    config = model.hf_config
    contract = (config.index_n_heads, config.index_head_dim, config.qk_rope_head_dim)
    if contract != (64, 128, 64) or model.dtype != torch.bfloat16:
        raise ValueError("PPU BF16 DSA pilot requires indexer H64/D128/RoPE64 and BF16")
    # Isolated long-context evaluation is opt-in, with independently validated
    # public long-sequence operators and the bounded8MiB indexer workspace.
    long_context = os.environ.get("VLLM_FL_PPU_BF16_LONG_CONTEXT_EVAL", "0") == "1"
    context_limit = 65536 if long_context else 8192
    quant = getattr(model, "quantization", None)
    int8_w8a8 = False
    if quant is not None:
        qc = getattr(model.hf_config, "quantization_config", None) or {}
        groups = qc.get("config_groups", {}) if isinstance(qc, dict) else {}
        int8_w8a8 = quant == "compressed-tensors" and any(
            (g.get("weights") or {}).get("type") == "int"
            and (g.get("weights") or {}).get("num_bits") == 8
            and (g.get("input_activations") or {}).get("type") == "int"
            and (g.get("input_activations") or {}).get("num_bits") == 8
            for g in groups.values()
        )
    if (quant is not None and not int8_w8a8) or not 1 <= model.max_model_len <= context_limit:
        raise ValueError(
            f"PPU BF16 DSA context requires BF16 or INT8 W8A8 weights, 1..{context_limit} tokens"
        )
    graph_enabled = os.environ.get("VLLM_FL_PPU_BF16_PIECEWISE_GRAPH", "0") == "1"
    long_admission_limit = 48 if graph_enabled else 32
    if (
        graph_enabled
        and not model.enforce_eager
        and 64 in (vllm_config.compilation_config.cudagraph_capture_sizes or ())
    ):
        long_admission_limit = 64
    if (
        long_context
        and vllm_config.scheduler_config.max_num_seqs > long_admission_limit
    ):
        raise ValueError(
            f"PPU BF16 DSA long-context evaluation permits at most{long_admission_limit} sequences"
        )
    if vllm_config.speculative_config is not None:
        raise ValueError("PPU BF16 DSA pilot requires no speculation")
    if not model.enforce_eager:
        if not graph_enabled:
            raise ValueError(
                "PPU BF16 DSA non-eager execution requires explicit PIECEWISE opt-in"
            )
        compilation = vllm_config.compilation_config
        graph_mode = compilation.cudagraph_mode
        required_splits = {
            "vllm::unified_mla_attention_with_output",
            "vllm::unified_mla_kv_cache_update",
            "vllm::unified_kv_cache_update",
            "vllm_fl::ppu_bf16_indexer",
            "vllm::all_reduce",
            "vllm::all_gather",
            "vllm::reduce_scatter",
            "_c10d_functional::all_reduce",
            "_c10d_functional::all_gather_into_tensor",
            "_c10d_functional::reduce_scatter_tensor",
            "_c10d_functional::wait_tensor",
        }
        if (
            int(compilation.mode) != 3
            or compilation.backend != "eager"
            or graph_mode is None
            or not graph_mode.has_piecewise_cudagraphs()
            or graph_mode.has_full_cudagraphs()
            or not required_splits.issubset(set(compilation.splitting_ops or ()))
        ):
            raise ValueError(
                "PPU BF16 DSA graph requires VLLM_COMPILE/PIECEWISE with indexer and TP collectives excluded"
            )
    global _INT8_W8A8
    _INT8_W8A8 = int8_w8a8
    ops = ("moe_align_block_size", "invoke_fused_moe_triton_kernel")
    return ActivationPlan(
        name="deepseek_v32_ppu_bf16",
        fingerprint=_FINGERPRINT,
        apply=_apply,
        attention_backend=_attention,
        moe_defaults=MoEDispatchDefaults(
            whitelist_ops=ops,
            per_op_order=tuple((name, ("flagos",)) for name in ops),
            required_impls=tuple((name, ("flagos",)) for name in ops),
        ),
    )


def register_deepseek_v32_ppu_support():
    register_plan_provider(_provider)
