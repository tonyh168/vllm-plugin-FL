"""Replace vLLM's DeepGEMM MQA-logits helpers with FlagGems Triton ones.

DSA sparse attention calls ``fp8_fp4_mqa_logits`` (contiguous prefill),
``fp8_fp4_paged_mqa_logits`` (paged decode) and
``get_paged_mqa_logits_metadata``.  The empty wheel has no DeepGEMM; FlagGems
ships Triton equivalents with the same semantics.  The varlen ``indices``
argument (capability 10 only) is accepted and ignored, matching the non-varlen
path.

Kill switch: ``FL_ILUVATAR_GEMS_DEEPGEMM=0``.
"""

import os
import sys

from ._fl_iluvatar_gate import iluvatar_active

_SWITCH = "FL_ILUVATAR_GEMS_DEEPGEMM"

_CONSUMERS = (
    "vllm.model_executor.layers.sparse_attn_indexer",
    "vllm_fl.models.hy_v4_flash.nvidia.compressed_indexer",
    "vllm.models.hy_v4.nvidia.compressed_indexer",
)


def _metadata(context_lens, block_size, num_sms, indices=None):
    from flag_gems.ops.get_paged_mqa_logits_metadata import (
        get_paged_mqa_logits_metadata,
    )

    return get_paged_mqa_logits_metadata(context_lens, block_size, num_sms)


def _paged_logits(*args, indices=None, **kwargs):
    from flaggems_vllm.ops.fp8_fp4_paged_mqa_logits import (
        fp8_fp4_paged_mqa_logits,
    )

    return fp8_fp4_paged_mqa_logits(*args, **kwargs)


def _logits(*args, **kwargs):
    from flaggems_vllm.ops.fp8_fp4_mqa_logits import fp8_fp4_mqa_logits

    return fp8_fp4_mqa_logits(*args, **kwargs)


def patch() -> bool:
    if not iluvatar_active():
        return False
    value = os.environ.get(_SWITCH, "1").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False

    import vllm.utils.deep_gemm as deep_gemm

    deep_gemm.get_paged_mqa_logits_metadata = _metadata
    deep_gemm.fp8_fp4_paged_mqa_logits = _paged_logits
    deep_gemm.fp8_fp4_mqa_logits = _logits

    # Patch consumers that already did ``from ... import name``.
    for name in _CONSUMERS:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        if hasattr(mod, "get_paged_mqa_logits_metadata"):
            mod.get_paged_mqa_logits_metadata = _metadata
        if hasattr(mod, "fp8_fp4_paged_mqa_logits"):
            mod.fp8_fp4_paged_mqa_logits = _paged_logits
        if hasattr(mod, "fp8_fp4_mqa_logits"):
            mod.fp8_fp4_mqa_logits = _logits
    print("[vllm_fl][iluvatar] DeepGEMM MQA logits -> FlagGems Triton")
    return True


patch()
