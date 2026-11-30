"""Bind vLLM's DSA sparse-MLA ops to FlagGems-vllm Triton on Iluvatar.

The empty vLLM wheel registers the ``_C`` / ``_C_cache_ops`` schemas used by
DeepSeek-V3.2 sparse attention but ships no kernels.  FlagGems-vllm provides
Triton implementations with identical signatures, and the Xing4.0-era pure
PyTorch gather fallback covers ``gather_and_maybe_dequant_cache``.

Also routes ``SparseAttnIndexer.forward_native`` through the CUDA path: its
upstream gate only accepts CUDA/ROCm/XPU/CPU, while Iluvatar uses the CUDA
dispatch key and the CUDA path only calls the custom ops bound here.  The
patch must wait until the module finishes importing, so it is installed as a
meta-path hook rather than done eagerly during plugin registration.

Kill switch: ``FL_ILUVATAR_DSA_OPS=0``.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys

import torch

from ._fl_iluvatar_gate import iluvatar_active

logger = logging.getLogger(__name__)

_SWITCH = "FL_ILUVATAR_DSA_OPS"
_INDEXER_MODULE = "vllm.model_executor.layers.sparse_attn_indexer"

# torch.library.Library 一旦被 GC，注册的 kernel 也会消失；必须持有引用。
_LIBS: dict[str, torch.library.Library] = {}
_PATCHED = False


def _lib(namespace: str) -> torch.library.Library:
    lib = _LIBS.get(namespace)
    if lib is None:
        lib = torch.library.Library(namespace, "FRAGMENT")
        _LIBS[namespace] = lib
    return lib


def _patch_indexer_class(module) -> bool:
    cls = getattr(module, "SparseAttnIndexer", None)
    if cls is None or getattr(cls, "_iluvatar_forward_native", False):
        return False

    def forward_native(self, hidden_states, q_quant, k, weights):
        return self.forward_cuda(hidden_states, q_quant, k, weights)

    forward_native._iluvatar_forward_native = True
    cls.forward_native = forward_native
    print("[vllm_fl][iluvatar] SparseAttnIndexer.forward_native -> forward_cuda")
    return True


class _PatchingLoader:
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch_indexer_class(module)


class _PatchingFinder(importlib.abc.MetaPathFinder):
    """Patch ``SparseAttnIndexer`` right after its module executes."""

    def __init__(self):
        self._busy = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _INDEXER_MODULE or self._busy:
            return None
        self._busy = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None:
                        spec.loader = _PatchingLoader(spec.loader)
                    return spec
            return None
        finally:
            self._busy = False


def _install_indexer_hook() -> bool:
    """Patch now if loaded, else as soon as the indexer module is imported."""
    module = sys.modules.get(_INDEXER_MODULE)
    if module is not None:
        return _patch_indexer_class(module)
    if any(isinstance(f, _PatchingFinder) for f in sys.meta_path):
        return True
    sys.meta_path.insert(0, _PatchingFinder())
    return True


def _patch_weak_ref() -> bool:
    """Bind ``_C::weak_ref_tensor`` to the Iluvatar borrowed-storage helper.

    The empty wheel registers only a CompositeImplicitAutograd placeholder that
    raises; PIECEWISE capture wraps every op argument with ``weak_ref_tensor``
    and would abort before the graph is built.
    """
    from vllm_fl.dispatch.backends.vendor.iluvatar.graph import (
        _weak_ref_iluvatar_tensor,
    )

    lib = _lib("_C")
    try:
        lib.impl("weak_ref_tensor", _weak_ref_iluvatar_tensor, "CUDA")
    except Exception as exc:
        logger.warning(
            "[vllm_fl][iluvatar] weak_ref_tensor impl not installed: %s", exc
        )
        return False
    print("[vllm_fl][iluvatar] _C.weak_ref_tensor -> borrowed-storage helper")
    return True


def _register(lib, name, fn) -> bool:
    try:
        lib.impl(name, fn, "CUDA")
        return True
    except Exception as exc:  # already registered / schema missing
        logger.warning("[vllm_fl][iluvatar] %s impl not installed: %s", name, exc)
        return False


def patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if not iluvatar_active():
        return False
    value = os.environ.get(_SWITCH, "1").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False

    from flaggems_vllm.ops.concat_and_cache_mla import concat_and_cache_mla
    from flaggems_vllm.ops.cp_gather_indexer_k_quant_cache import (
        cp_gather_indexer_k_quant_cache,
    )
    from flaggems_vllm.ops.indexer_k_quant_and_cache import indexer_k_quant_and_cache
    from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode
    from flaggems_vllm.ops.top_k_per_row_prefill import top_k_per_row_prefill

    from vllm_fl.ops.cache_ops_fallback import (
        gather_and_maybe_dequant_cache_fallback,
    )

    cache_lib = _lib("_C_cache_ops")
    core_lib = _lib("_C")

    impls = [
        (cache_lib, "concat_and_cache_mla", concat_and_cache_mla),
        (cache_lib, "indexer_k_quant_and_cache", indexer_k_quant_and_cache),
        (cache_lib, "cp_gather_indexer_k_quant_cache", cp_gather_indexer_k_quant_cache),
        (
            cache_lib,
            "gather_and_maybe_dequant_cache",
            gather_and_maybe_dequant_cache_fallback,
        ),
        (core_lib, "top_k_per_row_prefill", top_k_per_row_prefill),
        (core_lib, "top_k_per_row_decode", top_k_per_row_decode),
    ]
    installed = [name for lib, name, fn in impls if _register(lib, name, fn)]

    # ``vllm._custom_ops`` wrappers are late-bound on ``torch.ops``; rebinding
    # them keeps modules that captured the *wrapper* by value consistent too.
    import vllm._custom_ops as custom_ops

    custom_ops.concat_and_cache_mla = concat_and_cache_mla
    custom_ops.indexer_k_quant_and_cache = indexer_k_quant_and_cache
    custom_ops.cp_gather_indexer_k_quant_cache = cp_gather_indexer_k_quant_cache
    custom_ops.gather_and_maybe_dequant_cache = gather_and_maybe_dequant_cache_fallback
    custom_ops.top_k_per_row_prefill = top_k_per_row_prefill
    custom_ops.top_k_per_row_decode = top_k_per_row_decode

    if installed:
        print(
            "[vllm_fl][iluvatar] DSA ops -> FlagGems Triton: "
            + ", ".join(installed)
        )
    _install_indexer_hook()
    try:
        _patch_weak_ref()
    except Exception as exc:
        logger.warning("[vllm_fl][iluvatar] weak_ref patch failed: %s", exc)
    _PATCHED = bool(installed)
    return _PATCHED


patch()
