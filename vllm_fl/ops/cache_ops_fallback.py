"""Fallback implementations for cache operations when C++ extensions are absent.

Pure PyTorch versions, used on platforms where vLLM's CUDA kernels are not
compiled (e.g. the Iluvatar empty wheel).  ``gather_and_maybe_dequant_cache``
is only reached on the chunked-prefill context path of sparse MLA.
"""

from typing import Optional

import torch

_FP8_CACHE_DTYPES = ("fp8", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla")


def gather_and_maybe_dequant_cache_fallback(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: Optional[torch.Tensor] = None,
) -> None:
    """Vectorized gather from paged KV cache into a contiguous destination.

    ``src_cache`` may be 3-D ``[num_blocks, block_size, entry]`` or 4-D with a
    singleton dim (``[num_blocks, block_size, 1, entry]``); both are flattened
    to ``[num_blocks, block_size, -1]`` here.
    """
    block_size = src_cache.size(1)
    src = src_cache.reshape(src_cache.size(0), block_size, -1)
    out = dst.reshape(dst.size(0), -1)

    batch_ids = token_to_seq[:num_tokens].to(torch.long)
    batch_starts = cu_seq_lens[batch_ids].to(torch.long)
    token_ids = torch.arange(num_tokens, device=src.device, dtype=torch.long)
    batch_offsets = token_ids - batch_starts
    if seq_starts is not None:
        batch_offsets = batch_offsets + seq_starts[batch_ids].to(torch.long)

    block_ids = torch.div(batch_offsets, block_size, rounding_mode="floor")
    slot_ids = batch_offsets % block_size
    physical_blocks = block_table[batch_ids, block_ids].to(torch.long)
    gathered = src[physical_blocks, slot_ids]

    if kv_cache_dtype in _FP8_CACHE_DTYPES:
        gathered = gathered.to(out.dtype) * scale.reshape(-1)[0]
    else:
        gathered = gathered.to(out.dtype)
    out[:num_tokens] = gathered


gather_and_maybe_dequant_cache = gather_and_maybe_dequant_cache_fallback
