# SPDX-License-Identifier: Apache-2.0
"""Opaque BF16 indexer metadata/cache boundary for Thead PIECEWISE graph.

Only this existing eager attention tail is outside capture. Numerical work
still calls the same public APIs; cache/output mutation is explicit to Dynamo.
"""
import os

import torch
from vllm.forward_context import get_forward_context


_USE_TP_SHARDED_PREFILL = os.environ.get("VLLM_FL_PPU_TP_SHARDED_PREFILL", "0") == "1"
_sharded_prefill_reported = False
_partial_prefill_reported = False


def _supported_tp_group():
    from vllm.distributed.parallel_state import get_dcp_group, get_pp_group, get_tp_group

    # The experimental launcher pins local TP8/PP1 with both context parallel
    # sizes at one. Only a TP group that contains the entire process group
    # is eligible to enter the new collective.
    if (
        not torch.distributed.is_initialized()
        or torch.distributed.get_world_size() != 8
        or get_pp_group().world_size != 1
        or get_dcp_group().world_size != 1
    ):
        return None
    group = get_tp_group()
    return group if group.world_size == 8 else None


@torch.library.custom_op("vllm_fl::ppu_bf16_indexer", mutates_args=("cache", "output"))
def ppu_bf16_indexer(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor,
    cache: torch.Tensor, output: torch.Tensor,
    prefix: str, topk: int, max_model_len: int,
) -> None:
    from flaggems_vllm import qsa_store_cache_rows
    from .bf16_indexer import Bf16IndexerMetadata, paged_topk, _query_chunk_tokens

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("BF16 dynamic indexer must remain outside device graph capture")
    output[:q.shape[0]].fill_(-1)
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        _ = torch.empty((_query_chunk_tokens(max_model_len), max_model_len), dtype=torch.float32, device=q.device)
        return
    meta = metadata[prefix]
    if not isinstance(meta, Bf16IndexerMetadata):
        raise TypeError('PPU BF16 indexer received incompatible metadata')
    count = meta.num_actual_tokens
    qsa_store_cache_rows(cache.unsqueeze(2), meta.slot_mapping[:count], k[:count].contiguous())
    partial = 512 <= count < 4096 and 2048 < meta.max_seq_len <= 5120
    if _USE_TP_SHARDED_PREFILL and (count == 4096 or partial) and topk == 2048:
        group = _supported_tp_group()
        if group is not None:
            from .tp_sharded_topk import sharded_paged_topk

            sharded_paged_topk(q, cache, weights, meta, output, topk, group, paged_topk)
            global _sharded_prefill_reported
            if not _sharded_prefill_reported:
                print("Thead sharded BF16 indexer prefill hit", flush=True)
                _sharded_prefill_reported = True
            global _partial_prefill_reported
            if partial and not _partial_prefill_reported:
                print(f"Thead sharded BF16 indexer partial prefill hit count={count} context={meta.max_seq_len}", flush=True)
                _partial_prefill_reported = True
            return
    tables = meta.block_table.index_select(0, meta.request_ids[:count].long())
    selected = paged_topk(q[:count], cache, weights[:count], meta.context_lens[:count], tables, topk, meta.max_seq_len)
    output[:count].copy_(selected)
    return



@ppu_bf16_indexer.register_fake
def _fake(q, k, weights, cache, output, prefix, topk, max_model_len):
    # Explicit mutations carry dependencies; the caller returns its own buffer.
    return None
