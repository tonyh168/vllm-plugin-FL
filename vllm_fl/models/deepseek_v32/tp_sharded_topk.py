# SPDX-License-Identifier: Apache-2.0
"""Distribute replicated BF16 indexer query rows inside the existing eager tail."""

import torch
import triton
import triton.language as tl


@triton.jit
def _write_round_robin_topk(
    gathered, output, rows_per_rank, output_row_stride,
    TOPK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gathered_row = (row % WORLD) * rows_per_rank + row // WORLD
    selected = tl.load(gathered + gathered_row * TOPK + column, column < TOPK, other=-1)
    tl.store(output + row * output_row_stride + column, selected, column < TOPK)


def sharded_paged_topk(q, cache, weights, metadata, output, topk, tp_group, paged_topk):
    """Write the same logical top-k order for each query row on every TP rank.

    The caller has already stored this batch's full local key cache and excluded
    device graph capture. TP ranks must share query order and logical KV contents.
    Local physical cache addresses may differ.
    """
    world = tp_group.world_size
    rank = tp_group.rank_in_group
    count = metadata.num_actual_tokens
    if world != 8 or not 256 <= count <= 4096 or topk != 2048:
        raise ValueError("Expected an eight-rank BF16 prefill indexer batch")
    if not 0 <= rank < world:
        raise ValueError("Invalid tensor-parallel rank")
    if output.dtype != torch.int32 or output.ndim != 2 or output.stride(1) != 1:
        raise ValueError("Expected an int32 indexer output with contiguous rows")
    if output.shape[0] < count or output.shape[1] != topk:
        raise ValueError("Indexer output shape does not match the batch")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Sharded BF16 indexer must run outside graph capture")

    # Interleave requests to balance causal context lengths across ranks.
    row_slice = slice(rank, count, world)
    rows_per_rank = triton.cdiv(count, world)
    tables = metadata.block_table.index_select(0, metadata.request_ids[row_slice].long())
    compact = count == 4096 and 2048 < metadata.max_seq_len <= 5120
    arguments = (
        q[row_slice], cache, weights[row_slice], metadata.context_lens[row_slice],
        tables, topk, metadata.max_seq_len,
    )
    selected = paged_topk(*arguments, compact_output=True) if compact else paged_topk(*arguments)
    if selected.shape[0] == rows_per_rank:
        local = selected
    else:
        local = selected.new_full((rows_per_rank, topk), -1)
        local[:selected.shape[0]].copy_(selected)
    # PCCL sees int32 payloads. Each word transports two signed int16 indices.
    if compact:
        if local.dtype != torch.int16 or not local.is_contiguous():
            raise RuntimeError("Packed gather requires contiguous signed int16 index rows")
        gathered = tp_group.all_gather(local.view(torch.int32), dim=0).view(torch.int16)
    else:
        gathered = tp_group.all_gather(local, dim=0)
    if gathered.shape != (world * rows_per_rank, topk) or not gathered.is_contiguous():
        raise RuntimeError("Unexpected tensor-parallel all-gather layout")
    _write_round_robin_topk[(count, triton.cdiv(topk, 256))](
        gathered, output, rows_per_rank, output.stride(0), topk, world, 256,
    )
