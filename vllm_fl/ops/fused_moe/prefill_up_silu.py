"""Fuse the BF16 prefill gate/up projection, SiLU and activation write."""

import torch
import triton
import triton.language as tl
from flag_gems.runtime import device
from flaggems_vllm.runtime.backend._thead.ops.moe_down_mma import storage_spans_overlap


@triton.jit
def _prefill_up_silu(
    A, B, Output, Sorted, Experts, Padded, ROUTES: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PAIRED: tl.constexpr,
):
    group = tl.program_id(0)
    col_tile = tl.program_id(1)
    if group * BM >= tl.load(Padded):
        return

    positions = group * BM + tl.arange(0, BM)
    routes = tl.load(Sorted + positions).to(tl.int64)
    valid = (routes >= 0) & (routes < ROUTES)
    expert = tl.load(Experts + group).to(tl.int64)
    columns = col_tile * BN + tl.arange(0, BN)
    out_ptr = Output + routes[:, None] * 256 + columns[None, :]
    if expert == -1:
        tl.store(out_ptr, 0.0, valid[:, None])
        return

    k_offsets = tl.arange(0, BK)
    a_ptr = A + (routes[:, None] // 8) * 4096 + k_offsets[None, :]
    expert_ptr = B + expert * (512 * 4096)
    if PAIRED:
        pair_col = tl.arange(0, 2 * BN)
        channels = col_tile * BN + pair_col % BN + (pair_col // BN) * 256
        b_ptr = expert_ptr + channels[None, :] * 4096 + k_offsets[:, None]
        pair = tl.zeros((BM, 2 * BN), tl.float32)
        for _ in range(4096 // BK):
            a = tl.load(a_ptr, valid[:, None], other=0.0)
            b = tl.load(b_ptr)
            pair += tl.dot(a, b)
            a_ptr += BK
            b_ptr += BK
        gate, up = tl.split(tl.trans(tl.reshape(pair, (BM, 2, BN)), (0, 2, 1)))
    else:
        b_gate_ptr = expert_ptr + columns[None, :] * 4096 + k_offsets[:, None]
        b_up_ptr = b_gate_ptr + 256 * 4096
        gate = tl.zeros((BM, BN), tl.float32)
        up = tl.zeros((BM, BN), tl.float32)
        for _ in range(4096 // BK):
            a = tl.load(a_ptr, valid[:, None], other=0.0)
            gate += tl.dot(a, tl.load(b_gate_ptr))
            up += tl.dot(a, tl.load(b_up_ptr))
            a_ptr += BK
            b_gate_ptr += BK
            b_up_ptr += BK

    # Match the separate control's intermediate BF16 store before SiLU.
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16)
    activated = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
    tl.store(out_ptr, activated.to(tl.bfloat16), valid[:, None])


def supports(a, b, out, arrays, config):
    sorted_ids, experts, padded = arrays
    if sorted_ids is None or a.ndim != 2 or b.ndim != 3 or out.ndim != 2:
        return False
    rows, width = a.shape
    block_m = config.get("BLOCK_SIZE_M")
    return (
        device.vendor_name == "thead"
        and 65 <= rows <= 4096 and width == 4096
        and b.shape == (256, 512, 4096)
        and out.shape == (rows * 8, 256)
        and a.dtype == b.dtype == out.dtype == torch.bfloat16
        and a.device.type == "cuda"
        and all(t.is_contiguous() and t.device == a.device for t in (a, b, out, *arrays))
        and all(t.dtype == torch.int32 and t.ndim == 1 for t in arrays)
        and padded.numel() == 1
        and block_m in (32, 64, 128)
        and sorted_ids.numel() % block_m == 0
        and experts.numel() >= sorted_ids.numel() // block_m
        and config.get("BLOCK_SIZE_N") == 128 and config.get("BLOCK_SIZE_K") == 64
        and config.get("GROUP_SIZE_M") == 1 and config.get("SPLIT_K", 1) == 1
        and config.get("num_warps") in (4, 8) and config.get("num_stages") == 3
        and not config.get("SWAP_AB", False) and not config.get("PAIR_GATE_UP_DOT", False)
        and not any(storage_spans_overlap(t, out) for t in (a, b, *arrays))
    )


def prefill_up_silu(a, b, out, arrays, config, *, paired):
    if not supports(a, b, out, arrays, config):
        raise NotImplementedError("Expected the unquantized 810E prefill G1 layout")
    block_m = config["BLOCK_SIZE_M"]
    _prefill_up_silu[(arrays[0].numel() // block_m, 2)](
        a, b, out, *arrays, a.shape[0] * 8,
        block_m, 128, 64, paired,
        num_warps=config["num_warps"], num_stages=config["num_stages"],
    )
    return out
