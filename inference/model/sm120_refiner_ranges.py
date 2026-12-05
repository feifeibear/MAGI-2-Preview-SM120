"""BF16 range attention for the MAGI-2 refiner's immutable, FULL range metadata.

Combines disjoint K intervals for each Q group with one FP32 online softmax.
Overlapping/nonidentical Q ranges use the upstream generic fallback.
"""

from functools import lru_cache
import os
import numpy as np
import torch
import triton
import triton.language as tl


def build_schedule(q_ranges, k_ranges, n_q, n_k, block_m=64, longest_first=False):
    qr, kr = np.asarray(q_ranges, dtype=np.int32), np.asarray(k_ranges, dtype=np.int32)
    if qr.shape != kr.shape or qr.ndim != 2 or qr.shape[1] != 2 or not len(qr):
        return None
    if ((qr[:, 0] < 0) | (qr[:, 0] >= qr[:, 1]) | (qr[:, 1] > n_q)).any():
        return None
    if ((kr[:, 0] < 0) | (kr[:, 0] >= kr[:, 1]) | (kr[:, 1] > n_k)).any():
        return None
    order = np.lexsort((kr[:, 1], kr[:, 0], qr[:, 1], qr[:, 0]))
    qr = qr[order]
    kr = kr[order]
    first_q = np.r_[True, (qr[1:] != qr[:-1]).any(axis=1)]
    groups = qr[first_q]
    if (groups[1:, 0] < groups[:-1, 1]).any():
        return None
    # Adjacent K ranges merge exactly. Distinct original intervals may still
    # overlap; keep each such interval separate, as in the upstream reference.
    first_interval = first_q | np.r_[True, kr[1:, 0] != kr[:-1, 1]]
    interval_starts = np.flatnonzero(first_interval)
    interval_ends = np.r_[interval_starts[1:] - 1, len(kr) - 1]
    key_intervals = np.column_stack((kr[interval_starts, 0], kr[interval_ends, 1]))
    offsets = np.r_[np.flatnonzero(first_q[interval_starts]), len(key_intervals)].astype(np.int32)
    counts = (groups[:, 1] - groups[:, 0] + block_m - 1) // block_m
    group_ids = np.repeat(np.arange(len(groups), dtype=np.int32), counts)
    group_starts = np.cumsum(counts) - counts
    tile_in_group = np.arange(len(group_ids), dtype=np.int32) - np.repeat(group_starts, counts)
    query_tiles = np.column_stack(
        (
            groups[group_ids, 0] + tile_in_group * block_m,
            groups[group_ids, 1],
            offsets[group_ids],
            offsets[group_ids + 1],
        )
    )
    if longest_first:
        # Start expensive CTAs early, preserving key traversal order within every tile.
        prefix = np.r_[0, np.cumsum(key_intervals[:, 1] - key_intervals[:, 0], dtype=np.int64)]
        work = prefix[query_tiles[:, 3]] - prefix[query_tiles[:, 2]]
        query_tiles = query_tiles[np.argsort(-work, kind="stable")]
    return np.ascontiguousarray(query_tiles, dtype=np.int32), np.ascontiguousarray(
        key_intervals, dtype=np.int32
    )


@lru_cache(maxsize=2)
def _device_schedule(qr, kr, mask_types, n_q, n_k, longest_first):
    # The data proxy builds fresh immutable range tensors for each new mask.
    if mask_types is not None and bool(mask_types.any().item()):
        return None
    schedule = build_schedule(qr.cpu().numpy(), kr.cpu().numpy(), n_q, n_k, longest_first=longest_first)
    if schedule is None:
        return None
    return tuple(torch.from_numpy(x).to(qr.device) for x in schedule)


@triton.jit
def _range_attn(
    Q,
    K,
    V,
    META,
    RANGES,
    O,
    LSE,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tile, h = tl.program_id(0), tl.program_id(1)
    g = h // (HQ // HK)
    base = tl.load(META + tile * 4)
    q_end = tl.load(META + tile * 4 + 1)
    first = tl.load(META + tile * 4 + 2)
    last = tl.load(META + tile * 4 + 3)
    row = base + tl.arange(0, BM)
    d = tl.arange(0, D)
    q_offsets = (row * HQ + h)[:, None] * D + d[None, :]
    q = tl.load(Q + q_offsets, row[:, None] < q_end, other=0.0)
    max_log2 = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, D), 0.0, tl.float32)
    for r in range(first, last):
        lo = tl.load(RANGES + r * 2)
        hi = tl.load(RANGES + r * 2 + 1)
        for key_start in range(lo, hi, BN):
            col = key_start + tl.arange(0, BN)
            off = (col * HK + g)[:, None] * D + d[None, :]
            k = tl.load(K + off, col[:, None] < hi, other=0.0)
            scores = tl.dot(q, tl.trans(k)) * SCALE_LOG2
            scores = tl.where(col[None, :] < hi, scores, -float("inf"))
            mx = tl.maximum(max_log2, tl.max(scores, axis=1))
            backscale = tl.exp2(max_log2 - mx)
            p = tl.exp2(scores - mx[:, None])
            denom = denom * backscale + tl.sum(p, axis=1)
            v = tl.load(V + off, col[:, None] < hi, other=0.0)
            acc = acc * backscale[:, None] + tl.dot(p.to(tl.bfloat16), v)
            max_log2 = mx
    tl.store(O + q_offsets, (acc / denom[:, None]).to(tl.bfloat16), row[:, None] < q_end)
    tl.store(LSE + row * HQ + h, (tl.log2(denom) + max_log2) * 0.6931471805599453, row < q_end)


def refiner_range_attention(q, k, v, qr, kr, mask_types):
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if (
        q.shape[-1] != 128
        or k.shape != v.shape
        or k.shape[-1] != q.shape[-1]
        or q.shape[1] % k.shape[1]
    ):
        return None
    longest_first = os.getenv("MAGI2_SM120_REFINER_LONGEST_FIRST") == "1"
    schedule = _device_schedule(qr, kr, mask_types, q.shape[0], k.shape[0], longest_first)
    if schedule is None:
        return None
    query_tiles, key_ranges = schedule
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.zeros_like(q)
    lse = torch.zeros(q.shape[:2], dtype=torch.float32, device=q.device)
    _range_attn[(query_tiles.shape[0], q.shape[1])](
        q,
        k,
        v,
        query_tiles,
        key_ranges,
        out,
        lse,
        HQ=q.shape[1],
        HK=k.shape[1],
        D=q.shape[2],
        SCALE_LOG2=q.shape[2] ** -0.5 * 1.4426950408889634,
        BM=64,
        BN=64,
        num_warps=4,
        num_stages=2,
    )
    return out, lse
