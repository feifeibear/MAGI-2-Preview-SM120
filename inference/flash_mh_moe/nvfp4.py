"""SM120 native NVFP4 routed experts. The CUDA library uses CUTLASS v4.1 grouped GEMM."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def native_library():
    path = os.environ.get("MAGI2_NVFP4_LIBRARY")
    if not path:
        raise RuntimeError(
            "Set MAGI2_NVFP4_LIBRARY to the compiled nvfp4_grouped.cu shared library"
        )
    lib = ctypes.CDLL(path)
    lib.magi_nvfp4_workspace.argtypes = [ctypes.c_int] * 3
    lib.magi_nvfp4_workspace.restype = ctypes.c_size_t
    lib.magi_nvfp4_gemm.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 10
    lib.magi_nvfp4_gemm.restype = ctypes.c_char_p
    return lib


@triton.jit
def _swizzled_scale_offsets(row, block, K: tl.constexpr):
    # CUTLASS Sm1xxBlkScaledConfig<16>, K-major 128-row x 4-scale atom.
    return (
        (row // 128 * (K // 64) + block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + block % 4
    )


@triton.jit
def _quantize(values, global_scale, R: tl.constexpr, C: tl.constexpr):
    blocks = tl.reshape(values, (R, C // 16, 16))
    s = tl.minimum(tl.div_rn(tl.max(tl.abs(blocks), 2), 6.0 * global_scale), 448.0).to(
        tl.float8e4nv
    )
    dequant = s.to(tl.float32) * global_scale
    norm = tl.reshape(
        tl.div_rn(blocks, tl.where(dequant > 0.0, dequant, 1.0)[:, :, None]), (R, C)
    )
    low, high = tl.split(tl.reshape(norm, (R, C // 2, 2)))
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; cvt.u32.u8 $0, p; }",
        constraints="=r,f,f",
        args=[low, high],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    return packed, s.to(tl.uint8, bitcast=True)


@triton.jit
def _pack_weight(
    W,
    G,
    P,
    S,
    N: tl.constexpr,
    K: tl.constexpr,
    TOTAL_N: tl.constexpr,
    FIRST_N: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * C + tl.arange(0, C)
    vals = tl.load(W + expert * N * K + c[None, :] * N + r[:, None]).to(tl.float32)
    packed, scale = _quantize(vals, tl.load(G + expert), R, C)
    row = FIRST_N + r
    pair = tl.program_id(1) * (C // 2) + tl.arange(0, C // 2)
    tl.store(P + (expert * TOTAL_N + row[:, None]) * (K // 2) + pair[None, :], packed)
    b = tl.program_id(1) * (C // 16) + tl.arange(0, C // 16)
    s_offset = _swizzled_scale_offsets(row[:, None], b[None, :], K)
    tl.store(S + expert * tl.cdiv(TOTAL_N, 128) * 128 * (K // 16) + s_offset, scale)


def _pack_matrices(weights):
    # Input is checkpoint [expert,K,N], output holds [expert,N,K] in packed TN format.
    count, k, n = weights[0].shape
    if k % 64 or n % 16:
        raise ValueError("NVFP4 requires K divisible by 64 and N divisible by 16")
    if any(w.shape != (count, k, n) or not w.is_contiguous() for w in weights):
        raise ValueError("Expected matching contiguous checkpoint matrices")
    total_n = n * len(weights)
    packed = torch.empty(
        (count, total_n, k // 2), device=weights[0].device, dtype=torch.uint8
    )
    scales = torch.empty(
        (count, triton.cdiv(total_n, 128) * 128, k // 16),
        device=packed.device,
        dtype=torch.uint8,
    )
    # A single per-expert global for the concatenated gate/up matrix.
    maxima = [w.abs().amax((1, 2)).float() for w in weights]
    global_scale = torch.stack(maxima).amax(0).clamp_min_(1e-12).div_(6.0 * 448.0)
    for i, w in enumerate(weights):
        _pack_weight[(n // 16, k // 64, count)](
            w, global_scale, packed, scales, n, k, total_n, i * n, 16, 64
        )
    return packed, scales, global_scale


@torch.no_grad()
def pack_weights(gate, up, down):
    if torch.cuda.get_device_capability(gate.device) != (12, 0):
        raise RuntimeError("MAGI2_SM120_MOE=nvfp4 requires SM120")
    native_library()
    return _pack_matrices((gate, up)), _pack_matrices((down,))


@triton.jit
def _pack_routes(
    X,
    ORDER,
    OFFSETS,
    GLOBAL,
    P,
    S,
    ROWS,
    TOKENS,
    TOPK: tl.constexpr,
    GROUPS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    HIDDEN: tl.constexpr,
    STRIDE_T: tl.constexpr,
    STRIDE_H: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * C + tl.arange(0, C)
    valid = rows < ROWS
    # Binary search sorted CSR without creating a route-sized expert-id tensor.
    lo = tl.full((R,), 0, tl.int32)
    hi = tl.full((R,), GROUPS, tl.int32)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi + 1) // 2
        before = tl.load(OFFSETS + mid) <= rows
        lo = tl.where(before, mid, lo)
        hi = tl.where(before, hi, mid - 1)
    e = tl.minimum(lo, GROUPS - 1)
    start = tl.load(OFFSETS + e).to(tl.int32)
    if HIDDEN:
        base = rows.to(tl.int64) * (2 * K)
        gate = tl.minimum(
            tl.load(X + base[:, None] + c[None, :], valid[:, None], other=0.0).to(
                tl.float32
            ),
            7.0,
        )
        up = tl.load(X + base[:, None] + K + c[None, :], valid[:, None], other=0.0).to(
            tl.float32
        )
        val = (
            gate
            * tl.sigmoid(1.702 * gate)
            * (tl.minimum(tl.maximum(up, -7.0), 7.0) + 1.0)
        )
    else:
        slot = tl.load(ORDER + rows, valid, other=0) // TOPK
        index = slot % TOKENS * STRIDE_T + slot // TOKENS * STRIDE_H
        val = tl.load(X + index[:, None] + c[None, :], valid[:, None], other=0.0).to(
            tl.float32
        )
    packed, s = _quantize(val, tl.load(GLOBAL), R, C)
    pair = tl.program_id(1) * (C // 2) + tl.arange(0, C // 2)
    tl.store(
        P + rows.to(tl.int64)[:, None] * (K // 2) + pair[None, :],
        packed,
        valid[:, None],
    )
    b = tl.program_id(1) * (C // 16) + tl.arange(0, C // 16)
    sf_base = ((start + 127 * e) // 128 * 128).to(tl.int64) * (K // 16)
    sf_off = _swizzled_scale_offsets((rows - start)[:, None], b[None, :], K)
    tl.store(S + sf_base[:, None] + sf_off, s, valid[:, None])


@triton.jit
def _combine(
    Y,
    INV,
    PROBS,
    OUT,
    SEQ,
    HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, D)
    slot = ((rows % HEADS) * SEQ + rows // HEADS) * TOPK
    valid = rows < SEQ * HEADS
    acc = tl.full((R, D), 0.0, tl.float32)
    for i in tl.static_range(TOPK):
        j = tl.load(INV + slot + i, valid, other=0)
        p = tl.load(PROBS + j, valid, other=0.0)
        value = tl.load(
            Y + j.to(tl.int64)[:, None] * D + d[None, :], valid[:, None], other=0.0
        )
        acc += value.to(tl.float32) * p[:, None]
    tl.store(OUT + rows[:, None] * D + d[None, :], acc, valid[:, None])


def _routed_activation(x, order, offsets, seq, topk, k, hidden):
    rows, groups = order.numel(), offsets.numel() - 1
    packed = torch.empty((rows, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty(
        (triton.cdiv(rows + 127 * groups, 128) * 128, k // 16),
        device=x.device,
        dtype=torch.uint8,
    )
    # |SwiGLU7| <= 56. Its fixed second-level dequantization factor covers the full range.
    global_scale = (
        torch.full((), 56.0 / (6.0 * 448.0), device=x.device, dtype=torch.float32)
        if hidden
        else x.abs().amax().float().clamp_min_(1e-12).div_(6.0 * 448.0)
    )
    c = 128 if k % 128 == 0 else 64
    _pack_routes[(triton.cdiv(rows, 8), k // c)](
        x,
        order,
        offsets,
        global_scale,
        packed,
        scales,
        rows,
        seq,
        topk,
        groups,
        groups.bit_length(),
        k,
        c,
        8,
        hidden,
        x.stride(0),
        x.stride(1),
        num_warps=4,
    )
    return packed, scales, global_scale


def _gemm(a, b, offsets, workspace):
    packed, scales, gs = a
    weights, ws, wgs = b
    groups, n, half_k = weights.shape
    device = packed.device
    result = torch.empty((packed.shape[0], n), device=device, dtype=torch.bfloat16)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    ptrs = [
        v.data_ptr()
        for v in (offsets, packed, weights, scales, ws, gs, wgs, result, workspace)
    ]
    error = native_library().magi_nvfp4_gemm(
        groups,
        n,
        half_k * 2,
        device.index,
        sms,
        *ptrs,
        torch.cuda.current_stream(device).cuda_stream,
    )
    if error:
        raise RuntimeError("NVFP4 grouped GEMM: " + error.decode())
    return result


def routed_forward(x, probs, offsets, order, gate_up, down):
    seq, heads, dim = x.shape
    if not order.numel():
        return torch.zeros_like(x)
    if x.stride(-1) != 1 or offsets.dtype != torch.int64:
        raise ValueError(
            "Expected contiguous feature dimension and int64 route offsets"
        )
    topk = order.numel() // (seq * heads)
    width = down[0].shape[-1] * 2
    props = torch.cuda.get_device_properties(x.device)
    size = native_library().magi_nvfp4_workspace(
        offsets.numel() - 1, x.device.index, props.multi_processor_count
    )
    workspace = torch.empty(size, device=x.device, dtype=torch.uint8)
    a = _routed_activation(x, order, offsets, seq, topk, dim, False)
    pre = _gemm(a, gate_up, offsets, workspace)
    del a
    h = _routed_activation(pre, order, offsets, seq, topk, width, True)
    del pre
    y = _gemm(h, down, offsets, workspace)
    inverse = torch.empty_like(order, dtype=torch.int32)
    inverse.scatter_(
        0, order, torch.arange(order.numel(), device=x.device, dtype=torch.int32)
    )
    result = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _combine[(triton.cdiv(seq * heads, 8),)](
        y, inverse, probs, result, seq, heads, topk, dim, 8
    )
    return result
