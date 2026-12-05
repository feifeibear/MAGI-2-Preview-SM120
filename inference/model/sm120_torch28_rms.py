"""Torch 2.8 contiguous-row CUDA mean ordering for the three SM120 preview widths."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from inference.model.sm120_exact_pointwise import _fmul, _fadd


@triton.jit
def _row_norm(
    X,
    W,
    Y,
    M,
    D: tl.constexpr,
    EPS: tl.constexpr,
    LANES: tl.constexpr,
    ROWS: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, LANES)
    base = X + row[:, None] * D
    a = tl.full((ROWS, LANES), 0.0, tl.float32)
    b = tl.full((ROWS, LANES), 0.0, tl.float32)
    c = tl.full((ROWS, LANES), 0.0, tl.float32)
    e = tl.full((ROWS, LANES), 0.0, tl.float32)
    if D == 128:
        for j in tl.static_range(4):
            x = tl.load(base + lane[None, :] + j * 32, row[:, None] < M, other=0.0).to(tl.float32)
            a = _fadd(a, _fmul(x, x))
    else:
        for j in tl.static_range(D // (LANES * 4)):
            off = lane[None, :] * 4 + j * LANES * 4
            x0 = tl.load(base + off, row[:, None] < M, other=0.0).to(tl.float32)
            x1 = tl.load(base + off + 1, row[:, None] < M, other=0.0).to(tl.float32)
            x2 = tl.load(base + off + 2, row[:, None] < M, other=0.0).to(tl.float32)
            x3 = tl.load(base + off + 3, row[:, None] < M, other=0.0).to(tl.float32)
            a = _fadd(a, _fmul(x0, x0))
            b = _fadd(b, _fmul(x1, x1))
            c = _fadd(c, _fmul(x2, x2))
            e = _fadd(e, _fmul(x3, x3))
        a = _fadd(_fadd(_fadd(a, b), c), e)
    if LANES == 512:
        for shift in tl.static_range(4):
            ix = (lane ^ (256 >> shift))[None, :] + tl.zeros((ROWS, 1), tl.int32)
            a = _fadd(a, tl.gather(a, ix, 1))
    for shift in tl.static_range(5):
        ix = (lane ^ (1 << shift))[None, :] + tl.zeros((ROWS, 1), tl.int32)
        a = _fadd(a, tl.gather(a, ix, 1))
    s = tl.sum(tl.where(lane[None, :] == 0, a, 0.0), 1)
    scale = libdevice.rsqrt(_fadd(_fmul(s, 1.0 / D), EPS))
    dim = tl.arange(0, BD)
    vals = tl.load(base + dim[None, :], (row[:, None] < M) & (dim[None, :] < D), other=0.0).to(
        tl.float32
    )
    w = tl.load(W + dim, dim < D, other=0.0).to(tl.float32)
    tl.store(
        Y + row[:, None] * D + dim[None, :],
        _fmul(_fmul(vals, scale[:, None]), _fadd(w[None, :], 1.0)),
        (row[:, None] < M) & (dim[None, :] < D),
    )


def rms_tree(x, w, eps, out_dtype):
    d = x.shape[-1]
    m = x.numel() // d
    lanes = 512 if d == 12288 else 32
    rows = {128: 16, 3072: 2, 12288: 4}[d]
    y = torch.empty_like(x, dtype=out_dtype or x.dtype)
    _row_norm[(triton.cdiv(m, rows),)](
        x, w, y, m, d, eps, lanes, rows, triton.next_power_of_2(d), num_warps=8 if d == 12288 else 4
    )
    return y
