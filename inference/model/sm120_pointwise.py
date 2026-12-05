"""BF16 preview pointwise kernels, including FP32 intermediate arithmetic."""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(X, Y, N, ALPHA: tl.constexpr, LIMIT: tl.constexpr, B: tl.constexpr):
    off = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.load(X + 2 * off, off < N, other=0).to(tl.float32)
    u = tl.load(X + 2 * off + 1, off < N, other=0).to(tl.float32)
    g = tl.minimum(g, LIMIT)
    u = tl.maximum(-LIMIT, tl.minimum(u, LIMIT))
    tl.store(Y + off, g * tl.sigmoid(ALPHA * g) * (u + 1.0), off < N)


def swiglu(x, alpha, limit, out_dtype):
    y = torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=out_dtype or x.dtype, device=x.device)
    if y.numel():
        _swiglu_kernel[(triton.cdiv(y.numel(), 512),)](
            x, y, y.numel(), alpha, limit, 512, enable_fp_fusion=False
        )
    return y


@triton.jit
def _rms_kernel(X, W, Y, N, D: tl.constexpr, EPS: tl.constexpr, R: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, K)
    mask = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + row[:, None] * D + col[None, :], mask, other=0).to(tl.float32)
    w = tl.load(W + col, col < D, other=0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    y = (x * rstd[:, None]) * (w[None, :] + 1.0)
    tl.store(Y + row[:, None] * D + col[None, :], y, mask)


def rms(x, weight, eps, out_dtype):
    d = x.shape[-1]
    rows = x.numel() // d
    batch = 8 if d <= 256 else 1
    y = torch.empty_like(x, dtype=out_dtype or x.dtype)
    if rows:
        _rms_kernel[(triton.cdiv(rows, batch),)](
            x,
            weight,
            y,
            rows,
            d,
            eps,
            batch,
            triton.next_power_of_2(d),
            num_warps=8 if d >= 8192 else 4,
            enable_fp_fusion=False,
        )
    return y


@triton.jit
def _rope(
    X,
    C,
    S,
    Y,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    FREQ: tl.constexpr,
    CS: tl.constexpr,
    CD: tl.constexpr,
    SS: tl.constexpr,
    SD: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    t = row // H
    i = tl.arange(0, K)
    mask = (row[:, None] < N) & (i[None, :] < D)
    val = tl.load(X + row[:, None] * D + i[None, :], mask, other=0).to(tl.float32)
    paired = tl.where(i < FREQ, i + FREQ, i - FREQ)
    other = tl.load(
        X + row[:, None] * D + paired[None, :],
        (row[:, None] < N) & (i[None, :] < (2 * FREQ)),
        other=0,
    ).to(tl.float32)
    freq = i % FREQ
    cosine = tl.load(C + t[:, None] * CS + freq[None, :] * CD, row[:, None] < N, other=0).to(
        tl.float32
    )
    sine = tl.load(S + t[:, None] * SS + freq[None, :] * SD, row[:, None] < N, other=0).to(
        tl.float32
    )
    rotated = val * cosine + tl.where(i[None, :] < FREQ, -other, other) * sine
    y = tl.where(i[None, :] < 2 * FREQ, rotated, val)
    tl.store(Y + row[:, None] * D + i[None, :], y, mask)


def rotate_to_bf16(x, cos, sin):
    _, s, h, d = x.shape
    y = torch.empty_like(x, dtype=torch.bfloat16)
    if s:
        _rope[(triton.cdiv(s * h, 8),)](
            x,
            cos,
            sin,
            y,
            s * h,
            h,
            d,
            cos.shape[-1],
            cos.stride(-2),
            cos.stride(-1),
            sin.stride(-2),
            sin.stride(-1),
            8,
            triton.next_power_of_2(d),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return y
