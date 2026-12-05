"""SM120 inference pointwise paths preserving eager FP32 operation boundaries."""

import os
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _fmul(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fadd(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _square_kernel(X, S, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    tl.store(S + i, _fmul(x, x), i < N)


@triton.jit
def _scale_kernel(X, W, S, Y, N, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    w = tl.load(W + i % D).to(tl.float32)
    inv = tl.load(S + i // D, i < N, other=0)
    tl.store(Y + i, _fmul(_fmul(x, inv), _fadd(w, 1.0)), i < N)


def rms(x, w, eps, out_dtype):
    # Other shapes or runtime versions keep the path using PyTorch's own FP32 mean.
    if (
        os.environ.get("MAGI2_SM120_POINTWISE") == "exact-tree"
        and torch.__version__.split("+")[0] == "2.8.0"
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (12, 0)
        and x.is_contiguous()
        and w.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.shape[-1] in (128, 3072, 12288)
        and 16 <= x.numel() // x.shape[-1] <= 2**22
    ):
        from inference.model.sm120_torch28_rms import rms_tree

        return rms_tree(x, w, eps, out_dtype)

    q = torch.empty_like(x, dtype=torch.float32)
    y = torch.empty_like(x, dtype=out_dtype or x.dtype)
    if x.numel():
        g = (triton.cdiv(x.numel(), 512),)
        _square_kernel[g](x, q, x.numel(), 512)
        scale = torch.rsqrt(q.mean(-1, keepdim=True) + eps)
        _scale_kernel[g](x, w, scale, y, x.numel(), x.shape[-1], 512)
    return y


@triton.jit
def _swiglu(X, Y, N, ALPHA: tl.constexpr, LIMIT: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.minimum(tl.load(X + 2 * i, i < N, other=0).to(tl.float32), LIMIT)
    u = tl.maximum(-LIMIT, tl.minimum(tl.load(X + 2 * i + 1, i < N, other=0).to(tl.float32), LIMIT))
    sig = tl.div_rn(1.0, _fadd(1.0, libdevice.exp(-_fmul(g, ALPHA))))
    tl.store(Y + i, _fmul(_fmul(g, sig), _fadd(u, 1.0)), i < N)


def swiglu(x, alpha, limit, out_dtype):
    y = torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=out_dtype or x.dtype, device=x.device)
    if y.numel():
        _swiglu[(triton.cdiv(y.numel(), 512),)](x, y, y.numel(), alpha, limit, 512)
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
    F: tl.constexpr,
    CS: tl.constexpr,
    CD: tl.constexpr,
    SS: tl.constexpr,
    SD: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    d = i % D
    t = i // (H * D)
    a = tl.load(X + i, i < N, other=0).to(tl.float32)
    pair = tl.where(d < F, i + F, i - F)
    b = tl.load(X + pair, (i < N) & (d < 2 * F), other=0).to(tl.float32)
    c = tl.load(C + t * CS + (d % F) * CD, i < N, other=0).to(tl.float32)
    s = tl.load(S + t * SS + (d % F) * SD, i < N, other=0).to(tl.float32)
    out = _fadd(_fmul(a, c), _fmul(tl.where(d < F, -b, b), s))
    tl.store(Y + i, tl.where(d < 2 * F, out, a), i < N)


def rotate_to_bf16(x, cos, sin):
    _, _, h, d = x.shape
    y = torch.empty_like(x, dtype=torch.bfloat16)
    if x.numel():
        _rope[(triton.cdiv(x.numel(), 512),)](
            x,
            cos,
            sin,
            y,
            x.numel(),
            h,
            d,
            cos.shape[-1],
            cos.stride(-2),
            cos.stride(-1),
            sin.stride(-2),
            sin.stride(-1),
            512,
        )
    return y
