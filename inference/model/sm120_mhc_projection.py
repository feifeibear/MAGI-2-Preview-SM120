"""BF16 activation, two-term BF16 weight representation and FP32 GEMM accumulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    X,
    HIGH,
    LOW,
    OUT,
    RMS,
    M,
    D: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK: tl.constexpr,
):
    part = tl.program_id(1)
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.arange(0, 32)
    reduced = tl.full((BLOCK_M, 32), 0.0, tl.float32)
    correction = tl.full((BLOCK_M, 32), 0.0, tl.float32)
    squares = tl.full((BLOCK_M, BLOCK_K), 0.0, tl.float32)
    for i in range(CHUNK // BLOCK_K):
        col = part * CHUNK + i * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(X + row[:, None] * D + col[None, :], row[:, None] < M, other=0.0)
        a = tl.load(HIGH + col[:, None] * N + n[None, :], n[None, :] < N, other=0.0)
        b = tl.load(LOW + col[:, None] * N + n[None, :], n[None, :] < N, other=0.0)
        reduced = tl.dot(x, a, reduced)
        correction = tl.dot(x, b, correction)
        xf = x.to(tl.float32)
        squares += xf * xf
    tl.store(
        OUT + (row[:, None] * SPLIT + part) * 32 + n[None, :],
        reduced + correction,
        row[:, None] < M,
    )
    tl.store(RMS + row * SPLIT + part, tl.sum(squares, axis=1), row < M)


@triton.jit
def _finish(
    X,
    RMS,
    OUT,
    M,
    D: tl.constexpr,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    EPS: tl.constexpr,
    BS: tl.constexpr,
    ROWS: tl.constexpr,
):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    s = tl.arange(0, BS)
    n = tl.arange(0, 32)
    part = tl.load(
        X + ((r[:, None, None] * SPLIT + s[None, :, None]) * 32 + n[None, None, :]),
        (s[None, :, None] < SPLIT) & (r[:, None, None] < M),
        other=0.0,
    )
    squares = tl.load(
        RMS + r[:, None] * SPLIT + s[None, :], (r[:, None] < M) & (s[None, :] < SPLIT), other=0.0
    )
    inv = tl.rsqrt(tl.sum(squares, axis=1) / D + EPS)
    tl.store(
        OUT + r[:, None] * N + n[None, :],
        tl.sum(part, axis=1) * inv[:, None],
        (r[:, None] < M) & (n[None, :] < N),
    )


def prepare(norm_weight, phi):
    merged = (1.0 + norm_weight.float().reshape(-1, 1)) * phi.float()
    high = merged.bfloat16().contiguous()
    low = (merged - high.float()).bfloat16().contiguous()
    return high, low


def project(x, weights, eps, chunk=1024, block_m=64, block_k=64, warps=4):
    m, d = x.shape
    n = weights[0].shape[1]
    splits = d // chunk
    assert d % chunk == 0 and n == 24 and x.dtype == torch.bfloat16
    part = torch.empty((m, splits, 32), device=x.device, dtype=torch.float32)
    rms = torch.empty((m, splits), device=x.device, dtype=torch.float32)
    y = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _partial[(triton.cdiv(m, block_m), splits)](
        x,
        *weights,
        part,
        rms,
        m,
        d,
        n,
        splits,
        block_m,
        block_k,
        chunk,
        num_warps=warps,
        num_stages=2,
    )
    _finish[(triton.cdiv(m, 4),)](
        part, rms, y, m, d, n, splits, eps, triton.next_power_of_2(splits), 4, num_warps=4
    )
    return y
