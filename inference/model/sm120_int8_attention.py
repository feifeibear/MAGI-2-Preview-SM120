"""SM120 attention using INT8 tensor-core QK and PV, with FP32 online softmax."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from inference.model.sm120_int8_projection import pack_rows


@triton.jit
def _pack_value(X, V, S, VSUM, N, H: tl.constexpr, D: tl.constexpr, B: tl.constexpr, U8: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    n = tile * B + tl.arange(0, B)
    d = tl.arange(0, D)
    offset = (n[:, None] * H + head) * D + d[None, :]
    x = tl.load(X + offset, n[:, None] < N, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12) / 127.0
    bits = libdevice.rint(tl.clamp(x / scale[None, :], -127.0, 127.0)).to(tl.int8)
    tl.store(V + offset, bits, n[:, None] < N)
    if U8:
        tl.store(VSUM + (tile * H + head) * D + d, tl.sum(bits.to(tl.int32), axis=0))
    tl.store(S + (tile * H + head) * D + d, scale)


@triton.jit
def _attend(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    VSUM,
    OUT,
    L,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    U8: tl.constexpr,
):
    tile, head = tl.program_id(0), tl.program_id(1)
    rows = tile * BM + tl.arange(0, BM)
    ds = tl.arange(0, D)
    qr = rows * H + head
    q = tl.load(Q + qr[:, None] * D + ds[None, :], rows[:, None] < M, 0)
    qs = tl.load(QS + qr, rows < M, 0)
    m = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    a = tl.full((BM, D), 0.0, tl.float32)
    for t in range(tl.cdiv(N, BN)):
        cols = t * BN + tl.arange(0, BN)
        kr = cols * H + head
        k = tl.load(K + kr[:, None] * D + ds[None, :], cols[:, None] < N, 0)
        ks = tl.load(KS + kr, cols < N, 0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        logits = qk * qs[:, None] * ks[None, :] * (1.4426950408889634 / tl.sqrt(float(D)))
        logits = tl.where(cols[None, :] < N, logits, -float("inf"))
        block_m = tl.max(logits, axis=1)
        new_m = tl.maximum(m, block_m)
        prev, curr = tl.exp2(m - new_m), tl.exp2(block_m - new_m)
        p = tl.exp2(logits - block_m[:, None])
        if U8:
            p8 = (libdevice.rint(255.0 * p) - 128.0).to(tl.int8)
        else:
            p8 = libdevice.rint(127.0 * p).to(tl.int8)
        v = tl.load(V + kr[:, None] * D + ds[None, :], cols[:, None] < N, 0)
        vs = tl.load(VS + (t * H + head) * D + ds)
        pv = tl.dot(p8, v, out_dtype=tl.int32)
        if U8:
            # Signed SM120 integer MMA represents uint8 probabilities around 128.
            pv += 128 * tl.load(VSUM + (t * H + head) * D + ds)[None, :]
            pscale = 1.0 / 255.0
        else:
            pscale = 1.0 / 127.0
        a = prev[:, None] * a + pv.to(tl.float32) * (curr * pscale)[:, None] * vs[None, :]
        denom = prev * denom + curr * tl.sum(p, axis=1)
        m = new_m
    tl.store(OUT + qr[:, None] * D + ds[None, :], a / denom[:, None], rows[:, None] < M)
    tl.store(L + qr, (m + tl.log2(denom)) * 0.6931471805599453, rows < M)


def partial(q, k, v, smooth=False):
    """Return unsunk BF16 output and FP32 natural-log partition [query, head]."""
    m, h, d = q.shape
    n = k.shape[0]
    if not (d == 128 and k.shape == v.shape == (n, h, d) and n > 0 and m > 0):
        raise ValueError("INT8 attention requires nonempty Q/K/V, equal heads and head_dim=128")
    bm, bn = 64, 64
    output_dtype = q.dtype
    if smooth:
        # Equalize each head channel before dynamic row quantization. Center K/V
        # separately per CFG branch / KV fragment, then restore the corresponding
        # Q·Kmean and Vmean before adding the sink or merging fragments.
        qf, kf = q.float(), k.float()
        kmean, vmean = kf.mean(0), v.float().mean(0)
        kf = kf - kmean
        balance = (
            (kf.abs().amax(0).clamp_min_(1e-8) / qf.abs().amax(0).clamp_min_(1e-8))
            .sqrt_()
            .clamp_(1 / 16.0, 16.0)
        )
        correction = (qf * kmean).sum(-1) * (d**-0.5)
        q, k, v = qf * balance, kf / balance, v.float() - vmean
    q8, qs = pack_rows(q.reshape(-1, d), 0)
    k8, ks = pack_rows(k.reshape(-1, d), 0)
    v = v.contiguous()
    v8 = torch.empty_like(v, dtype=torch.int8)
    vs = torch.empty((triton.cdiv(n, bn), h, d), dtype=torch.float32, device=q.device)
    vsum = torch.empty_like(vs, dtype=torch.int32) if smooth else vs
    _pack_value[(triton.cdiv(n, bn), h)](v, v8, vs, vsum, n, h, d, bn, smooth, num_warps=4)
    out = torch.empty((m, h, d), dtype=torch.float32 if smooth else output_dtype, device=q.device)
    lse = torch.empty((m, h), dtype=torch.float32, device=q.device)
    _attend[(triton.cdiv(m, bm), h)](
        q8, k8, v8, qs, ks, vs, vsum, out, lse, m, n, h, d, bm, bn, smooth, num_warps=4, num_stages=2
    )
    if smooth:
        out = (out + vmean).to(output_dtype)
        lse.add_(correction)
    return out, lse


def packed(q, k, v, cu, max_len, sink, smooth=False):
    offsets = cu.tolist()
    out = torch.empty_like(q)
    for a, b in zip(offsets, offsets[1:]):
        if a == b:
            continue
        y, log_z = partial(q[a:b], k[a:b], v[a:b], smooth=smooth)
        if sink is not None:
            log_sink = torch.logsumexp(sink.float(), dim=0)
            y.mul_(torch.exp(log_z - torch.logaddexp(log_z, log_sink)).unsqueeze(-1))
        out[a:b] = y
    return out
