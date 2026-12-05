"""Optional, inference-only SM120 self-attention backends for MAGI-2 Preview."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_attn_kernel(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    SINK,
    CU,
    OUT,
    SQ: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_SINK: tl.constexpr,
):
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin, end = tl.load(CU + batch), tl.load(CU + batch + 1)
    length = end - begin
    if block * BM >= length:
        return
    rows = block * BM + tl.arange(0, BM)
    columns = tl.arange(0, BN)
    d = tl.arange(0, DIM)
    qh = (begin + rows) * HEADS + head
    q = tl.load(Q + qh[:, None] * DIM + d[None, :], rows[:, None] < length, other=0.0)
    qs = tl.load(QS + qh, rows < length, other=0.0)
    v_scale = tl.load(VS + head)
    if USE_SINK:
        sink = tl.load(SINK + head)
        maximum = tl.full((BM,), 0, tl.float32) + sink * 1.4426950408889634
        denom = tl.full((BM,), 1.0, tl.float32)
    else:
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0.0, tl.float32)
    accum = tl.full((BM, DIM), 0.0, tl.float32)

    for start in range(0, length, BN):
        cols = start + columns
        kh = (begin + cols) * HEADS + head
        k = tl.load(K + kh[:, None] * DIM + d[None, :], cols[:, None] < length, other=0.0)
        ks = tl.load(KS + kh, cols < length, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * qs[:, None] * ks[None, :] * SQ
        scores = tl.where(cols[None, :] < length, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        prev_weight = tl.exp2(maximum - new_max)
        p = tl.exp2(scores - new_max[:, None])
        denom = prev_weight * denom + tl.sum(p, axis=1)

        v = tl.load(V + kh[:, None] * DIM + d[None, :], cols[:, None] < length, other=0.0)
        # A power-of-two multiplier retains small softmax probabilities in E4M3.
        pv = tl.dot((p * 256.0).to(tl.float8e4nv), v)
        accum = accum * prev_weight[:, None] + pv * (1.0 / 256.0)
        maximum = new_max

    result = accum * (v_scale / denom)[:, None]
    tl.store(OUT + qh[:, None] * DIM + d[None, :], result.to(tl.bfloat16), rows[:, None] < length)


def _quantize(x, dimensions):
    value = x.float()
    scale = value.abs().amax(dim=dimensions, keepdim=True).clamp_min_(1e-12) * (1.0 / 448.0)
    quantized = (value / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.contiguous()


def triton_fp8(q, k, v, cu, max_len, sink, block_m=64, block_n=64):
    if q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128:
        raise ValueError("The FP8 kernel expects equal Q/K/V shapes [sequence, heads, 128]")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("BF16 Q, K and V required")
    if sink is not None and sink.shape != (1, q.shape[1]):
        raise ValueError("Expected one shared sink per head")
    q8, qs = _quantize(q, (-1,))
    k8, ks = _quantize(k, (-1,))
    v8, vs = _quantize(v, (0, 2))
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    heads, dim = q.shape[1:]
    grid = (triton.cdiv(max_len, block_m), heads, cu.numel() - 1)
    _fp8_attn_kernel[grid](
        q8,
        k8,
        v8,
        qs,
        ks,
        vs,
        sink.contiguous() if sink is not None else vs,
        cu,
        out,
        SQ=dim**-0.5 * 1.4426950408889634,
        HEADS=heads,
        DIM=dim,
        BM=block_m,
        BN=block_n,
        USE_SINK=sink is not None,
        num_warps=4,
        num_stages=2,
    )
    return out


def sage_int8_fp8(q, k, v, cu, max_len, sink):
    from sageattention import sageattn_qk_int8_pv_fp8_cuda

    if sink is not None and sink.shape != (1, q.shape[1]):
        raise ValueError("Expected one shared sink per head")
    # Sage's SM120 CUDA backend accepts dense sequences. Process each packed CFG
    # branch separately to preserve sequence boundaries and the per-branch key mean.
    boundaries = cu.tolist()
    outputs = []
    for start, end in zip(boundaries, boundaries[1:]):
        out, lse = sageattn_qk_int8_pv_fp8_cuda(
            q[None, start:end],
            k[None, start:end],
            v[None, start:end],
            tensor_layout="NHD",
            is_causal=False,
            qk_quant_gran="per_warp",
            smooth_k=True,
            pv_accum_dtype="fp32+fp16",
            return_lse=True,
        )
        if sink is not None:
            log_z = lse[0].transpose(0, 1)
            out.mul_(torch.exp(log_z - torch.logaddexp(log_z, sink)).unsqueeze(-1))
        outputs.append(out[0])
    return torch.cat(outputs, dim=0)


from functools import partial
from inference.model.sm120_sage_attention import sage_packed

BACKENDS = {"triton-fp8": triton_fp8, "sage-int8-fp8": sage_int8_fp8}
for name in ("sage2-batched", "sage3-fp4", "sage3-fp4-global"):
    BACKENDS[name] = partial(sage_packed, backend=name)

from inference.model.sm120_int8_attention import packed as int8_qk_pv

BACKENDS["int8-qk-pv"] = int8_qk_pv
BACKENDS["int8-qk-pv-smooth"] = partial(int8_qk_pv, smooth=True)
