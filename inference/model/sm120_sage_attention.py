"""SM120 SageAttention candidates, preserving both CFG branches and attention sinks."""

import torch


def _dense_call(q, k, v, sink, backend):
    # Inputs are [batch, seq, heads, dim]. Both APIs return natural-log LSE [B,H,S].
    if backend == "sage2-batched":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        out, lse = sageattn_qk_int8_pv_fp8_cuda(
            q,
            k,
            v,
            tensor_layout="NHD",
            is_causal=False,
            qk_quant_gran="per_warp",
            smooth_k=True,
            pv_accum_dtype="fp32+fp16",
            return_lse=True,
        )
    else:
        from sageattn3 import sageattn3_blackwell

        out, lse = sageattn3_blackwell(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=False,
            per_block_mean=(backend == "sage3-fp4"),
            return_lse=True,
        )
        out = out.transpose(1, 2)
    if sink is not None:
        log_z = lse.transpose(1, 2)
        factors = torch.exp(log_z - torch.logaddexp(log_z, sink))
        out.mul_(factors.unsqueeze(-1))
    return out


def sage_packed(q, k, v, cu, max_len, sink, backend):
    if backend not in ("sage2-batched", "sage3-fp4", "sage3-fp4-global"):
        raise ValueError(f"Unknown Sage backend {backend}")
    if q.shape != k.shape or k.shape != v.shape or q.shape[-1] != 128:
        raise ValueError("Equal Q/K/V [sequence, heads, 128] required")
    if sink is not None and sink.shape != (1, q.shape[1]):
        raise ValueError("Expected one shared sink logit per head")
    nseq = cu.numel() - 1
    # Every sequence length <= max_len. Equality of the sum proves all are equal.
    if q.shape[0] == nseq * max_len:
        shape = (nseq, max_len, *q.shape[1:])
        out = _dense_call(q.reshape(shape), k.reshape(shape), v.reshape(shape), sink, backend)
        return out.reshape_as(q).contiguous()
    offsets = cu.tolist()
    chunks = [
        _dense_call(q[None, a:b], k[None, a:b], v[None, a:b], sink, backend)[0]
        for a, b in zip(offsets, offsets[1:])
    ]
    return torch.cat(chunks, dim=0)
