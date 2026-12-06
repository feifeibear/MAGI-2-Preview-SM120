"""SM120 NVFP4 FlashAttention backend for MAGI-2 Preview.

Wraps `flashinfer.nvfp4_attention_sm120` with:
  - Per-branch packed sequence slicing (`cu_seqlens`)
  - Automatic unpadded sequence length handling (`unpadded_k_len`)
  - Exact learned attention-sink integration via `return_lse=True`
  - Drop-in signature matching `MAGI-2-Preview-SM120`'s `sm120_preview_attention.BACKENDS`
"""

from __future__ import annotations

import torch


def nvfp4_sm120_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu: torch.Tensor,
    max_len: int,
    sink: torch.Tensor | None,
) -> torch.Tensor:
    """Compute varlen SM120 NVFP4 FlashAttention with optional per-head learned sink.

    Args:
        q, k, v: `[total_tokens, num_heads, head_dim]` BF16 tensors (`head_dim == 128`).
        cu: `[batch + 1]` int32 cumulative sequence lengths.
        max_len: maximum sequence length (kept for backend signature parity).
        sink: optional `[1, num_heads]` float32/bf16 learned attention sink logits.
    """
    from flashinfer.nvfp4_attention_sm120 import (
        nvfp4_attention_sm120_fwd,
        nvfp4_attention_sm120_quantize_qkv,
    )

    if sink is not None and sink.shape != (1, q.shape[1]):
        raise ValueError(f"Expected sink shape (1, {q.shape[1]}), got {tuple(sink.shape)}")

    boundaries = cu.tolist()
    outputs = []
    for start, end in zip(boundaries, boundaries[1:]):
        seq_len = end - start
        if seq_len <= 0:
            continue
        qb = q[start:end].transpose(0, 1).unsqueeze(0).contiguous()
        kb = k[start:end].transpose(0, 1).unsqueeze(0).contiguous()
        vb = v[start:end].transpose(0, 1).unsqueeze(0).contiguous()

        q_fp4, k_fp4, v_fp4_t, q_s, k_s, v_s_t, qk_corr = nvfp4_attention_sm120_quantize_qkv(
            qb, kb, vb, per_block_mean=True
        )
        res = nvfp4_attention_sm120_fwd(
            q_fp4,
            k_fp4,
            v_fp4_t,
            q_s,
            k_s,
            v_s_t,
            qk_corr,
            causal=False,
            per_block_mean=True,
            return_lse=(sink is not None),
            unpadded_k_len=seq_len,
        )
        if sink is not None:
            out_b, lse_b = res
            out_s = out_b[0, :, :seq_len, :].transpose(0, 1).contiguous()
            log_z = lse_b[0, :, :seq_len].transpose(0, 1).float()
            sink_f = sink.float()
            gate = torch.exp(log_z - torch.logaddexp(log_z, sink_f)).to(out_s.dtype)
            out_s.mul_(gate.unsqueeze(-1))
            outputs.append(out_s)
        else:
            outputs.append(res[0, :, :seq_len, :].transpose(0, 1).contiguous())
    return torch.cat(outputs, dim=0)
