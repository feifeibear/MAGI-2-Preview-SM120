"""Synchronous FP8 all-to-all, with a shared exponent for each head vector."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _pack(X, P, rows, D: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    x = tl.load(X + r[:, None] * D + col[None, :], r[:, None] < rows, other=0.0).to(tl.float32)
    maximum = tl.max(tl.abs(x), axis=1)
    exponent = tl.minimum(
        tl.maximum(tl.ceil(tl.log2(tl.maximum(maximum, 1.0e-30) / 448.0)), -126.0), 127.0
    ).to(tl.int32)
    scale = tl.exp2(exponent.to(tl.float32))
    bits = (
        tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0)
        .to(tl.float8e4nv)
        .to(tl.uint8, bitcast=True)
    )
    row_bytes = D + 16
    tl.store(P + r[:, None] * row_bytes + col[None, :], bits, r[:, None] < rows)
    # Initialize padding too. All bytes in transit belong to this collective.
    extra = tl.arange(0, 16)
    metadata = tl.where(extra[None, :] == 0, exponent[:, None] + 126, 0).to(tl.uint8)
    tl.store(P + r[:, None] * row_bytes + D + extra[None, :], metadata, r[:, None] < rows)


@triton.jit
def _unpack(P, Y, rows, D: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    step = D + 16
    bits = tl.load(P + r[:, None] * step + col[None, :], r[:, None] < rows, other=0)
    exponent = tl.load(P + r * step + D, r < rows, other=126).to(tl.int32) - 126
    values = (
        bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        * tl.exp2(exponent.to(tl.float32))[:, None]
    )
    tl.store(Y + r[:, None] * D + col[None, :], values, r[:, None] < rows)


def fp8_all_to_all(output, tensor, **kwargs):
    if (
        kwargs.get("async_op", False)
        or tensor.dtype != torch.bfloat16
        or tensor.shape[-1] not in (128, 256)
    ):
        return dist.all_to_all_single(output, tensor, **kwargs)
    assert tensor.is_contiguous() and output.is_contiguous()
    dim = tensor.shape[-1]
    send = torch.empty((*tensor.shape[:-1], dim + 16), dtype=torch.uint8, device=tensor.device)
    receive = torch.empty((*output.shape[:-1], dim + 16), dtype=torch.uint8, device=output.device)
    rows = tensor.numel() // dim
    dest_rows = output.numel() // dim
    if rows:
        _pack[(triton.cdiv(rows, 16),)](tensor, send, rows, dim, 16)
    dist.all_to_all_single(receive, send, **kwargs)
    if dest_rows:
        _unpack[(triton.cdiv(dest_rows, 16),)](receive, output, dest_rows, dim, 16)
