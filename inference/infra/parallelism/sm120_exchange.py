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
    _store_vector(x, P, r, r < rows, D)


@triton.jit
def _store_vector(x, P, row, valid, D: tl.constexpr):
    col = tl.arange(0, D)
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
    tl.store(P + row[:, None] * row_bytes + col[None, :], bits, valid[:, None])
    # Initialize padding too. All bytes in transit belong to this collective.
    extra = tl.arange(0, 16)
    metadata = tl.where(extra[None, :] == 0, exponent[:, None] + 126, 0).to(tl.uint8)
    tl.store(P + row[:, None] * row_bytes + D + extra[None, :], metadata, valid[:, None])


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

@triton.jit
def _pack_qkv(Q, K, V, P, T, H: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
              QS: tl.constexpr, QH: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr,
              VS: tl.constexpr, VH: tl.constexpr, B: tl.constexpr):
    # One row is one head vector. Write directly to [peer, token, QKV, local_head, byte].
    row = tl.program_id(0) * B + tl.arange(0, B)
    part = tl.program_id(1)
    token = row // H
    head = row % H
    col = tl.arange(0, D)
    if part == 0:
        ptr = Q + (token * QS + head * QH)[:, None] + col[None, :]
    elif part == 1:
        ptr = K + (token * KS + head * KH)[:, None] + col[None, :]
    else:
        ptr = V + (token * VS + head * VH)[:, None] + col[None, :]
    valid = token < T
    x = tl.load(ptr, valid[:, None], other=0).to(tl.float32)
    dest = (((head // L) * T + token) * 3 + part) * L + head % L
    _store_vector(x, P, dest, valid, D)


@triton.jit
def _unpack_qkv(P, Q, K, V, N, L: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    part = tl.program_id(1)
    packed_row = ((row // L) * 3 + part) * L + row % L
    valid = row < N
    col = tl.arange(0, D)
    base = packed_row * (D + 16)
    bits = tl.load(P + base[:, None] + col[None, :], valid[:, None], other=0)
    exponent = tl.load(P + base + D, valid, other=126).to(tl.int32) - 126
    x = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.exp2(exponent.to(tl.float32))[:, None]
    if part == 0:
        ptr = Q
    elif part == 1:
        ptr = K
    else:
        ptr = V
    tl.store(ptr + row[:, None] * D + col[None, :], x, valid[:, None])


def exchange_qkv(inputs, split_sizes, group):
    """Fuse CP head permutation and FP8 packing, then unpack to three contiguous tensors."""
    peers = len(split_sizes)
    q, k, v = inputs
    tokens, heads, dim = q.shape
    local_heads = heads // peers
    send = torch.empty((peers * tokens, 3 * local_heads, dim + 16), dtype=torch.uint8, device=q.device)
    received = send.new_empty((sum(split_sizes), 3 * local_heads, dim + 16))
    if tokens:
        _pack_qkv[(triton.cdiv(tokens * heads, 16), 3)](
            q, k, v, send, tokens, heads, local_heads, dim, *q.stride()[:2],
            *k.stride()[:2], *v.stride()[:2], 16,
        )
    dist.all_to_all_single(received, send, output_split_sizes=split_sizes,
                           input_split_sizes=[tokens] * peers, group=group)
    outputs = [q.new_empty((sum(split_sizes), local_heads, dim)) for _ in inputs]
    rows = sum(split_sizes) * local_heads
    if rows:
        _unpack_qkv[(triton.cdiv(rows, 16), 3)](received, *outputs, rows, local_heads, dim, 16)
    return outputs
