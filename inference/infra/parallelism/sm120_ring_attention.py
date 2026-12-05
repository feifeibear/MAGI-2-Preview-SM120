"""Packed self-attention with Ulysses inside a row and KV circulation across rows."""

from functools import lru_cache
from itertools import accumulate
import os

import torch
import torch.distributed as dist

from .all_to_all_primitive import batch_scatter_head_gather_seqlen, scatter_seqlen_gather_head


@lru_cache(None)
def _groups(cp_group, u):
    ranks = dist.get_process_group_ranks(cp_group)
    rc, col = divmod(dist.get_rank(cp_group), u)
    row_ranks = ranks[rc * u : (rc + 1) * u]
    ring_ranks = ranks[col::u]
    # Rows are disjoint, then columns are disjoint. Other DP replicas can proceed
    # independently, including when their samples have different sequence lengths.
    row = dist.new_group(row_ranks, use_local_synchronization=True) if u > 1 else None
    ring = dist.new_group(ring_ranks, use_local_synchronization=True)
    # Initialize NCCL on every ring peer before the first potentially sparse P2P batch.
    dist.all_reduce(torch.zeros(1, device="cuda"), group=ring)
    return rc, col, row, ring, ring_ranks


def _partial(q, kv, backend, softcap):
    k, v = kv.unbind(0)
    if backend == "fa2":
        from flash_attn import flash_attn_func

        out, lse, _ = flash_attn_func(
            q[None], k[None], v[None], softcap=max(0.0, softcap), return_attn_probs=True
        )
        return out[0], lse[0].T
    if softcap > 0:
        raise ValueError(f"{backend} does not implement attention softcap")
    if backend in ("int8-qk-pv", "int8-qk-pv-smooth"):
        from inference.model.sm120_int8_attention import partial

        return partial(q, k, v, smooth=backend.endswith("-smooth"))
    if backend == "sage-int8-fp8":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        out, lse = sageattn_qk_int8_pv_fp8_cuda(
            q[None],
            k[None],
            v[None],
            tensor_layout="NHD",
            is_causal=False,
            qk_quant_gran="per_warp",
            smooth_k=True,
            pv_accum_dtype="fp32+fp16",
            return_lse=True,
        )
        return out[0], lse[0].T
    raise ValueError(f"Unsupported ring attention backend {backend!r}")


def _needed(origin, destinations, shards, branches):
    """Minimal contiguous source KV interval needed by any remaining consumer."""
    lo, hi = shards[origin : origin + 2]
    pieces = [
        (max(a, lo), min(b, hi))
        for a, b in zip(branches, branches[1:])
        if max(a, lo) < min(b, hi) and any(max(a, shards[r]) < min(b, shards[r + 1]) for r in destinations)
    ]
    return (pieces[0][0], pieces[-1][1]) if pieces else (lo, lo)


def _redistribute(x, old, new, rank, peers, group):
    """Exchange just the boundary tokens. Keep the local overlap on-device."""
    lo, hi = old[rank : rank + 2]
    a, b = new[rank : rank + 2]
    if old == new:
        return x
    out = x.new_empty((b - a, *x.shape[1:]))
    ops, sends = [], []
    for peer, global_rank in enumerate(peers):
        left, right = max(a, old[peer]), min(b, old[peer + 1])
        if left < right:
            dest = out[left - a : right - a]
            if peer == rank:
                dest.copy_(x[left - lo : right - lo])
            else:
                ops.append(dist.P2POp(dist.irecv, dest, global_rank, group))
        left, right = max(lo, new[peer]), min(hi, new[peer + 1])
        if left < right and peer != rank:
            sends.append(x[left - lo : right - lo].contiguous())
            ops.append(dist.P2POp(dist.isend, sends[-1], global_rank, group))
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()
    return out


def _cfg_partition(shards, branches):
    """Prefer whole CFG branches when their lengths approximately balance the rows."""
    cuts = [0, *(min(branches, key=lambda b: abs(b - x)) for x in shards[1:-1]), branches[-1]]
    balanced = all(
        cuts[r + 1] > cuts[r]
        and abs((cuts[r + 1] - cuts[r]) - (shards[r + 1] - shards[r])) <= (shards[r + 1] - shards[r]) // 8
        for r in range(len(shards) - 1)
    )
    return cuts if balanced else None


def _undo_ulysses(out, splits, u, col, group, compact):
    if u == 1:
        return out
    back = scatter_seqlen_gather_head(out.contiguous(), splits, group, async_op=False, compact=compact)
    return (
        back.reshape(u, splits[col], *out.shape[1:]).transpose(0, 1).reshape(splits[col], u * out.shape[1], out.shape[-1])
    )


def _cfg_attention(q, k, v, sink, softcap, branches, shards, aligned, row_id, col, u, ring, peers):
    from inference.model.magi2_preview import _varlen_func_with_sink_inference

    qkv = _redistribute(torch.stack((q, k, v), dim=1), shards, aligned, row_id, peers, ring)
    q, k, v = [x.contiguous() for x in qkv.unbind(1)]
    a, b = aligned[row_id : row_id + 2]
    boundaries = [x - a for x in branches if a <= x <= b]
    cu = torch.tensor(boundaries, device=q.device, dtype=torch.int32)
    longest = max(y - x for x, y in zip(boundaries, boundaries[1:]))
    local_sink = None if sink is None else sink.chunk(u, dim=1)[col].contiguous()
    y = _varlen_func_with_sink_inference(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=longest,
        max_seqlen_k=longest,
        softcap=softcap,
        sink=local_sink,
        sink_layout="sh",
    )
    return _redistribute(y, aligned, shards, row_id, peers, ring)


def ring_attention(q, k, v, cu, splits, cp_group, u, softcap, sink, backend="fa2", compact=False):
    size = dist.get_world_size(cp_group)
    if not (0 < u < size and size % u == 0 and q.shape[1] % u == 0 and q.shape == k.shape == v.shape):
        raise ValueError(
            "Ring attention requires U dividing CP and Q/K/V with the same head count divisible by U"
        )
    row_id, col, row_group, ring_group, peers = _groups(cp_group, u)
    ring_size = len(peers)
    local_splits = splits[row_id * u : (row_id + 1) * u]
    if u > 1:
        q, k, v = batch_scatter_head_gather_seqlen([q, k, v], local_splits, row_group, compact=compact)
    q = q.contiguous()
    shards = [0, *accumulate(sum(splits[i : i + u]) for i in range(0, size, u))]
    branches = [0, shards[-1]] if cu is None else cu.tolist()
    if branches[0] != 0 or branches[-1] != shards[-1]:
        raise ValueError("Packed sequence boundaries must cover the dispatched tokens")
    layout = os.getenv("MAGI2_SM120_RING_LAYOUT", "ring")
    if layout not in ("ring", "cfg"):
        raise ValueError(f"Unknown MAGI2_SM120_RING_LAYOUT={layout!r}")
    if layout == "cfg":
        aligned = _cfg_partition(shards, branches)
        if aligned is not None:
            y = _cfg_attention(
                q, k, v, sink, softcap, branches, shards, aligned, row_id, col, u, ring_group, peers
            )
            return _undo_ulysses(y, local_splits, u, col, row_group, compact)
    kv = torch.stack((k, v))
    q0, q1 = shards[row_id : row_id + 2]
    qpieces = [(max(a, q0), min(b, q1)) for a, b in zip(branches, branches[1:])]
    acc = [None] * len(qpieces)
    kv0 = q0
    for step in range(ring_size):
        owner = (row_id - step) % ring_size
        handles = []
        if step + 1 < ring_size:
            # Forward only KV ranges needed by a downstream row sharing a CFG
            # branch. A row without a matching query may still be a transit hop.
            destinations = [(row_id + t) % ring_size for t in range(1, ring_size - step)]
            a, b = _needed(owner, destinations, shards, branches)
            incoming_owner = (owner - 1) % ring_size
            c, d = _needed(incoming_owner, [(r - 1) % ring_size for r in destinations], shards, branches)
            recv = kv.new_empty((2, d - c, *kv.shape[2:]))
            ops = []
            send = None
            if b > a:
                send = kv[:, a - kv0 : b - kv0].contiguous()
                ops.append(dist.P2POp(dist.isend, send, peers[(row_id + 1) % ring_size], ring_group))
            if d > c:
                ops.append(dist.P2POp(dist.irecv, recv, peers[(row_id - 1) % ring_size], ring_group))
            if ops:
                handles = dist.batch_isend_irecv(ops)
        for i, ((qa, qb), a, b) in enumerate(zip(qpieces, branches, branches[1:])):
            ka, kb = max(a, kv0), min(b, kv0 + kv.shape[1])
            if qb <= qa or kb <= ka:
                continue
            y, z = _partial(q[qa - q0 : qb - q0], kv[:, ka - kv0 : kb - kv0], backend, softcap)
            if acc[i] is None:
                acc[i] = (y, z)
            else:
                prev, pz = acc[i]
                nz = torch.logaddexp(pz, z)
                acc[i] = (prev * (pz - nz).exp().unsqueeze(-1) + y * (z - nz).exp().unsqueeze(-1), nz)
        for h in handles:
            h.wait()
        if step + 1 < ring_size:
            kv, kv0 = recv, c
    result = torch.empty_like(q)
    log_sink = None if sink is None else torch.logsumexp(sink.float().chunk(u, dim=1)[col], dim=0)
    for (a, b), state in zip(qpieces, acc):
        if a >= b:
            continue
        y, z = state
        if log_sink is not None:
            y = y * torch.exp(z - torch.logaddexp(z, log_sink)).unsqueeze(-1)
        result[a - q0 : b - q0] = y
    return _undo_ulysses(result, local_splits, u, col, row_group, compact)
