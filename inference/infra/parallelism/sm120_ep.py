"""Skip wire payload for padded MoE heads. Keep the original EP group and expert owners."""

import torch
import torch.distributed as dist


def active_head_dispatch(x, group, heads_per_owner, exchange=dist.all_to_all_single):
    """Return all tokens for our real heads, or no rows on a dummy owner."""
    seq, heads, dim = x.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if heads % heads_per_owner:
        raise ValueError("Each active owner must hold a whole block of heads")
    active = heads // heads_per_owner
    send = x.view(seq, active, heads_per_owner, dim).permute(1, 0, 2, 3).contiguous()
    recv = x.new_empty((world * seq if rank < active else 0, heads_per_owner, dim))
    exchange(
        recv,
        send.view(-1, heads_per_owner, dim),
        output_split_sizes=[seq if rank < active else 0] * world,
        input_split_sizes=[seq] * active + [0] * (world - active),
        group=group,
    )
    return recv


def active_head_undispatch(x, group, local_tokens, num_heads, exchange=dist.all_to_all_single):
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    _, width, dim = x.shape
    active = num_heads // width
    recv = x.new_empty((active * local_tokens, width, dim))
    exchange(
        recv,
        x.contiguous(),
        output_split_sizes=[local_tokens] * active + [0] * (world - active),
        input_split_sizes=[local_tokens if rank < active else 0] * world,
        group=group,
    )
    return (
        recv.view(active, local_tokens, width, dim)
        .permute(1, 0, 2, 3)
        .contiguous()
        .view(local_tokens, num_heads, dim)
    )
