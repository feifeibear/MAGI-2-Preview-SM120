"""Chunked head exchange and optional expert intermediate-dimension parallelism."""
import torch
import torch.distributed as dist

from inference.infra.distributed import psm
from inference.infra.parallelism.sm120_ep import active_head_dispatch, active_head_undispatch


def _dispatch(module, piece, ep_group, exchange):
    # The active-only primitive also covers a fully populated group.
    dispatched = active_head_dispatch(piece, ep_group, module.local_num_heads, exchange)
    tp_group = module.expert_tp_group
    if tp_group is None:
        return dispatched
    full = dispatched.new_empty((dispatched.size(0) * dist.get_world_size(tp_group),
                                 *dispatched.shape[1:]))
    dist.all_gather_into_tensor(full, dispatched.contiguous(), group=tp_group)
    return full


def _return(module, partial, tokens, ep_group, exchange):
    tp_group = module.expert_tp_group
    if tp_group is not None:
        summed = partial.new_empty((partial.size(0) // dist.get_world_size(tp_group),
                                    *partial.shape[1:]))
        # Gate/up split their output width. Sum the matching down-projection partials.
        dist.reduce_scatter_tensor(summed, partial.contiguous(), group=tp_group)
        partial = summed
    return active_head_undispatch(partial, ep_group, tokens, module.num_heads, exchange)


def _compute(module, piece):
    if not module.has_real_moe_heads:
        return piece
    probs, indices = module._route(piece)
    return module._flash_forward(piece, probs, indices)


def parallel_experts(module, x_heads, exchange, chunks):
    """Dispatch each token chunk and return its routed outputs in input order."""
    ep_group = psm.get_parallel_group("ep")
    if x_heads.shape[0] <= 1 or chunks == 1:
        dispatched = _dispatch(module, x_heads, ep_group, exchange)
        partial = _compute(module, dispatched)
        return _return(module, partial, x_heads.size(0), ep_group, exchange)

    main = torch.cuda.current_stream(x_heads.device)
    comm = getattr(module, "_ep_exchange_stream", None)
    if comm is None:
        comm = torch.cuda.Stream(device=x_heads.device)
        module._ep_exchange_stream = comm
    comm.wait_stream(main)
    received = []
    with torch.cuda.stream(comm):
        for piece in x_heads.chunk(chunks):
            data = _dispatch(module, piece, ep_group, exchange)
            received.append((data, piece.size(0), comm.record_event()))
        x_heads.record_stream(comm)

    returned = []
    for piece, tokens, ready in received:
        main.wait_event(ready)
        piece.record_stream(main)
        partial = _compute(module, piece)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            partial.record_stream(comm)
            returned.append(_return(module, partial, tokens, ep_group, exchange))
    main.wait_stream(comm)
    for item in returned:
        item.record_stream(main)
    return torch.cat(returned, dim=0)
