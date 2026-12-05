"""Sample one complete 40-layer forward, without barriers within a layer."""
import json
import os
from collections import defaultdict
from functools import wraps
from pathlib import Path
import torch
import torch.distributed as dist


def install(sampler, out_path, selected_forward):
    from inference.model import magi2_preview as preview

    state={"step":0,"active":False}
    events=defaultdict(list)

    def wrap(obj, name, bucket):
        fn=getattr(obj, name)
        @wraps(fn)
        def timed(*args, **kwargs):
            if not state["active"]:
                return fn(*args,**kwargs)
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            result=fn(*args,**kwargs)
            b.record()
            events[bucket].append((a,b))
            return result
        setattr(obj, name, timed)

    for method, bucket in (
        ("_forward_mhc_pre_attn","mhc_before_attention"),
        ("_forward_mhc_attn_to_mlp","mhc_between"),
        ("_forward_mhc_post_mlp","mhc_after_mlp"),
    ):
        wrap(preview.TransformerLayer,method,bucket)
    wrap(preview.Attention,"forward","attention_total")
    for attention in (module for module in sampler.model.modules() if isinstance(module, preview.Attention)):
        wrap(attention.linear_qkv, "forward", "attention_qkv_projection")
        wrap(attention.linear_proj, "forward", "attention_output_projection")
    wrap(preview.MLP,"forward","dense_mlp_total")
    wrap(preview.MultiHeadMoELayer,"forward","moe_layer_total")
    wrap(preview.CoreMultiHeadMoE,"_forward_impl","routed_branch")
    wrap(preview.CoreMultiHeadMoE,"_route","router_scores_topk")
    wrap(preview.CoreMultiHeadMoE,"_flash_forward","sort_and_experts")
    wrap(preview.MultiHeadMoELayer,"_shared_expert_forward","shared_experts")
    wrap(preview,"_flash_attn_with_sink_impl","attention_plus_cp")
    wrap(preview,"batch_scatter_head_gather_seqlen","cp_dispatch")
    wrap(preview,"scatter_seqlen_gather_head","cp_return")
    for name in ("ep_dispatch","ep_undispatch"):
        wrap(preview,name,name)
    ulysses = os.getenv("MAGI2_SM120_ULYSSES")
    if ulysses and int(ulysses) < dist.get_world_size():
        from inference.infra.parallelism import sm120_ring_attention as ring

        wrap(ring, "batch_scatter_head_gather_seqlen", "cp_dispatch")
        wrap(ring, "scatter_seqlen_gather_head", "cp_return")
        wrap(ring, "_redistribute", "cp_cfg_boundary_exchange")

    layout = os.getenv("MAGI2_SM120_EP")
    if layout == "ep4-tp2" or int(os.getenv("MAGI2_SM120_EP_CHUNKS", "1")) > 1:
        from inference.infra.parallelism import sm120_expert_pipeline as pipeline

        # These boundaries include TP all-gather and reduce-scatter when enabled.
        # The events are recorded on the calling stream, including the chunked
        # path's communication stream. Do not also wrap its inner EP aliases.
        wrap(pipeline, "_dispatch", "ep_dispatch")
        wrap(pipeline, "_return", "ep_undispatch")
    elif layout == "active":
        from inference.infra.parallelism import sm120_ep

        wrap(sm120_ep, "active_head_dispatch", "ep_dispatch")
        wrap(sm120_ep, "active_head_undispatch", "ep_undispatch")

    def begin(_model,_args):
        state["step"]+=1
        state["active"]=state["step"]==selected_forward

    def end(_model,_args,_out):
        if not state["active"]:
            return
        state["active"]=False
        torch.cuda.synchronize()
        rank_summary={name: {"calls":len(pairs),"ms":sum(a.elapsed_time(b) for a,b in pairs)}
                      for name,pairs in events.items()}
        all_ranks=[None]*dist.get_world_size()
        dist.all_gather_object(all_ranks,rank_summary)
        if dist.get_rank()==0:
            Path(out_path).write_text(json.dumps(dict(
                note=("Inclusive CUDA event intervals on each caller stream; nested or overlapped intervals "
                      "are not additive. CP dispatch/return cover Ulysses. CFG boundary exchange, when "
                      "used, covers both directions. Circulating ring KV P2P is included in attention_plus_cp "
                      "and is not separately timed."),step=selected_forward,
                ranks=all_ranks),indent=2))
    sampler.model.register_forward_pre_hook(begin)
    sampler.model.register_forward_hook(end)
