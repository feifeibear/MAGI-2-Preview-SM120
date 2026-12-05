"""Eight-rank MAGI-2 layer-2 routed expert benchmark with actual NAS weights and seeded activations."""
import argparse
import ast
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from inference.flash_mh_moe import compute_topk_probs_and_indices, flash_mh_moe_global_sort
from inference.flash_mh_moe.triton import mh_moe_fwd as kernel
from inference.flash_mh_moe.fwd import flash_mh_moe_fwd
from inference.flash_mh_moe.triton.mh_moe_fwd import pack_expert_weights


def read_expert_weights(root, rank):
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = []
    for suffix in ("gate", "router.expert_bias_ema", "W_gate", "W_up", "W_down"):
        name = f"block.layers.2.mlp.moe_mlp.{suffix}"
        with safe_open(root / files[name], framework="pt") as shard:
            view = shard.get_slice(name)
            tensors.append(view[512 * rank:512 * (rank + 1)].to("cuda").contiguous())
    return tensors


def upstream_collectives():
    # Import the two functions verbatim without importing the unrelated Hopper-only attention module.
    source = Path("inference/model/magi2_preview.py")
    tree = ast.parse(source.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ep_dispatch", "ep_undispatch")]
    scope = dict(torch=torch, dist=dist)
    exec(compile(tree, str(source), "exec"), scope)
    return scope["ep_dispatch"], scope["ep_undispatch"]


def benchmark():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["base","compat","sweep","verify"])
    ap.add_argument("--tokens", type=int, default=115444)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tile", type=int, nargs=5)
    ap.add_argument("--weights", type=Path, default=Path("/weights/preview"))
    args = ap.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    torch.manual_seed(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dispatch, undispatch = upstream_collectives()
    group = dist.group.WORLD
    if rank < 6:
        gate, bias, *weights = read_expert_weights(args.weights, rank)
    tokens_per_rank = (args.tokens + 7) // 8
    inputs = torch.randn(tokens_per_rank, 12, 256, device="cuda", dtype=torch.bfloat16)
    padding = torch.zeros(tokens_per_rank, 4, 256, device="cuda", dtype=torch.bfloat16)

    use_fp8 = False
    def run_experts(x, ids, prob, offsets):
        if use_fp8:
            return flash_mh_moe_fwd(x,ids,prob,offsets,*packed,weight_scales=scales)
        return flash_mh_moe_fwd(x,ids,prob,offsets,*weights)

    def route(x):
        logits = torch.einsum("shd,hed->hse", x.float(), gate.view(2, 256, 256).float())
        prob, selected = compute_topk_probs_and_indices(logits, 6, "sigmoid", bias.view(2,256), route_norm=True)
        return flash_mh_moe_global_sort(prob * 4.9, selected, 256)

    def whole():
        x = dispatch(torch.cat((inputs,padding),1), group)
        if rank < 6:
            ids, prob, offsets = route(x)
            y = run_experts(x,ids,prob,offsets)
        else:
            y = torch.zeros_like(x)
        return undispatch(y,group)[:,:12]

    x_heads = dispatch(torch.cat((inputs,padding),1), group)
    if rank < 6:
        ids, prob, offsets = route(x_heads)

    def expert():
        if rank < 6:
            return run_experts(x_heads,ids,prob,offsets)
        return x_heads

    def measure(fn):
        fn()
        torch.cuda.synchronize()
        samples=[]
        for _ in range(args.repeats):
            dist.barrier()
            a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            ms = torch.tensor(a.elapsed_time(b), device="cuda")
            dist.all_reduce(ms,op=dist.ReduceOp.MAX)
            samples.append(ms.item())
        return samples

    upstream = kernel._select_block_config()
    compat = (64, 64, 32, 1, 8)
    if args.mode != "base":
        kernel._select_block_config = lambda:compat
    ref = expert()

    # Two deterministic sample tokens on both owned real heads, computed as plain FP32 GEMMs.
    if rank < 6:
        distance = []
        gold = []
        for tok in (0, x_heads.shape[0]//2):
            positions = torch.where(ids==tok)[0]
            indices = torch.bucketize(positions, offsets[1:].contiguous(), right=True)
            for h in (0,1):
                true = torch.zeros(256,device="cuda")
                for pos,eid in zip(positions.tolist(),indices.tolist()):
                    if eid//256!=h: continue
                    v=x_heads[tok,h].float()
                    g=(v @ weights[0][eid].float()).clamp(max=7)
                    u=(v @ weights[1][eid].float()).clamp(-7,7)
                    hidden=(g*torch.sigmoid(1.702*g)*(u+1))
                    true+=(hidden @ weights[2][eid].float()) * prob[pos].float()
                distance.append((ref[tok,h].float()-true).reshape(-1))
                gold.append(true)
        ref_error=torch.cat(distance).norm()/torch.cat(gold).norm().clamp_min(1.e-12)
    else:ref_error=torch.zeros((),device="cuda")
    dist.all_reduce(ref_error,op=dist.ReduceOp.MAX)
    if rank<6:packed,scales=pack_expert_weights(weights)
    use_fp8=True
    tiles = [upstream if args.mode=="base" else compat]
    if args.mode=="sweep":
        tiles = [(64,64,64,1,4),(64,64,64,2,4),(128,64,32,1,8),(64,32,128,1,8),(32,64,128,1,8),(32,128,64,1,4),(64,128,32,1,4),(32,64,64,2,4),(64,32,64,1,4),(128,32,32,1,8),(64,64,32,1,4)]
    elif args.mode=="verify":
        assert args.tile is not None
        tiles=[tuple(args.tile)]
    for tile in tiles:
        assert tuple(tile)==(64,64,128,1,8)
        failed=torch.zeros((),device="cuda",dtype=torch.int32)
        try:
            y=expert()
            torch.cuda.synchronize()
        except Exception as error:
            if "out of resource" not in str(error).lower():raise
            failed.fill_(1)
        dist.all_reduce(failed,op=dist.ReduceOp.MAX)
        if failed.item():
            if rank==0:print(json.dumps(dict(kind="tile_resource_limit",tile=tile)),flush=True)
            continue
        if rank<6:
            delta = (y.float()-ref.float())
            err = torch.stack((delta.norm()/ref.float().norm().clamp_min(1.e-12),delta.abs().max()))
        else:
            err = torch.zeros(2,device="cuda")
        dist.all_reduce(err,op=dist.ReduceOp.MAX)
        te = measure(expert)
        tw = measure(whole) if args.mode!='sweep' else []
        if rank==0:
            print(json.dumps(dict(kind="integrated_fp8_routed_experts",mode=args.mode,tile=list(tile),world=8,ep=8,active_expert_ranks=6,tokens=tokens_per_rank*8,logical_input_tokens=args.tokens,source_weights="released_preview_layer_2",input="seeded_gaussian",expert_ms=te,whole_routed_branch_ms=tw,expert_median_ms=statistics.median(te),whole_median_ms=statistics.median(tw) if tw else None,sampled_reference_relative_l2=ref_error.item(),relative_l2=err[0].item(),max_abs=err[1].item())),flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark()
