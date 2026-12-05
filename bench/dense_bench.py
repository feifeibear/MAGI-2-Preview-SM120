"""Per-rank SM120 GEMM for the dominant release tensor shapes and one CP video shard."""
import argparse,statistics,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors import safe_open
import triton
import triton.language as tl

@triton.jit
def scale_cast(X,Y,D,INV,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(X+i,i<N,other=0.).to(tl.float32)
    v=tl.minimum(tl.maximum(v/tl.load(D),-448.),448.)
    tl.store(Y+i,v.to(tl.float8e4nv),i<N)

def quant(t):
    scale=(t.abs().amax().float()/448.).clamp_min_(1.e-12)
    y=torch.empty_like(t,dtype=torch.float8_e4m3fn)
    scale_cast[(triton.cdiv(t.numel(),1024),)](t,y,scale,0,t.numel(),1024)
    return y,scale

def timing(fn,it):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    times=[]
    for _ in range(it):
        dist.barrier()
        a,b=torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record();fn();b.record();b.synchronize()
        ms=torch.tensor(a.elapsed_time(b),device="cuda")
        dist.all_reduce(ms,op=dist.ReduceOp.MAX);times.append(ms.item())
    return times

def main():
    ap=argparse.ArgumentParser();ap.add_argument("precision",choices=["bf16","fp8"])
    args=ap.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl");rank=dist.get_rank()
    root=Path("/weights/preview")
    mapping=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    cases=[("qkv","block.layers.2.attention.linear_qkv.weight",9216),("split","block.layers.2.mlp.split_linear.weight",3072),("sharedup","block.layers.2.mlp.shared_expert_fc1.weight",2560)]
    for label,key,rows in cases:
        with safe_open(root/mapping[key],framework="pt") as f:w=f.get_slice(key)[:rows].to("cuda").contiguous()
        torch.manual_seed(42+rank)
        x=torch.randn(14336,w.shape[1],device="cuda",dtype=torch.bfloat16)
        ref=torch.nn.functional.linear(x,w)
        if args.precision=="bf16":
            fn=lambda:torch.nn.functional.linear(x,w)
        else:
            wp,ws=quant(w)
            def fn():
                xp,xs=quant(x)
                return torch._scaled_mm(xp,wp.T,scale_a=xs,scale_b=ws,out_dtype=torch.bfloat16,use_fast_accum=False)
        y=fn()
        rel=(y.float()-ref.float()).norm()/ref.float().norm()
        dist.all_reduce(rel,op=dist.ReduceOp.MAX)
        times=timing(fn,9)
        if rank==0:
            print(json.dumps(dict(kind="dense_projection",op=label,precision=args.precision,world=8,m=x.shape[0],n=w.shape[0],k=w.shape[1],source_weight=key,ms=times,median_ms=statistics.median(times),relative_l2=rel.item())),flush=True)
    dist.destroy_process_group()
if __name__=="__main__":
    with torch.inference_mode():main()
