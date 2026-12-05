"""Compare the original and fused QKV pack, collective and contiguous unpack under torchrun."""

import json
import os
from statistics import median

import torch
import torch.distributed as dist

from inference.infra.parallelism.all_to_all_primitive import batch_scatter_head_gather_seqlen


@torch.inference_mode()
def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, peers = dist.get_rank(), dist.get_world_size()
    assert peers == 8
    torch.manual_seed(42 + rank)
    for base_tokens in (17, 14706):
        splits = [base_tokens + i % 3 for i in range(peers)]
        # Non-contiguous projections with unit stride along head_dim match the model entry.
        src = torch.randn(splits[rank], 24, 3, 128, device="cuda", dtype=torch.bfloat16)
        inputs = src.unbind(2)

        def run(fused):
            os.environ["MAGI2_SM120_FUSE_QKV_EXCHANGE"] = str(int(fused))
            out = batch_scatter_head_gather_seqlen(list(inputs), splits, dist.group.WORLD, compact=True)
            return tuple(t.contiguous() for t in out)

        old, new = run(False), run(True)
        equal = torch.tensor(int(all(torch.equal(a, b) for a, b in zip(old, new))), device="cuda")
        dist.all_reduce(equal, op=dist.ReduceOp.MIN)
        assert equal.item(), "FP8 QKV exchange differs from the reference"
        del old, new
        times = {False: [], True: []}
        for i in range(8):
            for fused in ((False, True) if i % 2 == 0 else (True, False)):
                dist.barrier()
                first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                first.record()
                run(fused)
                last.record()
                last.synchronize()
                ms = torch.tensor(first.elapsed_time(last), device="cuda")
                dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                if i:
                    times[fused].append(ms.item())
        if rank == 0:
            print(json.dumps(dict(base_tokens_per_rank=base_tokens, splits=splits, heads=24, dim=128,
                                  equal_bits=True, reference_ms=times[False], fused_ms=times[True],
                                  median_ms=[median(times[v]) for v in (False, True)])), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
