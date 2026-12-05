"""Measure simultaneous per-rank pinned H2D transfers of one released expert shard."""
import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=7)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    if dist.get_world_size() != 8:
        raise ValueError("Launch eight local ranks to measure contention across all eight GPUs")
    for layout, elements in [
        ("ep4-replica", 3 * 256 * 3 * 256 * 1280),
        ("ep4-tp2", 3 * 256 * 3 * 256 * 640),
    ]:
        for byte_width in (1, 2):
            size = elements * byte_width
            cpu = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
            gpu = torch.empty(size, dtype=torch.uint8, device="cuda")
            samples = []
            for i in range(args.iterations + 2):
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                gpu.copy_(cpu, non_blocking=True)
                torch.cuda.synchronize()
                value = torch.tensor(time.perf_counter() - start, device="cuda", dtype=torch.float64)
                dist.all_reduce(value, op=dist.ReduceOp.MAX)
                if i >= 2:
                    samples.append(value.item())
            if rank == 0:
                print("TRANSFER", json.dumps(dict(layout=layout, bytes_per_weight=byte_width,
                    bytes_per_rank=size, slowest_rank_seconds=samples,
                    median_GB_per_s_per_rank=size / statistics.median(samples) / 1e9)), flush=True)
            del cpu, gpu
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
