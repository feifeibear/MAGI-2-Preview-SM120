"""Compare packed SM120 attention through its distributed model entry point.

torchrun --standalone --nproc_per_node=8 bench/attention_parallel.py
Run from the checkout with the model runtime and PYTHONPATH containing the checkout.
"""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist


def reference_rows(q, k, v, sink, lengths, start):
    """Independent FP32 softmax. Reduce sufficient statistics for each selected row."""
    references = []
    offset = 0
    end = start + q.shape[0]
    h, d = q.shape[1:]
    for n in lengths:
        picks = [offset + i for i in sorted({0, n // 2, n - 1})]
        sample = q.new_zeros((len(picks), h, d), dtype=torch.float32)
        for j, idx in enumerate(picks):
            if start <= idx < end:
                sample[j] = q[idx - start]
        dist.all_reduce(sample)
        a, b = max(offset, start) - start, min(offset + n, end) - start
        local = sample.new_full(sample.shape[:2], -float("inf"))
        if b > a:
            scores = torch.einsum("rhd,nhd->rhn", sample, k[a:b].float()) * d**-0.5
            local = scores.amax(-1)
        peak = torch.maximum(local, sink).contiguous()
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        count = torch.zeros_like(peak)
        num = torch.zeros_like(sample)
        if b > a:
            p = (scores - peak.unsqueeze(-1)).exp()
            count = p.sum(-1)
            num = torch.einsum("rhn,nhd->rhd", p, v[a:b].float()).contiguous()
        dist.all_reduce(count)
        dist.all_reduce(num)
        denom = count + (sink - peak).exp()
        truth = num / denom.unsqueeze(-1)
        references.extend((idx - start, truth[j]) for j, idx in enumerate(picks) if start <= idx < end)
        offset += n
    return references


def error(actual, reference):
    delta = actual.float() - reference.float()
    sums = torch.stack((delta.square().sum(), reference.float().square().sum())).double()
    maximum = delta.abs().amax() if delta.numel() else sums.new_zeros(())
    dist.all_reduce(sums)
    maximum = maximum.double()
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return {"relative_l2": float((sums[0] / sums[1]).sqrt()), "max_abs": float(maximum)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", type=Path, default=Path("/out/metrics.json"))
    args = ap.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    from inference.infra.distributed.psm import initialize_model_parallel
    from inference.model.magi2_preview import _flash_attn_with_sink_impl

    size, rank = dist.get_world_size(), dist.get_rank()
    if size != 8:
        raise ValueError("The reference benchmark requires CP8")
    initialize_model_parallel(size)
    lengths = [313, 276, 17] if args.quick else [59608, 58023, 17]
    total = sum(lengths)
    splits = [total // size + int(r < total % size) for r in range(size)]
    start = sum(splits[:rank])
    torch.set_float32_matmul_precision("highest")
    gen = torch.Generator(device="cuda").manual_seed(4217 + rank)
    q, k, v = [
        torch.randn((splits[rank], 24, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(3)
    ]
    sink = (torch.linspace(-2, 2, 24, device="cuda") + math.log(max(lengths)))[None]
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    refs = reference_rows(q, k, v, sink, lengths, start)
    rows = [i for i, _ in refs]
    direct = torch.stack([y for _, y in refs]) if refs else q[:0].float()
    metrics = {
        "fixture": "synthetic BF16 QKV; shared FP32 logit per head",
        "warmup": 1,
        "timed_repeats": args.repeats,
        "sequence_lengths": lengths,
        "original_heads": 24,
        "rank_local_lengths": splits,
        "gpu": torch.cuda.get_device_name(),
        "device_capability": torch.cuda.get_device_capability(),
        "timing": "CUDA synchronized barrier then wall time, max of 8 ranks per iteration, includes both collective directions",
        "cases": [],
    }
    baseline = None
    cases = [
        ("fa2", 8, "ring"),
        ("fa2", 4, "ring"),
        ("fa2", 2, "ring"),
        ("fa2", 4, "cfg"),
        ("int8-qk-pv", 8, "ring"),
        ("int8-qk-pv", 4, "ring"),
        ("int8-qk-pv", 4, "cfg"),
        ("int8-qk-pv-smooth", 4, "cfg"),
        ("sage-int8-fp8", 8, "ring"),
        ("sage-int8-fp8", 4, "ring"),
        ("sage-int8-fp8", 4, "cfg"),
    ]
    if args.quick:
        cases.append(("fa2", 1, "ring"))
    for backend, u, layout in cases:
        os.environ.update(
            MAGI2_SM120_ULYSSES=str(u), MAGI2_SM120_PREVIEW_ATTN=backend, MAGI2_SM120_RING_LAYOUT=layout
        )

        def run():
            return _flash_attn_with_sink_impl(
                q[None], k[None], v[None], cu, cu, max(lengths), max(lengths), splits, 0.0, sink
            )

        with torch.inference_mode():
            actual = run()
            if baseline is None:
                baseline = actual
            err = error(actual, baseline)
            vs_rows = error(actual[rows], direct)
            times = []
            import time

            for _ in range(args.repeats):
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.synchronize()
                t = time.perf_counter()
                run()
                torch.cuda.synchronize()
                elapsed = torch.tensor((time.perf_counter() - t) * 1000, dtype=torch.float64, device="cuda")
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                times.append(float(elapsed))
        case = dict(
            backend=backend,
            layout=layout,
            ulysses=u,
            ring=size // u,
            vs_cp8_bf16_all_values=err,
            vs_fp32_sampled_rows=vs_rows,
            max_rank_ms=times,
            median_ms=statistics.median(times),
        )
        if rank == 0:
            metrics["cases"].append(case)
            args.output.write_text(json.dumps(metrics, indent=2) + "\n")
            print(json.dumps(case), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
