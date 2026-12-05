"""Run five 40-layer preview ablations on eight local SM120 GPUs and a real checkpoint.

From the repository root, set MAGI2_CKPT_ROOT and run
    python bench/transport_ablation.py --output /path/to/new/results

Add --high-mfu for a separate EP4 / FA2 / BF16-projection candidate in a fresh process group.
Each group loads the model once. All arms start with identical seeded inputs and fresh
schedulers. The per-step timer covers the preview model forward on each rank.
"""

import argparse
from contextlib import ExitStack
from dataclasses import fields
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = (
    ("anchor", "active", False, 8, False),
    ("fused_qkv", "active", True, 8, False),
    ("u4_cfg", "active", True, 4, False),
    ("ep4_replica", "replica4", True, 4, False),
    ("shared_overlap", "replica4", True, 4, True),
)
HIGH_MFU = ("independent_high_mfu", "replica4", True, 4, True)


def inputs(evaluation, device):
    import torch
    from inference.pipeline.preview_data_proxy import CFGConfig, SamplerInput
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler

    generator = torch.Generator(device=device).manual_seed(42)
    latent = torch.randn((1, 48, 32, 32, 56), device=device, generator=generator)
    audio = torch.randn((1, 250, 64), device=device, generator=generator)
    cond = torch.randn(
        (1, 2014, 5120), device=device, dtype=torch.bfloat16, generator=generator
    )
    uncond = torch.randn(
        (1, 429, 5120), device=device, dtype=torch.bfloat16, generator=generator
    )
    video_schedule, audio_schedule = (FlowUniPCMultistepScheduler() for _ in range(2))
    for scheduler in (video_schedule, audio_schedule):
        scheduler.set_timesteps(3, device=device, shift=evaluation.shift)
    guidance = CFGConfig(
        **{f.name: getattr(evaluation, f.name) for f in fields(CFGConfig)}
    )
    return SamplerInput(
        video_t_list=video_schedule.timesteps,
        audio_t_list=audio_schedule.timesteps,
        latent=latent,
        audio_latent=audio,
        txt_feat=cond,
        null_txt_feat=uncond,
        ref_audio_feat=audio[:, :0],
        ref_video_feat=None,
        video_scheduler=video_schedule,
        audio_scheduler=audio_schedule,
        cfg_config=guidance,
    )


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def differences(candidate, reference):
    import torch

    result = {}
    for kind in ("video", "audio"):
        x, y = candidate[kind], reference[kind]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Different shape or dtype for {kind}")
        a, b = x.double().flatten(), y.double().flatten()
        delta = a - b
        equal = torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        )
        x_norm, y_norm = a.norm(), b.norm()
        norm_product = x_norm * y_norm
        if norm_product == 0:
            cosine = 0.0
        elif equal:
            cosine = 1.0
        else:
            cosine = (a.dot(b) / norm_product).clamp(-1, 1).item()
        result[kind] = {
            "elements": x.numel(),
            "bitwise_equal": equal,
            "relative_l2": (delta.norm() / y_norm.clamp_min(1e-12)).item(),
            "max_abs": delta.abs().max().item(),
            "cosine": cosine,
            "cosine_evaluation": "FP64 dot/norm; identical nonzero tensors have cosine one",
        }
    return result


def observe_warmup(device):
    """Count actual paths on the warmup only, leaving timed steps uninstrumented."""
    from unittest.mock import patch
    import torch
    from inference.infra.parallelism import sm120_exchange, sm120_ring_attention
    from inference.model.magi2_preview import MultiHeadMoELayer

    stack = ExitStack()
    counts = {"fused_qkv": 0, "cfg_attention": 0, "shared_on_secondary_stream": 0}
    main_stream = torch.cuda.current_stream(device)

    def wrap(target, name, field, secondary_only=False):
        original = getattr(target, name)

        @wraps(original)
        def counted(*args, **kwargs):
            if not secondary_only or torch.cuda.current_stream(device) != main_stream:
                counts[field] += 1
            return original(*args, **kwargs)

        stack.enter_context(patch.object(target, name, counted))

    wrap(sm120_exchange, "exchange_qkv", "fused_qkv")
    wrap(sm120_ring_attention, "_cfg_attention", "cfg_attention")
    wrap(
        MultiHeadMoELayer,
        "_shared_expert_forward",
        "shared_on_secondary_stream",
        secondary_only=True,
    )
    return stack, counts


def run_arm(model, cfg, device, arm, args):
    import torch
    import torch.distributed as dist
    from inference.infra.distributed import psm
    from inference.pipeline.preview_data_proxy import Magi2DataProxy
    from inference.pipeline.sampler import Magi2PreviewSampler
    from preview_mfu import useful_flops

    arm_started = utc_now()
    name, layout, fused, ulysses, overlap = arm
    high_mfu = arm == HIGH_MFU
    os.environ.update(
        MAGI2_SM120_FUSE_QKV_EXCHANGE=str(int(fused)),
        MAGI2_SM120_ULYSSES=str(ulysses),
        MAGI2_SM120_RING_LAYOUT="cfg" if ulysses == 4 else "ring",
        MAGI2_SM120_SHARED_OVERLAP=str(int(overlap)),
    )
    sampler = Magi2PreviewSampler(
        model,
        Magi2DataProxy(cfg.evaluation_config.data_proxy_config),
        str(device),
        torch.bfloat16,
    )
    inp = inputs(cfg.evaluation_config, device)
    rank = dist.get_rank()
    timings = []
    counts = []
    start = None

    observers, observed = observe_warmup(device)

    def begin(_model, model_input):
        nonlocal start
        packet = sampler.data_proxy.get_saved_data("simple_packed_data")
        branches = [
            dict(
                video=it.video_token_num + it.total_ref_image_feat_len,
                audio=it.audio_feat_len,
                text=it.txt_feat_len + it.num_ref_images + int(it.add_time_token),
            )
            for it in packet.items
        ]
        pad = sampler.data_proxy.get_saved_data("pad_size")
        if sum(sum(b.values()) for b in branches) + pad != model_input[0].shape[0]:
            raise ValueError("Packed lengths disagree with model input")
        counts.append(branches)
        torch.cuda.synchronize(device)
        dist.barrier()
        torch.cuda.synchronize(device)
        start = time.perf_counter()

    def end(_model, _inputs, _out):
        torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - start)
        if len(timings) == 1:
            observers.close()

    before = model.register_forward_pre_hook(begin)
    after = model.register_forward_hook(end)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        video, audio = sampler.sample(inp)
    finally:
        observers.close()
        before.remove()
        after.remove()
    if len(timings) != 3:
        raise RuntimeError(f"Expected three model forwards; observed {len(timings)}")
    rank_values = {
        "rank": rank,
        "observed_warmup_calls": observed,
        "step_seconds": timings,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    measured = [None] * dist.get_world_size()
    dist.all_gather_object(measured, rank_values)
    expected = {
        "fused_qkv": 40 if fused else 0,
        "cfg_attention": 40 if ulysses == 4 else 0,
        "shared_on_secondary_stream": 36 if overlap else 0,
    }
    if any(r["observed_warmup_calls"] != expected for r in measured):
        raise RuntimeError(
            f"{name} did not execute the requested paths: {[r['observed_warmup_calls'] for r in measured]}"
        )
    if rank == 0:
        latents = {"video": video.cpu(), "audio": audio.cpu()}
        if not all(t.isfinite().all().item() for t in latents.values()):
            raise FloatingPointError(f"Non-finite final latent in {name}")
        prev = dict(zip((r[0] for r in ARMS[1:]), (r[0] for r in ARMS[:-1]))).get(name)
        anchor_file = args.state / "anchor.pt"
        previous_file = args.state / "previous.pt"
        anchor = (
            latents
            if name == ARMS[0][0]
            else torch.load(anchor_file, map_location="cpu", weights_only=True)
        )
        previous = (
            latents
            if not prev
            else torch.load(previous_file, map_location="cpu", weights_only=True)
        )
        max_seconds = [max(r["step_seconds"][i] for r in measured) for i in range(3)]
        warm = sum(max_seconds[1:]) / 2
        # Total useful FLOPs are invariant to precision choices; only total TFLOP/s is reported.
        warm_flops = sum(sum(useful_flops(branch).values()) for branch in counts[1:])
        row = {
            "arm": name,
            "previous_arm": prev,
            "world": dist.get_world_size(),
            "cp": psm.get_world_size("cp"),
            "ep": psm.get_world_size("ep"),
            "layout": layout,
            "ulysses": ulysses,
            "ring_layout": os.environ["MAGI2_SM120_RING_LAYOUT"],
            "fused_qkv_exchange": fused,
            "shared_overlap": overlap,
            "real_checkpoint": True,
            "conditioning": "seeded Gaussian embeddings",
            "seed": 42,
            "preview_layers": cfg.arch_config.num_layers,
            "branches": counts[0],
            "fixed_combine": True,
            "precision": {
                "moe": "fp8",
                "qkv_and_split": "bf16" if high_mfu else "fp8_when_eligible",
                "out_projection": "bf16",
                "attention": "fa2" if high_mfu else "sage-int8-fp8",
                "mhc": "fp32_operands" if high_mfu else "bf16x2",
            },
            "timing_boundary": "all ranks synchronize and barrier before each model forward; stop after local device synchronization",
            "step_seconds_max_rank": max_seconds,
            "warm_step_seconds": warm,
            "warm_useful_tflops_per_gpu": warm_flops
            / (sum(max_seconds[1:]) * dist.get_world_size() * 1e12),
            "rank_measurements": measured,
            "all_final_latents_finite": True,
            "quality_vs_anchor": differences(latents, anchor),
            "quality_vs_previous": differences(latents, previous),
        }
        if high_mfu:
            from preview_mfu import summarize

            row["quality_vs_previous"] = None
            row["experiment"] = "independent precision-weighted MFU candidate"
            trace = args.state / "high_mfu.jsonl"
            records = [
                dict(
                    sample=1,
                    expected_steps=3,
                    step=i + 1,
                    seconds=elapsed,
                    cards=len(measured),
                    branches=counts[i],
                    attention_precision="fa2",
                    routed_precision="fp8",
                )
                for i, elapsed in enumerate(max_seconds)
            ]
            trace.write_text("".join(json.dumps(r) + "\n" for r in records))
            row["warm_precision_summary"] = summarize(
                trace, 1, 467.8, (935.6, 935.6, 120.0, 234.0)
            )[0]
        else:
            if not prev:
                torch.save(latents, anchor_file)
            torch.save(latents, previous_file)
        row["observed_wall_clock"] = {
            "arm_start_utc": arm_started,
            "arm_metrics_ready_utc": utc_now(),
            "boundary": "rank 0 arm entry before fixture creation to completed quality evaluation",
        }
        (args.output / f"{name}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        print(f"Measured {name}: {warm:.4f} s/step", flush=True)
    dist.barrier()


def worker(args):
    import torch
    import torch.distributed as dist
    from inference.common.magi2_config import load_config
    from inference.infra.distributed import psm
    from inference.pipeline.entry import _init_distributed

    cfg = load_config("configs/magi2_preview.json")
    _init_distributed(cfg)
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        want_ep = 8 if args.worker == "active" else 4
        if (
            dist.get_world_size() != 8
            or psm.get_world_size("cp") != 8
            or psm.get_world_size("ep") != want_ep
            or torch.cuda.get_device_capability(device) != (12, 0)
        ):
            raise ValueError(
                "This benchmark requires eight SM120 GPUs, CP8 and the selected EP layout"
            )
        from inference.infra.checkpoint.load_checkpoint import load_magi2_model
        from inference.model.magi2_preview import CoreMultiHeadMoE
        from preview_mfu import validate_config

        model = load_magi2_model(cfg).eval()
        validate_config(model)
        projection_names = (
            ".attention.linear_qkv",
            ".attention.linear_proj",
            ".mlp.split_linear",
        )
        for name, module in model.named_modules():
            if args.worker == "high-mfu" and name.endswith(projection_names):
                if (
                    module.weight.dtype != torch.bfloat16
                    or hasattr(module, "_fp8_weight")
                    or hasattr(module, "_attention_w8")
                ):
                    raise RuntimeError(
                        f"The high-MFU candidate requires an unquantized BF16 projection at {name}"
                    )
            if isinstance(module, CoreMultiHeadMoE) and module.has_real_moe_heads:
                if module.W_gate.dtype != torch.float8_e4m3fn:
                    raise RuntimeError("Expected checkpoint experts loaded in FP8")
        with torch.inference_mode():
            for arm in (HIGH_MFU,) if args.worker == "high-mfu" else ARMS:
                if args.worker == "high-mfu" or arm[1] == args.worker:
                    run_arm(model, cfg, device, arm, args)
    finally:
        dist.destroy_process_group()


def launch(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("--output must be an empty or new directory")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAGI2_SM120_")}
    for key in (
        "SKIP_LOAD_MODEL",
        "MAGI2_DETERMINISTIC",
        "MAGI_ATTENTION_DETERMINISTIC_MODE",
        "MAGI2_ROUTER_BIAS_SOURCE",
        "MAGI2_MHC_BACKEND",
    ):
        env.pop(key, None)
    env.update(
        MAGI2_SM120_MOE="fp8",
        MAGI2_SM120_EXCHANGE="fp8",
        MAGI2_SM120_FIXED_COMBINE="1",
        MAGI2_SM120_POINTWISE="1",
        MAGI2_SM120_DENSE="fp8",
        MAGI2_SM120_MHC="bf16x2",
        MAGI2_SM120_PREVIEW_ATTN="sage-int8-fp8",
        TORCH_COMPILE_DISABLE="1",
        MAGI_COMPILE_COMPILE_MODE="NONE",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        NCCL_ALGO="^NVLS",
    )
    env.setdefault("MAGI2_CKPT_ROOT", str(ROOT / "ckpt"))
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with tempfile.TemporaryDirectory(prefix=".ablation-", dir=args.output) as state:
        workers = ["active", "replica4"]
        if args.high_mfu:
            workers.append("high-mfu")
        timeline = []
        for layout in workers:
            env["MAGI2_SM120_EP"] = "replica4" if layout == "high-mfu" else layout
            if layout == "high-mfu":
                env.pop("MAGI2_SM120_DENSE")
                env.pop("MAGI2_SM120_MHC")
                env["MAGI2_SM120_PREVIEW_ATTN"] = "fa2"
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc_per_node=8",
                "--node_rank=0",
                "--master_addr=127.0.0.1",
                f"--master_port={args.port}",
                __file__,
                "--worker",
                layout,
                "--output",
                str(args.output),
                "--state",
                state,
            ]
            worker_start = utc_now()
            proc = subprocess.run(cmd, env=env, cwd=ROOT, check=False)
            worker_end = utc_now()
            selected = (
                [HIGH_MFU]
                if layout == "high-mfu"
                else [a for a in ARMS if a[1] == layout]
            )
            written = {}
            for arm in selected:
                f = args.output / f"{arm[0]}.json"
                if f.is_file():
                    written[arm[0]] = datetime.fromtimestamp(
                        f.stat().st_mtime, timezone.utc
                    ).isoformat()
            timeline.append(
                dict(
                    group=layout,
                    torchrun_started_utc=worker_start,
                    torchrun_exited_utc=worker_end,
                    returncode=proc.returncode,
                    arm_result_written_utc=written,
                )
            )
            (args.output / "timeline.json").write_text(
                json.dumps(timeline, indent=2) + "\n"
            )
            proc.check_returncode()
    rows = [json.loads((args.output / f"{arm[0]}.json").read_text()) for arm in ARMS]
    for i, row in enumerate(rows):
        row["speedup_vs_previous"] = (
            rows[i - 1]["warm_step_seconds"] / row["warm_step_seconds"] if i else 1.0
        )
        row["speedup_vs_anchor"] = (
            rows[0]["warm_step_seconds"] / row["warm_step_seconds"]
        )
    (args.output / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=29672)
    parser.add_argument(
        "--high-mfu",
        action="store_true",
        help="Run the independent FA2 candidate in a third process group.",
    )
    parser.add_argument(
        "--worker", choices=("active", "replica4", "high-mfu"), help=argparse.SUPPRESS
    )
    parser.add_argument("--state", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    options.output = options.output.resolve()
    sys.path.insert(0, str(ROOT))
    if options.worker:
        worker(options)
    else:
        launch(options)
