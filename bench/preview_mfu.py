#!/usr/bin/env python3
"""Measure or recalculate useful forward matrix FLOPs for MAGI-2-preview f68a0f9.

summarize is CPU-only. capture must run in the supported upstream environment:
  torchrun ... preview_mfu.py capture --trace fresh.jsonl -- [upstream CLI options]
  python3 preview_mfu.py summarize fresh.jsonl --skip-first 1 --bf16-peak 467.8

Use one trace per run. Each JSONL row represents one complete global preview
model call, including every CFG branch, independent of the CP/EP group size.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time


UPSTREAM_SHA = "f68a0f9bbccbea56e0177a9bd912abc3b18ffe61"
CONFIG = {
    "num_layers": 40, "hidden_size": 3072, "head_dim": 128,
    "num_query_groups": 24, "video_in_channels": 48, "audio_in_channels": 64,
    "text_in_channels": 5120, "intermediate_factor": 4, "activation_type": "swiglu7",
}


def useful_flops(branches, attention="bf16", routed="bf16", dense_counts=None, mhc_bf16x2_tokens=0, attention_projection=None):
    """Table of useful matrix multiplies. Each row counts a multiply-add as 2."""
    if not isinstance(branches, list) or not branches:
        raise ValueError("Each capture needs at least one independent sequence.")
    lengths = []
    n_video = n_audio = n_text = 0
    for branch in branches:
        v, a, t = (branch[name] for name in ("video", "audio", "text"))
        if any(type(x) is not int or x < 0 for x in (v, a, t)) or v + a + t == 0:
            raise ValueError("Each branch needs nonnegative integer token counts and a positive length.")
        lengths.append(v + a + t)
        n_video, n_audio, n_text = n_video + v, n_audio + a, n_text + t

    s = sum(lengths)
    layers, moe_layers, d = 40, 36, 3072
    heads, hd, mh_heads, experts, k = 24, 128, 12, 256, 6
    mh_d, expert_mid, dense_mid, streams = d // mh_heads, 1280, 8192, 4
    stream_width = streams * d
    counts = {
        "attn_qkv_out_gate_bf16": layers * 2 * s * d * (4 * d + heads),
        "attn_qk_av_bf16": layers * 4 * heads * hd * sum(x * x for x in lengths),
        "dense_swiglu_bf16": (layers - moe_layers) * 6 * s * d * dense_mid,
        "moe_split_merge_bf16": moe_layers * 4 * s * d * d,
        "moe_routed_gate_up_down_bf16": moe_layers * 6 * s * mh_heads * k * mh_d * expert_mid,
        "moe_two_shared_swiglu_bf16": moe_layers * 2 * 6 * s * d * expert_mid,
        "moe_router_fp32_operands": moe_layers * 2 * s * mh_heads * mh_d * experts,
        "mhc_phi_fp32_operands": layers * 2 * 2 * s * stream_width * (2 * streams + streams**2),
        "adapters_fp32_operands": 2 * stream_width * (n_text * 5120 + 2 * (n_video * 48 + n_audio * 64)),
    }
    if attention == "sage-int8-fp8":
        pair_flops = counts.pop("attn_qk_av_bf16")
        counts["attn_qk_int8"] = pair_flops // 2
        counts["attn_av_fp8"] = pair_flops // 2
    elif attention in ("int8-qk-pv", "int8-qk-pv-smooth"):
        counts["attn_qk_pv_int8"] = counts.pop("attn_qk_av_bf16")
    elif attention not in ("bf16", "fa2"):
        raise ValueError(f"Unknown attention kernel precision: {attention}")
    if routed in ("fp8", "nvfp4"):
        suffix = "fp4" if routed == "nvfp4" else "fp8"
        counts[f"moe_routed_gate_up_down_{suffix}"] = counts.pop("moe_routed_gate_up_down_bf16")
    elif routed not in ("bf16", "compat"):
        raise ValueError(f"Unknown routed expert precision: {routed}")
    if attention_projection and attention_projection != "bf16":
        if attention_projection not in ("int8-row", "int8-group128", "int8-smooth"):
            raise ValueError(f"Unknown attention projection {attention_projection!r}")
        qkv_out = layers * 2 * s * d * (4*d)
        counts["attn_qkv_out_gate_bf16"] -= qkv_out
        counts["attn_qkv_out_int8"] = qkv_out
    if dense_counts is not None:
        shared = dense_counts["all_tokens_at_threshold"]
        video = dense_counts["video_tokens_at_threshold"]
        if not (0 <= video <= shared <= s):
            raise ValueError("FP8 dense projection token counts exceed useful tokens.")
        qkv = 0 if attention_projection else 2 * d * (3*d) * (moe_layers * shared + (layers-moe_layers) * video)
        split = moe_layers * 2 * d * d * shared
        counts["attn_qkv_out_gate_bf16"] -= qkv
        counts["moe_split_merge_bf16"] -= split
        counts["attn_qkv_fp8"] = qkv
        counts["moe_split_fp8"] = split
    if mhc_bf16x2_tokens:
        if not 0 <= mhc_bf16x2_tokens <= 2 * moe_layers * s:
            raise ValueError("Dual-BF16 projection count exceeds eligible true tokens.")
        useful = 2 * stream_width * (2 * streams + streams**2) * mhc_bf16x2_tokens
        counts["mhc_phi_fp32_operands"] -= useful
        counts["mhc_phi_bf16x2"] = useful
    return counts


def validate_config(model):
    c = model.config
    if any(getattr(c, name) != value for name, value in CONFIG.items()):
        raise ValueError("Preview architecture differs from the audited configuration.")
    m = c.moe_config
    expected = (12, 256, 6, 1280, 1280, 1280, 3072)
    actual = (m.num_heads, m.num_experts, m.top_k, m.expert_intermediate_size,
              m.shared_expert_intermediate_size, m.modality_specific_expert_intermediate_size,
              m.split_merge_intermediate_size or c.hidden_size)
    if (actual != expected or sorted(m.moe_layers) != list(range(2, 38))
            or sorted(c.mm_layers) != [0, 1, 38, 39] or c.layer_activation_types
            or c.num_heads_q != 24 or c.num_heads_kv != 24 or c.mhc_config.num_stream != 4
            or str(c.params_dtype) != "torch.bfloat16"):
        raise ValueError("Active operators differ from the audited BF16 preview architecture.")


def capture(path, upstream_args):
    import os
    import subprocess
    from functools import wraps
    import torch
    import torch.distributed as dist

    # torchrun starts this file from the profiling utility's directory.
    sys.path.insert(0, str(Path.cwd()))
    from inference.infra.distributed import psm
    from inference.pipeline import entry

    revision = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True)
    changes = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             text=True, capture_output=True)
    original_dist_init = entry._init_distributed
    original_init = original_sample = None
    trace = None

    def initialize(sampler, *args, **kwargs):
        nonlocal trace
        original_init(sampler, *args, **kwargs)
        validate_config(sampler.model)
        cards = dist.get_world_size()
        if psm.get_world_size("cp") != cards:
            raise ValueError("This collector expects one global CP group and one packed request.")
        if dist.get_rank() == 0:
            trace = path.open("x", encoding="utf8")
        sampler._profile_sample = 0
        current = {}
        mhc_calls = [0]
        count_mhc = os.getenv("MAGI2_SM120_MHC") == "bf16x2"
        if count_mhc:
            from inference.model import sm120_mhc_projection
            raw_mhc = sm120_mhc_projection.project
            @wraps(raw_mhc)
            def observed_mhc(*args,**kwargs):
                mhc_calls[0] += 1
                return raw_mhc(*args,**kwargs)
            sm120_mhc_projection.project = observed_mhc
        # Identify the checkpoint representation actually installed on all real expert ranks.
        from inference.model.magi2_preview import CoreMultiHeadMoE
        backend_counts = [0, 0, 0]
        for module in sampler.model.modules():
            if isinstance(module, CoreMultiHeadMoE) and module.has_real_moe_heads:
                if hasattr(module, "W_gate_nvfp4_blocks") and module.W_gate.dtype == torch.uint8:
                    backend_counts[2] += 1
                elif hasattr(module, "W_gate_scale") and module.W_gate.dtype == torch.float8_e4m3fn:
                    backend_counts[1] += 1
                elif module.W_gate.dtype == torch.bfloat16:
                    backend_counts[0] += 1
                else:
                    raise ValueError("Cannot identify the precision of loaded routed expert weights")
        loaded = torch.tensor(backend_counts, device="cuda")
        dist.all_reduce(loaded)
        modes = [name for name, count in zip(("bf16", "fp8", "nvfp4"), loaded.tolist()) if count]
        if len(modes) != 1:
            raise ValueError(f"Cannot assign one FLOP denominator to routed expert modes {modes}")
        routed_precision = modes[0]
        projection_modules = [m for n, m in sampler.model.named_modules()
                              if n.endswith((".attention.linear_qkv", ".attention.linear_proj"))]
        packed_modes = {("int8-smooth" if hasattr(m, "_attention_smooth_scale") else
                         "int8-group128" if m._attention_int8_group == 128 else "int8-row")
                        for m in projection_modules if hasattr(m, "_attention_w8")}
        if packed_modes and (len(packed_modes) != 1 or
                             not all(hasattr(m, "_attention_w8") for m in projection_modules)):
            raise ValueError("Cannot count FLOPs for partially packed INT8 attention projections")
        projection = next(iter(packed_modes), None)
        if not projection and not any(hasattr(m, "_fp8_weight") for m in projection_modules):
            projection = "bf16"
        split_fp8 = any(n.endswith(".mlp.split_linear") and hasattr(m, "_fp8_weight")
                        for n, m in sampler.model.named_modules())
        sm120 = torch.cuda.get_device_capability() == (12, 0)
        gpu = torch.cuda.get_device_name()
        meta = {"upstream_sha": revision.stdout.strip() or "unavailable",
                "tracked_changes": None if changes.returncode else bool(changes.stdout),
                "counter_sha": UPSTREAM_SHA, "gpu_rank0": gpu, "cards": cards,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "skip_load_model_env": os.getenv("SKIP_LOAD_MODEL"),
                "attention_precision": (os.getenv("MAGI2_SM120_PREVIEW_ATTN") or "bf16") if sm120 else "bf16",
                "attention_projection": projection,
                "attention_ulysses_size": int(os.getenv("MAGI2_SM120_ULYSSES") or psm.get_world_size("cp")),
                "attention_ring_layout": os.getenv("MAGI2_SM120_RING_LAYOUT", "ring"),
                "routed_precision": routed_precision,
                "requested_routed_backend": os.getenv("MAGI2_SM120_MOE") or "bf16",
                "cp": psm.get_world_size("cp"), "ep": psm.get_world_size("ep")}

        def before(model, inputs):
            if getattr(sampler, "_mfu_skip_forward", False):
                return
            packet = sampler.data_proxy.get_saved_data("simple_packed_data")
            branches = []
            for it in packet.items:
                branch = {"video": it.video_token_num + it.total_ref_image_feat_len,
                          "audio": it.audio_feat_len,
                          "text": it.txt_feat_len + it.num_ref_images + int(it.add_time_token)}
                if sum(branch.values()) != it.total_token_num:
                    raise ValueError("Token count disagrees with upstream packing.")
                branches.append(branch)
            pad = sampler.data_proxy.get_saved_data("pad_size")
            if sum(sum(b.values()) for b in branches) + pad != inputs[0].shape[0]:
                raise ValueError("Global token lengths disagree with the preview forward input.")
            if dist.get_rank() == 0 and split_fp8:
                # The candidate does FP8 on global QKV / split for rank chunks >=512.
                # The four modality-specific QKV layers only quantize eligible video chunks.
                total = inputs[0].shape[0]
                useful = total - pad
                base_size, rest = divmod(total, cards)
                video_mask = (inputs[2] == 0).detach().cpu()
                offset = ordinary = video_count = 0
                for rank in range(cards):
                    end = offset + base_size + int(rank < rest)
                    if end - offset >= 512:
                        ordinary += max(0, min(end, useful) - offset)
                    v = int(video_mask[offset:end].sum())
                    if v >= 512:
                        video_count += v
                    offset = end
                current["dense_fp8_counts"] = {"all_tokens_at_threshold": ordinary,
                                                "video_tokens_at_threshold": video_count}
            if count_mhc:
                mhc_calls[0] = 0
                total = inputs[0].shape[0]
                base_size, rem = divmod(total,cards)
                rank = dist.get_rank()
                offset = rank * base_size + min(rank,rem)
                end = offset + base_size + int(rank < rem)
                current["mhc_local_useful_tokens"] = max(0,min(end,total-pad)-offset)
            sampler._profile_step += 1
            current.update(branches=branches, pad_tokens=pad,
                           sample=sampler._profile_sample, step=sampler._profile_step,
                           expected_steps=sampler._profile_expected_steps)
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            current["started_utc_rank0"] = datetime.now(timezone.utc).isoformat()
            current["start"] = time.perf_counter()

        def after(model, inputs, output):
            if getattr(sampler, "_mfu_skip_forward", False):
                return
            torch.cuda.synchronize()
            seconds = time.perf_counter() - current.pop("start")
            end_utc = datetime.now(timezone.utc).isoformat()
            elapsed = torch.tensor(seconds, dtype=torch.float64, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if count_mhc:
                count = torch.tensor(mhc_calls[0] * current["mhc_local_useful_tokens"],device="cuda",dtype=torch.int64)
                dist.all_reduce(count, op=dist.ReduceOp.SUM)
                current["mhc_bf16x2_token_projections"] = int(count.item())
            if dist.get_rank() == 0:
                row = dict(meta, **current, seconds=elapsed.item(), ended_utc_rank0=end_utc)
                trace.write(json.dumps(row) + "\n")
                trace.flush()

        sampler.model.register_forward_pre_hook(before)
        sampler.model.register_forward_hook(after)

    def sample(sampler, sampler_input):
        sampler._profile_sample += 1
        sampler._profile_step = 0
        sampler._profile_expected_steps = len(sampler_input.video_t_list)
        return original_sample(sampler, sampler_input)

    @wraps(original_dist_init)
    def initialize_and_install(config):
        nonlocal original_init, original_sample
        original_dist_init(config)
        # Keep upstream ordering of deterministic settings, CUDA selection and imports.
        from inference.pipeline.sampler import Magi2PreviewSampler
        original_init = Magi2PreviewSampler.__init__
        original_sample = Magi2PreviewSampler.sample
        Magi2PreviewSampler.__init__ = initialize
        Magi2PreviewSampler.sample = sample

    entry._init_distributed = initialize_and_install
    sys.argv = [sys.argv[0], *upstream_args]
    try:
        entry.main()
    finally:
        if trace is not None:
            trace.close()


def summarize(path, skip, bf16_peak, extra_peaks=None, nvfp4_peak=None):
    if nvfp4_peak is not None and (not math.isfinite(nvfp4_peak) or nvfp4_peak <= 0):
        raise ValueError("NVFP4 peak must be finite and positive.")
    if skip < 0 or (bf16_peak is not None and (not math.isfinite(bf16_peak) or bf16_peak <= 0)):
        raise ValueError("skip-first must be nonnegative and BF16 peak must be finite and positive.")
    groups = defaultdict(list)
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            groups[row["sample"]].append(row)
    if not groups:
        raise ValueError("Trace contains no completed preview forwards.")
    result = []
    for sample_id, rows in groups.items():
        expected = rows[0]["expected_steps"]
        cards = rows[0]["cards"]
        if type(cards) is not int or cards < 1 or type(expected) is not int or expected < 1:
            raise ValueError("Invalid world size or expected number of steps.")
        if [r["step"] for r in rows] != list(range(1, len(rows) + 1)) or len(rows) > expected:
            raise ValueError("Missing, duplicate or unexpected steps within sample.")
        totals = defaultdict(int)
        seconds_total = 0
        for r in rows:
            if (r["cards"] != cards or r["expected_steps"] != expected
                    or not math.isfinite(r["seconds"]) or r["seconds"] <= 0):
                raise ValueError("Inconsistent step metadata or invalid elapsed time.")
            flops = useful_flops(r["branches"], r.get("attention_precision", "bf16"),
                                 r.get("routed_precision", "bf16"), r.get("dense_fp8_counts"),
                                 r.get("mhc_bf16x2_token_projections",0),
                                 attention_projection=r.get("attention_projection"))
            if r["step"] > skip:
                seconds_total += r["seconds"]
                for name, number in flops.items():
                    totals[name] += number
        if not seconds_total:
            raise ValueError(f"Sample {sample_id} has no completed steps after warmup.")
        counted = sum(totals.values())
        bf16_direct = sum(n for name, n in totals.items() if name.endswith("_bf16"))
        bf16_dual = sum(n for name, n in totals.items() if name.endswith("_bf16x2"))
        bf16 = bf16_direct + bf16_dual
        out = {"sample": sample_id, "expected_steps": expected, "observed_steps": len(rows),
               "complete_for_requested_steps": len(rows) == expected, "warmup_steps_excluded": skip,
               "timed_steps": len(rows)-skip, "cards": cards, "preview_forward_seconds": seconds_total,
               "flops_by_term": dict(totals), "useful_matrix_flops": counted,
               "useful_tflops_per_gpu": counted / (cards * seconds_total * 1e12),
               "bf16_matrix_share": bf16 / counted,
               "direct_bf16_matrix_share": bf16_direct / counted,
               "dual_bf16_useful_matrix_share": bf16_dual / counted,
               "fp4_matrix_share": sum(n for k, n in totals.items() if k.endswith("_fp4")) / counted,
               "fp8_matrix_share": sum(n for k, n in totals.items() if k.endswith("_fp8")) / counted,
               "int8_matrix_share": sum(n for k, n in totals.items() if k.endswith("_int8")) / counted}
        if bf16_peak is not None:
            out.update(reference_dense_bf16_tflops_per_gpu=bf16_peak,
                       bf16_reference_mfu_percent=100 * out["useful_tflops_per_gpu"] / bf16_peak,
                       bf16_only_contribution_percent=100 * bf16 / (cards * seconds_total * 1e12 * bf16_peak))
        if extra_peaks:
            if bf16_peak is None or any(not math.isfinite(x) or x <= 0 for x in extra_peaks):
                raise ValueError("Weighted MFU needs positive, finite BF16, FP8, INT8, FP32 and TF32 per-GPU peaks.")
            fp8_peak, int8_peak, fp32_peak, tf32_peak = extra_peaks
            if out["fp4_matrix_share"] and nvfp4_peak is None:
                raise ValueError("Supply --nvfp4-peak (dense NVFP4 TFLOP/s per GPU) for FP4 weighted MFU.")
            def normalized(aux_peak,dual_bf16_dots=1):
                peaks = {"fp4": nvfp4_peak, "bf16": bf16_peak, "fp8": fp8_peak, "int8": int8_peak, "operands": aux_peak, "bf16x2": bf16_peak / dual_bf16_dots}
                return 100 * sum(f / peaks[name.rsplit("_", 1)[-1]] for name, f in totals.items()) / (1e12 * cards * seconds_total)
            out["assumed_peaks_tops_or_tflops_per_gpu"] = {
                "BF16": bf16_peak, "FP8": fp8_peak, "INT8": int8_peak, "FP32": fp32_peak, "TF32": tf32_peak}
            if nvfp4_peak is not None:
                out["assumed_peaks_tops_or_tflops_per_gpu"]["NVFP4"] = nvfp4_peak
            out["weighted_mfu_percent_fp32_operands_at_tf32_peak"] = normalized(tf32_peak)
            out["weighted_mfu_percent_fp32_operands_at_fp32_peak"] = normalized(fp32_peak)
            if any(k.endswith("_bf16x2") for k in totals):
                out["weighted_including_dual_bf16_extra_dot_percent"] = [normalized(tf32_peak,2),normalized(fp32_peak,2)]
        result.append(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("capture")
    c.add_argument("--trace", type=Path, required=True)
    c.add_argument("upstream", nargs=argparse.REMAINDER)
    s = commands.add_parser("summarize")
    s.add_argument("trace", type=Path)
    s.add_argument("--skip-first", type=int, default=0, help="Warmup steps excluded per sample.")
    s.add_argument("--bf16-peak", type=float, help="Per-GPU dense BF16 in decimal TFLOP/s.")
    s.add_argument("--nvfp4-peak", type=float, help="Per-GPU dense NVFP4 TFLOP/s at the chosen reference clock.")
    s.add_argument("--mixed-peaks", type=float, nargs=4, metavar=("FP8", "INT8", "FP32", "TF32"),
                   help="Dense FP8/INT8/FP32/TF32 reference peaks per GPU. Report both FP32-operand endpoint assumptions.")
    args = parser.parse_args()
    if args.command == "capture":
        options = args.upstream[1:] if args.upstream[:1] == ["--"] else args.upstream
        capture(args.trace, options)
    else:
        print(json.dumps(summarize(args.trace, args.skip_first, args.bf16_peak, args.mixed_peaks, args.nvfp4_peak), indent=2))


if __name__ == "__main__":
    main()
