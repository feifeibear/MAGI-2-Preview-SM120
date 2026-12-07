#!/usr/bin/env python3
"""Pure-Python profiler summary & artifact-budget utilities for M1-PF v2.4.1 (Preview 8-NFE only, <=512 MiB cap).

v2.4.1 methodological guardrails:
  - Raw async CUDA kernels are NEVER heuristically assigned to steps via CPU launch windows or nearest CPU start;
    step_kernel_attribution is explicitly marked unattributed_async_launch_offline_trace_required with per-category
    step diffs suppressed until offline correlation on raw Rank 0/1 Chrome traces.
  - Per-rank merged CUDA event span is explicitly labeled captured_cuda_event_coverage (NOT SM utilization,
    NOT true GPU idle, and NOT dependency critical path); overlapped raw sums remain explicitly labeled.
  - Default-stream torch.cuda.Event step durations are reported separately as step_timing_cuda_events_only.
  - Fail-closed artifact budget check enforces 8/8 rank summaries, rank 0/1 gzipped traces, and <=512 MiB total.
"""

from __future__ import annotations

from collections import defaultdict
import gzip
from pathlib import Path
import re
import shutil
import statistics
from typing import Any

MAX_PROFILE_ARTIFACT_BYTES = 512 * 1024 * 1024  # 512 MiB hard cap

_NCCL_RE = re.compile(r"nccl|allreduce|all_reduce|allgather|all_gather|reducescatter|reduce_scatter|alltoall|all_to_all|sendrecv|c10d", re.I)
_ATTN_RE = re.compile(r"flash|fmha|sdpa|attention|attn|sink|sage|xformers|cu_seqlens|mha_", re.I)
_GEMM_RE = re.compile(r"gemm|cutlass|cublas|nvjet|scaled_mm|grouped_mm|blockscale|fp4|fp8|moe|matmul|\bbmm\b|wgmma|tcgen05|mma_|dot_|linear", re.I)
_PW_RE = re.compile(
    r"elementwise|vectorized|unrolled|memcpy|memset|copy|cat|concat|layernorm|rmsnorm|groupnorm|silu|gelu|rope|rotary|"
    r"cast|quant|dequant|transpose|permute|slice|index|scatter|gather|reduce|softmax|dropout|fill|triu|tril|arange|clamp|norm|scale",
    re.I,
)
_CPU_WAIT_RE = re.compile(
    r"cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cudaLaunchKernel|cudaMemcpy|cuMem|cudaMalloc|cudaFree|CachingAllocator|nccl|c10d|wait|barrier|synchronize",
    re.I,
)

ALL_CUDA_CATEGORIES = (
    "nccl_comm",
    "attention_sink",
    "moe_dense_gemm",
    "pointwise_copy_norm",
    "other_cuda",
)


def classify_cuda_kernel(name: str) -> str:
    n = name or ""
    if _NCCL_RE.search(n):
        return "nccl_comm"
    if _ATTN_RE.search(n):
        return "attention_sink"
    if _GEMM_RE.search(n):
        return "moe_dense_gemm"
    if _PW_RE.search(n):
        return "pointwise_copy_norm"
    return "other_cuda"


def merge_intervals_us(intervals: list[tuple[float, float]]) -> float:
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0.0
    valid.sort()
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def compute_exclusive_category_us(cat_intervals: dict[str, list[tuple[float, float]]]) -> dict[str, float]:
    merged_per_cat: dict[str, list[tuple[float, float]]] = {}
    for cat, ivs in cat_intervals.items():
        valid = sorted((s, e) for s, e in ivs if e > s)
        out: list[tuple[float, float]] = []
        for s, e in valid:
            if out and s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        merged_per_cat[cat] = out

    events: list[tuple[float, int, str]] = []
    for cat, ivs in merged_per_cat.items():
        for s, e in ivs:
            events.append((s, 1, cat))
            events.append((e, -1, cat))
    events.sort(key=lambda x: (x[0], x[1]))

    active: set[str] = set()
    excl: dict[str, float] = {c: 0.0 for c in ALL_CUDA_CATEGORIES}
    prev_t: float | None = None
    for t, delta, cat in events:
        if prev_t is not None and t > prev_t and len(active) == 1:
            only_cat = next(iter(active))
            excl[only_cat] = excl.get(only_cat, 0.0) + (t - prev_t)
        if delta == 1:
            active.add(cat)
        else:
            active.discard(cat)
        prev_t = t
    return excl


def summarize_profile_intervals(
    *,
    rank: int,
    wall_span_ms: float,
    cuda_events: list[dict[str, Any]],
    cpu_events: list[dict[str, Any]],
    step_cuda_event_ms: list[float],
) -> dict[str, Any]:
    """Compute overall captured-event coverage & category stats without guessing async step attribution."""
    all_ivs: list[tuple[float, float]] = []
    cat_ivs: dict[str, list[tuple[float, float]]] = {c: [] for c in ALL_CUDA_CATEGORIES}
    cat_raw_us: dict[str, float] = {c: 0.0 for c in ALL_CUDA_CATEGORIES}
    cat_counts: dict[str, int] = {c: 0 for c in ALL_CUDA_CATEGORIES}
    cat_kernel_us: dict[str, dict[str, float]] = {c: defaultdict(float) for c in ALL_CUDA_CATEGORIES}

    for ev in cuda_events:
        s = float(ev["start_us"])
        e = float(ev["end_us"])
        dur = max(0.0, e - s)
        if dur <= 0.0:
            continue
        name = str(ev.get("name", ""))
        cat = classify_cuda_kernel(name)
        all_ivs.append((s, e))
        cat_ivs[cat].append((s, e))
        cat_raw_us[cat] += dur
        cat_counts[cat] += 1
        cat_kernel_us[cat][name] += dur

    captured_union_ms = merge_intervals_us(all_ivs) / 1000.0
    raw_sum_ms = sum(cat_raw_us.values()) / 1000.0
    uncovered_gap_ms = max(0.0, wall_span_ms - captured_union_ms)
    overlap_factor = round(raw_sum_ms / captured_union_ms, 4) if captured_union_ms > 0 else 0.0
    excl_us = compute_exclusive_category_us(cat_ivs)

    categories_out: dict[str, Any] = {}
    for c in ALL_CUDA_CATEGORIES:
        union_ms = merge_intervals_us(cat_ivs[c]) / 1000.0
        excl_ms = excl_us.get(c, 0.0) / 1000.0
        ov_ms = max(0.0, union_ms - excl_ms)
        top_k = sorted(cat_kernel_us[c].items(), key=lambda kv: kv[1], reverse=True)[:8]
        categories_out[c] = {
            "raw_cuda_ms_overlapped": round(cat_raw_us[c] / 1000.0, 3),
            "union_cuda_ms": round(union_ms, 3),
            "exclusive_cuda_ms": round(excl_ms, 3),
            "overlapped_with_other_cat_ms": round(ov_ms, 3),
            "kernel_count": cat_counts[c],
            "top_kernels": [{"name": k[:160], "raw_ms": round(v / 1000.0, 3)} for k, v in top_k],
        }

    cpu_wait_by_op: dict[str, float] = defaultdict(float)
    cpu_wait_total_us = 0.0
    for cev in cpu_events:
        nm = str(cev.get("name", ""))
        dur = max(0.0, float(cev.get("dur_us", 0.0)))
        if dur > 0 and _CPU_WAIT_RE.search(nm):
            cpu_wait_total_us += dur
            cpu_wait_by_op[nm] += dur
    top_cpu_waits = sorted(cpu_wait_by_op.items(), key=lambda kv: kv[1], reverse=True)[:10]

    s0_event_ms = step_cuda_event_ms[0] if step_cuda_event_ms else 0.0
    s1_7_events = step_cuda_event_ms[1:] if len(step_cuda_event_ms) > 1 else []
    med_s1_7 = statistics.median(s1_7_events) if s1_7_events else 0.0

    return {
        "schema": "m1_pf_rank_summary_v2_4_1",
        "rank": rank,
        "scope": "preview_8nfe_only",
        "captured_cuda_event_coverage": {
            "not_sm_utilization_or_dependency_critical_path": True,
            "wall_span_ms": round(wall_span_ms, 3),
            "captured_cuda_event_union_ms": round(captured_union_ms, 3),
            "uncovered_wall_gap_ms": round(uncovered_gap_ms, 3),
            "uncovered_wall_gap_note": "wall_span_minus_captured_cuda_event_union_not_true_gpu_idle",
            "captured_cuda_event_coverage_ratio": round(captured_union_ms / wall_span_ms, 4) if wall_span_ms > 0 else 0.0,
        },
        "overlapped_raw_sum_not_critical_path": {
            "overlapped_sum_not_critical_path": True,
            "raw_cuda_kernel_sum_ms": round(raw_sum_ms, 3),
            "overlap_factor": overlap_factor,
        },
        "categories": categories_out,
        "cpu_wait_and_sync": {
            "cpu_wait_sync_total_ms": round(cpu_wait_total_us / 1000.0, 3),
            "top_cpu_wait_ops": [{"name": k[:160], "cpu_ms": round(v / 1000.0, 3)} for k, v in top_cpu_waits],
        },
        "step_timing_cuda_events_only": {
            "source": "default_stream_torch_cuda_event_pairs",
            "step_cuda_event_ms": step_cuda_event_ms,
            "step0_cuda_event_ms": round(s0_event_ms, 3),
            "median_step1_7_cuda_event_ms": round(med_s1_7, 3),
            "step0_minus_median_step1_7_cuda_event_ms": round(s0_event_ms - med_s1_7, 3),
        },
        "step_kernel_attribution": {
            "status": "unattributed_async_launch_offline_trace_required",
            "reason": "async_cuda_kernels_not_guessed_by_cpu_window_use_raw_chrome_trace_correlation_offline",
            "category_raw_delta_ms": None,
            "top_step0_extra_kernels": [],
        },
    }


def extract_and_summarize_torch_profiler(
    prof: Any,
    *,
    rank: int,
    wall_span_ms: float,
    step_cuda_event_ms: list[float],
) -> dict[str, Any]:
    """Extract raw CPU & CUDA events from torch.profiler without heuristic CPU-window step guessing."""
    raw_evs = list(prof.events())
    cpu_events: list[dict[str, Any]] = []
    cuda_events: list[dict[str, Any]] = []

    for ev in raw_evs:
        nm = str(getattr(ev, "name", ""))
        tr = getattr(ev, "time_range", None)
        s_us = float(tr.start) if tr is not None else 0.0
        e_us = float(tr.end) if tr is not None else 0.0
        dev_type = str(getattr(ev, "device_type", ""))
        is_cuda = ("CUDA" in dev_type.upper()) or (getattr(ev, "device_time_total", 0) > 0 and getattr(ev, "cpu_time_total", 0) == 0)
        if not is_cuda:
            cpu_events.append({"name": nm, "dur_us": max(0.0, e_us - s_us)})
        elif e_us > s_us:
            cuda_events.append({"name": nm, "start_us": s_us, "end_us": e_us})

    return summarize_profile_intervals(
        rank=rank,
        wall_span_ms=wall_span_ms,
        cuda_events=cuda_events,
        cpu_events=cpu_events,
        step_cuda_event_ms=step_cuda_event_ms,
    )


def gzip_file_and_remove_src(src_path: Path, dst_gz: Path) -> int:
    with src_path.open("rb") as f_in, gzip.open(dst_gz, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)
    src_path.unlink()
    return dst_gz.stat().st_size


def enforce_profile_artifact_budget(
    profile_dir: Path,
    *,
    expected_world: int = 8,
    trace_ranks: tuple[int, ...] = (0, 1),
    max_bytes: int = MAX_PROFILE_ARTIFACT_BYTES,
) -> tuple[bool, list[str], dict[str, Any]]:
    errs: list[str] = []
    if not profile_dir.is_dir():
        return False, [f"missing profile_dir: {profile_dir}"], {}

    for r in range(expected_world):
        p = profile_dir / f"profile_summary_rank{r}.json"
        if not p.is_file() or p.stat().st_size <= 0:
            errs.append(f"missing or empty {p.name}")
    for r in trace_ranks:
        p = profile_dir / f"trace_rank{r}.json.gz"
        if not p.is_file() or p.stat().st_size <= 0:
            errs.append(f"missing or empty {p.name}")

    files_sizes: dict[str, int] = {}
    total_bytes = 0
    for f in sorted(profile_dir.iterdir()):
        if f.is_file():
            sz = f.stat().st_size
            files_sizes[f.name] = sz
            total_bytes += sz

    if total_bytes > max_bytes:
        errs.append(f"profile artifact total_bytes={total_bytes} exceeds cap {max_bytes}")

    report = {
        "profile_dir": str(profile_dir),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "max_bytes": max_bytes,
        "files_bytes": files_sizes,
    }
    return len(errs) == 0, errs, report
