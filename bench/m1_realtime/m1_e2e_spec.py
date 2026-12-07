#!/usr/bin/env python3
"""Milestone-1 (non-Refiner 272p / 540p, 15s hot E2E) frozen spec, grid, redlines, and accounting (v2.3.1).

v2.3.1 surgical delta over v2.3 (closing all 4 M1-H review items):
  1. Immediate stage early-stop: validate_stage_mem_snapshot() runs right after EACH stage gather
     (text_enc, preview_denoise, decode_and_mux, post_verify). On any telemetry violation or alloc_retries_delta>0
     or ooms_delta>0, immediately writes terminal HARD_FAIL and SKIPS all subsequent GPU stages (never runs
     denoise/decode/post_verify after a text_enc allocator breach!).
  2. Continuous cumulative allocator coverage: stage_mem_fn returns continuous cumulative deltas (no blind
     inter-stage reset gaps) plus a post_verify boundary check covering post-decode collectives/syncs.
  3. Strict fail-closed telemetry validation: requires exact unique ranks 0..world-1, non-negative int (non-bool)
     alloc_retries_delta & ooms_delta, and finite non-negative driver/PyTorch GiB fields. Missing/invalid
     telemetry immediately fails closed (HARD_FAIL_TELEMETRY_INVALID) and never defaults to 0!
  4. Exact text_enc_invocations == 1 in fixed-prompt diag mode (rejects BOTH 0 and >=2!).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

FROZEN_T_PREV_LATENT = 48
FROZEN_VAE_NATIVE_FRAMES = 4 * (FROZEN_T_PREV_LATENT - 1) + 1  # 189
FROZEN_EXPORTED_VIDEO_FRAMES = 188
FROZEN_VIDEO_FPS = 12.5
FROZEN_EXPORTED_VIDEO_DURATION_S = FROZEN_EXPORTED_VIDEO_FRAMES / FROZEN_VIDEO_FPS  # 15.04
FROZEN_VIDEO_TARGET_S = 15.00
FROZEN_VIDEO_QUANT_TOL_S = 1.0 / FROZEN_VIDEO_FPS  # 0.08

FROZEN_AUDIO_LATENT_FPS = 25.0
FROZEN_AUDIO_TARGET_S = 15.00
FROZEN_AUDIO_LATENT_LENGTH = int(round(FROZEN_AUDIO_TARGET_S * FROZEN_AUDIO_LATENT_FPS))  # 375
FROZEN_AUDIO_SAMPLE_RATE = 44100
FROZEN_AUDIO_CHANNELS = 2
FROZEN_AUDIO_PCM_TARGET_SAMPLES = int(round(FROZEN_AUDIO_TARGET_S * FROZEN_AUDIO_SAMPLE_RATE))  # 661500
FROZEN_AUDIO_PCM_TOL_S = 0.02
FROZEN_AUDIO_AAC_TOL_S = 0.06

FROZEN_REALTIME_GATE_S = 15.00
FROZEN_EXPECTED_FORWARD_COUNT = 8
FROZEN_MAX_BLACK_FRAME_RATIO = 0.0
FROZEN_BLACK_FRAME_MEAN_THRESH = 2.0
FROZEN_BLACK_FRAME_P99_THRESH = 10.0
FROZEN_FLASH_DELTA_THRESH = 35.0
FROZEN_MAX_FLASH_SPIKE_RATIO = 0.05
FROZEN_MIN_AUDIO_RMS = 1e-5
FROZEN_MAX_AUDIO_CLIP_ABS = 1.0

EXPECTED_HELPER_SHA = "048ba0ecf15d293afea8c73560a71806205a3166979e359c3d6baf7c9fe4207c"
EXPECTED_MERGED_POST_FP = "148b6f411a83143924964ded9004457212ebbaea1cc9b9ef38b1d53109d199e3"

M1_RESOLUTIONS: dict[str, dict[str, int]] = {
    "272p": {"width": 448, "height": 256, "latent_w": 28, "latent_h": 16},
    "540p": {"width": 896, "height": 512, "latent_w": 56, "latent_h": 32},
}

V2_8NFE_SIGMAS: tuple[float, ...] = (
    0.9998570084571838,
    0.9807354211807251,
    0.9543717503547668,
    0.922400951385498,
    0.87478107213974,
    0.8107281923294067,
    0.6997198462486267,
    0.5109485983848572,
    0.0,
)

M1_CANDIDATE_SPECS: dict[str, dict[str, str]] = {
    "T4_nvfp4_4over6_sm120_ep4": {
        "ckpt_subdir": "ckpt_nvfp4_4over6",
        "quant_enable": "1",
        "ep_size": "4",
        "preview_attn": "nvfp4-sm120",
        "exchange": "fp8",
        "expected_recipe": "nvfp4-4over6",
        "expected_moe_fmt": "nvfp4",
        "expected_dense_fmt": "nvfp4",
    },
    "T4b_nvfp4_4over6_sm120_ep4_bf16exch": {
        "ckpt_subdir": "ckpt_nvfp4_4over6",
        "quant_enable": "1",
        "ep_size": "4",
        "preview_attn": "nvfp4-sm120",
        "exchange": "bf16",
        "expected_recipe": "nvfp4-4over6",
        "expected_moe_fmt": "nvfp4",
        "expected_dense_fmt": "nvfp4",
    },
    "T3_nvfp4_4over6_fa2_ep4": {
        "ckpt_subdir": "ckpt_nvfp4_4over6",
        "quant_enable": "1",
        "ep_size": "4",
        "preview_attn": "fa2",
        "exchange": "fp8",
        "expected_recipe": "nvfp4-4over6",
        "expected_moe_fmt": "nvfp4",
        "expected_dense_fmt": "nvfp4",
    },
    "T2b_fp8moe_bf16dense_sm120_ep4_bf16exch": {
        "ckpt_subdir": "ckpt_T2_fp8moe_bf16dense",
        "quant_enable": "1",
        "ep_size": "4",
        "preview_attn": "nvfp4-sm120",
        "exchange": "bf16",
        "expected_recipe": "fp8-moe-bf16-dense",
        "expected_moe_fmt": "fp8",
        "expected_dense_fmt": "bf16",
    },
    "T1_bf16_fa2_ep8": {
        "ckpt_subdir": "ckpt_T1_bf16",
        "quant_enable": "0",
        "ep_size": "8",
        "preview_attn": "fa2",
        "exchange": "bf16",
        "expected_recipe": "bf16",
        "expected_moe_fmt": "bf16",
        "expected_dense_fmt": "bf16",
    },
}


@dataclass(frozen=True)
class M1RequestSpec:
    req_idx: int
    req_id: str
    resolution: str
    phase: str
    phase_iter: int
    width: int
    height: int
    latent_w: int
    latent_h: int
    t_prev_latent: int
    audio_latent_length: int
    prompt_id: str
    prompt_text: str
    prompt_sha256: str
    seed: int
    bucket: str = ""
    scheduled_cold_post_init: bool = False


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, ensure_ascii=False)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _parse_finite_float(val: Any, name: str) -> tuple[float | None, str | None]:
    if isinstance(val, bool) or val is None:
        return None, f"{name} missing or bool ({val!r})"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None, f"{name} non-numeric ({val!r})"
    if not math.isfinite(f):
        return None, f"{name} non-finite ({val!r})"
    return f, None


def _parse_exact_int(val: Any, name: str) -> tuple[int | None, str | None]:
    if isinstance(val, bool) or val is None:
        return None, f"{name} missing or bool ({val!r})"
    if isinstance(val, int):
        return val, None
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None, f"{name} non-integer float ({val!r})"
        return int(val), None
    try:
        return int(val), None
    except (TypeError, ValueError):
        return None, f"{name} non-integer ({val!r})"


def _parse_strict_nonneg_int(val: Any, name: str) -> tuple[int | None, str | None]:
    """Strict non-negative int only (rejects bool, float, str, None, negative)."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None, f"{name} must be non-negative int (got {val!r})"
    return val, None


def extract_raw_allocator_counts(raw_stats: Any) -> tuple[bool, int | None, int | None, list[str]]:
    """Strict producer validator for torch.cuda.memory_stats() — NEVER fabricates 0 or coerces via int()!"""
    if not isinstance(raw_stats, dict):
        return False, None, None, [f"raw_stats must be dict (got {type(raw_stats).__name__})"]
    errs: list[str] = []
    vals: dict[str, int] = {}
    for key in ("num_alloc_retries", "num_ooms"):
        if key not in raw_stats:
            errs.append(f"raw_stats missing required key {key!r}")
            continue
        raw_v = raw_stats[key]
        if type(raw_v) is not int or raw_v < 0:
            errs.append(f"raw_stats[{key!r}] must be non-bool non-negative int (got {raw_v!r} type={type(raw_v).__name__})")
        else:
            vals[key] = raw_v
    if errs:
        return False, None, None, errs
    return True, vals["num_alloc_retries"], vals["num_ooms"], []


def build_init_alloc_entry(
    rank: int,
    raw_stats: Any,
    driver_free_bytes: Any,
    driver_total_bytes: Any,
) -> dict[str, Any]:
    """Strict producer for pre-loop init baseline entry (no fabricated 0s)."""
    ok, retries, ooms, errs = extract_raw_allocator_counts(raw_stats)
    fb, fb_err = _parse_finite_float(driver_free_bytes, "driver_free_bytes")
    tb, tb_err = _parse_finite_float(driver_total_bytes, "driver_total_bytes")
    if fb_err or fb is None or fb < 0.0:
        errs.append(fb_err or f"invalid driver_free_bytes={driver_free_bytes!r}")
    if tb_err or tb is None or tb <= 0.0:
        errs.append(tb_err or f"invalid driver_total_bytes={driver_total_bytes!r}")
    if not ok or errs or retries is None or ooms is None or fb is None or tb is None:
        return {
            "rank": rank,
            "telemetry_valid": False,
            "telemetry_errors": errs,
            "init_num_alloc_retries": None,
            "init_num_ooms": None,
            "init_driver_free_gib": None,
            "init_driver_total_gib": None,
        }
    return {
        "rank": rank,
        "telemetry_valid": True,
        "telemetry_errors": [],
        "init_num_alloc_retries": retries,
        "init_num_ooms": ooms,
        "init_driver_free_gib": round(fb / (1024 ** 3), 3),
        "init_driver_total_gib": round(tb / (1024 ** 3), 3),
    }


def build_stage_mem_snapshot(
    rank: int,
    raw_stats: Any,
    alloc_cursor: dict[str, int],
    peak_alloc_bytes: Any,
    peak_reserved_bytes: Any,
    driver_free_bytes: Any,
    driver_total_bytes: Any,
) -> dict[str, Any]:
    """Strict producer for continuous per-stage memory/allocator snapshot (no fabricated 0s)."""
    ok, cur_retries, cur_ooms, errs = extract_raw_allocator_counts(raw_stats)
    pa, e1 = _parse_finite_float(peak_alloc_bytes, "peak_alloc_bytes")
    pr, e2 = _parse_finite_float(peak_reserved_bytes, "peak_reserved_bytes")
    fb, e3 = _parse_finite_float(driver_free_bytes, "driver_free_bytes")
    tb, e4 = _parse_finite_float(driver_total_bytes, "driver_total_bytes")
    for e, v, nm, pos in (
        (e1, pa, "peak_alloc_bytes", False),
        (e2, pr, "peak_reserved_bytes", False),
        (e3, fb, "driver_free_bytes", False),
        (e4, tb, "driver_total_bytes", True),
    ):
        if e or v is None or (v <= 0.0 if pos else v < 0.0):
            errs.append(e or f"invalid {nm}={v!r}")
    if ok and cur_retries is not None and cur_ooms is not None:
        if cur_retries < alloc_cursor["retries"]:
            errs.append(f"num_alloc_retries regressed: {cur_retries} < cursor {alloc_cursor['retries']}")
        if cur_ooms < alloc_cursor["ooms"]:
            errs.append(f"num_ooms regressed: {cur_ooms} < cursor {alloc_cursor['ooms']}")
    if not ok or errs or cur_retries is None or cur_ooms is None or pa is None or pr is None or fb is None or tb is None:
        return {
            "rank": rank,
            "telemetry_valid": False,
            "telemetry_errors": errs,
            "peak_alloc_gib": None,
            "peak_reserved_gib": None,
            "alloc_retries_delta": None,
            "ooms_delta": None,
            "cum_alloc_retries": None,
            "cum_ooms": None,
            "driver_free_gib": None,
            "driver_used_gib": None,
            "driver_total_gib": None,
        }
    d_retries = cur_retries - alloc_cursor["retries"]
    d_ooms = cur_ooms - alloc_cursor["ooms"]
    alloc_cursor["retries"] = cur_retries
    alloc_cursor["ooms"] = cur_ooms
    return {
        "rank": rank,
        "telemetry_valid": True,
        "telemetry_errors": [],
        "peak_alloc_gib": round(pa / (1024 ** 3), 3),
        "peak_reserved_gib": round(pr / (1024 ** 3), 3),
        "alloc_retries_delta": d_retries,
        "ooms_delta": d_ooms,
        "cum_alloc_retries": cur_retries,
        "cum_ooms": cur_ooms,
        "driver_free_gib": round(fb / (1024 ** 3), 3),
        "driver_used_gib": round((tb - fb) / (1024 ** 3), 3),
        "driver_total_gib": round(tb / (1024 ** 3), 3),
    }


def build_final_alloc_entry(
    rank: int,
    raw_stats: Any,
    init_cursor: dict[str, int],
    driver_free_bytes: Any,
    driver_total_bytes: Any,
) -> dict[str, Any]:
    """Strict producer for final post-loop per-rank allocator snapshot (no fabricated 0s)."""
    ok, fin_retries, fin_ooms, errs = extract_raw_allocator_counts(raw_stats)
    fb, e1 = _parse_finite_float(driver_free_bytes, "driver_free_bytes")
    tb, e2 = _parse_finite_float(driver_total_bytes, "driver_total_bytes")
    if e1 or fb is None or fb < 0.0:
        errs.append(e1 or f"invalid driver_free_bytes={driver_free_bytes!r}")
    if e2 or tb is None or tb <= 0.0:
        errs.append(e2 or f"invalid driver_total_bytes={driver_total_bytes!r}")
    if ok and fin_retries is not None and fin_ooms is not None:
        if fin_retries < init_cursor["retries"]:
            errs.append(f"final num_alloc_retries {fin_retries} < init {init_cursor['retries']}")
        if fin_ooms < init_cursor["ooms"]:
            errs.append(f"final num_ooms {fin_ooms} < init {init_cursor['ooms']}")
    if not ok or errs or fin_retries is None or fin_ooms is None or fb is None or tb is None:
        return {
            "rank": rank,
            "telemetry_valid": False,
            "telemetry_errors": errs,
            "final_num_alloc_retries": None,
            "final_num_ooms": None,
            "loop_total_alloc_retries_delta": None,
            "loop_total_ooms_delta": None,
            "final_driver_free_gib": None,
            "final_driver_total_gib": None,
        }
    return {
        "rank": rank,
        "telemetry_valid": True,
        "telemetry_errors": [],
        "final_num_alloc_retries": fin_retries,
        "final_num_ooms": fin_ooms,
        "loop_total_alloc_retries_delta": fin_retries - init_cursor["retries"],
        "loop_total_ooms_delta": fin_ooms - init_cursor["ooms"],
        "final_driver_free_gib": round(fb / (1024 ** 3), 3),
        "final_driver_total_gib": round(tb / (1024 ** 3), 3),
    }


def validate_final_allocator_totals(
    final_items: Any,
    expected_world: int,
) -> tuple[bool, str, list[str], dict[str, Any]]:
    """Strict fail-closed gate on final post-loop cumulative allocator totals across all ranks."""
    errs: list[str] = []
    if not isinstance(final_items, list) or len(final_items) != expected_world:
        return (
            False,
            "HARD_FAIL_FINAL_TELEMETRY_INVALID",
            [f"final_allocator_totals: expected list of {expected_world} ranks, got {type(final_items).__name__}"],
            {},
        )
    seen_ranks: set[int] = set()
    max_loop_retries = 0
    max_loop_ooms = 0
    for idx, item in enumerate(final_items):
        if not isinstance(item, dict):
            errs.append(f"final[{idx}]: not a dict")
            continue
        if item.get("telemetry_valid") is False:
            errs.append(f"final[{idx}]: producer telemetry invalid: {item.get('telemetry_errors')}")
            continue
        r_val, r_err = _parse_strict_nonneg_int(item.get("rank"), f"final[{idx}].rank")
        if r_err or r_val is None or r_val >= expected_world:
            errs.append(r_err or f"final[{idx}].rank={r_val} out of range")
        elif r_val in seen_ranks:
            errs.append(f"final: duplicate rank={r_val}")
        else:
            seen_ranks.add(r_val)
        for k in ("final_num_alloc_retries", "final_num_ooms", "loop_total_alloc_retries_delta", "loop_total_ooms_delta"):
            v, e = _parse_strict_nonneg_int(item.get(k), f"final[r={r_val}].{k}")
            if e or v is None:
                errs.append(e or f"missing {k}")
            elif k == "loop_total_alloc_retries_delta":
                max_loop_retries = max(max_loop_retries, v)
            elif k == "loop_total_ooms_delta":
                max_loop_ooms = max(max_loop_ooms, v)
        for fk, pos in (("final_driver_free_gib", False), ("final_driver_total_gib", True)):
            fv, fe = _parse_finite_float(item.get(fk), f"final[r={r_val}].{fk}")
            if fe or fv is None or (fv <= 0.0 if pos else fv < 0.0):
                errs.append(fe or f"invalid {fk}={fv}")
    if seen_ranks != set(range(expected_world)):
        errs.append(f"final: incomplete ranks; missing={sorted(set(range(expected_world)) - seen_ranks)}")
    if errs:
        return False, "HARD_FAIL_FINAL_TELEMETRY_INVALID", errs, {}
    summary = {
        "max_loop_total_alloc_retries_delta": max_loop_retries,
        "max_loop_total_ooms_delta": max_loop_ooms,
    }
    if max_loop_ooms > 0 or max_loop_retries > 0:
        return (
            False,
            "HARD_FAIL_FINAL_ALLOCATOR_OOM_OR_RETRY",
            [f"final post-loop allocator breach: max_loop_total_ooms_delta={max_loop_ooms}, max_loop_total_alloc_retries_delta={max_loop_retries} (must be 0)"],
            summary,
        )
    return True, "OK", [], summary


def apply_final_allocator_gate(
    summary: dict[str, Any],
    final_items: Any,
    *,
    expected_world: int,
    expected_planned: int,
    dev_mode: bool,
) -> bool:
    """Apply final post-loop cumulative allocator gate to summary and return final batch pass/fail boolean."""
    ok_fin, fin_status, fin_reasons, fin_sum = validate_final_allocator_totals(final_items, expected_world)
    summary["final_allocator_gate"] = {
        "passed": ok_fin,
        "status": fin_status,
        "reasons": fin_reasons,
        "summary": fin_sum,
    }
    summary["allocator_coverage_boundary"] = {
        "included": "pre-loop init snapshot through per-rank final post-loop snapshot (covers all stages, inter-stage collectives, and final request post_verify_tail gather)",
        "excluded_post_final_snapshot": [
            "final_all_gather_object",
            "m1_summary_json_write",
            "post_summary_barrier",
            "destroy_process_group",
        ],
        "init_phase_reported_separately": True,
    }
    if not ok_fin:
        summary["aborted"] = True
        prev_reason = summary.get("abort_reason")
        summary["abort_reason"] = f"{prev_reason};final_gate:{fin_status}" if prev_reason else f"final_gate:{fin_status}"
        summary["m1_all_pass"] = False
        return False
    if dev_mode:
        return (not summary.get("aborted", True)) and (summary.get("denominators", {}).get("qualified") == expected_planned)
    return (not summary.get("aborted", True)) and bool(summary.get("m1_all_pass", False))


def validate_stage_mem_snapshot(
    stage_name: str,
    gathered_items: Any,
    expected_world: int,
) -> tuple[bool, str, list[str], dict[str, Any]]:
    """Strict fail-closed validator for per-stage all-rank memory/allocator telemetry.

    Requires:
      - list of length == expected_world
      - every element is a dict with unique rank in 0..expected_world-1
      - alloc_retries_delta and ooms_delta present and strict non-negative ints
      - peak_alloc_gib, peak_reserved_gib, driver_free_gib, driver_used_gib >= 0 finite floats
      - driver_total_gib > 0 finite float
    Returns (ok, status_code, reasons, summary_dict).
    """
    errs: list[str] = []
    if not isinstance(gathered_items, list) or len(gathered_items) != expected_world:
        return (
            False,
            "HARD_FAIL_TELEMETRY_INVALID",
            [f"{stage_name}: expected list of {expected_world} rank telemetry dicts, got {type(gathered_items).__name__} len={len(gathered_items) if isinstance(gathered_items, list) else 'N/A'}"],
            {},
        )

    seen_ranks: set[int] = set()
    max_retries = 0
    max_ooms = 0
    min_driver_free: float | None = None
    max_reserved: float | None = None

    for idx, item in enumerate(gathered_items):
        if not isinstance(item, dict):
            errs.append(f"{stage_name}[{idx}]: telemetry entry is not a dict ({type(item).__name__})")
            continue
        if item.get("telemetry_valid") is False:
            errs.append(f"{stage_name}[{idx}]: producer telemetry invalid: {item.get('telemetry_errors')}")
            continue
        r_val, r_err = _parse_strict_nonneg_int(item.get("rank"), f"{stage_name}[{idx}].rank")
        if r_err or r_val is None or r_val >= expected_world:
            errs.append(r_err or f"{stage_name}[{idx}].rank={r_val} out of range 0..{expected_world - 1}")
        elif r_val in seen_ranks:
            errs.append(f"{stage_name}: duplicate rank={r_val}")
        else:
            seen_ranks.add(r_val)

        ar, ar_err = _parse_strict_nonneg_int(item.get("alloc_retries_delta"), f"{stage_name}[r={r_val}].alloc_retries_delta")
        if ar_err or ar is None:
            errs.append(ar_err or "missing alloc_retries_delta")
        else:
            max_retries = max(max_retries, ar)

        oo, oo_err = _parse_strict_nonneg_int(item.get("ooms_delta"), f"{stage_name}[r={r_val}].ooms_delta")
        if oo_err or oo is None:
            errs.append(oo_err or "missing ooms_delta")
        else:
            max_ooms = max(max_ooms, oo)

        for fname in ("peak_alloc_gib", "peak_reserved_gib", "driver_free_gib", "driver_used_gib", "driver_total_gib"):
            fv, f_err = _parse_finite_float(item.get(fname), f"{stage_name}[r={r_val}].{fname}")
            if f_err or fv is None or fv < 0.0 or (fname == "driver_total_gib" and fv <= 0.0):
                errs.append(f_err or f"{stage_name}[r={r_val}].{fname}={fv} out of valid range")
            else:
                if fname == "driver_free_gib":
                    min_driver_free = fv if min_driver_free is None else min(min_driver_free, fv)
                elif fname == "peak_reserved_gib":
                    max_reserved = fv if max_reserved is None else max(max_reserved, fv)

    if seen_ranks != set(range(expected_world)):
        missing = sorted(set(range(expected_world)) - seen_ranks)
        errs.append(f"{stage_name}: incomplete rank coverage; missing={missing}")

    if errs:
        return False, "HARD_FAIL_TELEMETRY_INVALID", errs, {}

    summary = {
        "max_alloc_retries_delta": max_retries,
        "max_ooms_delta": max_ooms,
        "min_driver_free_gib": round(min_driver_free, 3) if min_driver_free is not None else None,
        "max_peak_reserved_gib": round(max_reserved, 3) if max_reserved is not None else None,
    }
    if max_ooms > 0 or max_retries > 0:
        return (
            False,
            "HARD_FAIL_ALLOCATOR_OOM_OR_RETRY",
            [f"{stage_name}: allocator stability breach max_ooms_delta={max_ooms}, max_alloc_retries_delta={max_retries} (must be 0)"],
            summary,
        )
    return True, "OK", [], summary


def parse_post_text_enc_empty_cache_flag(raw: str | None) -> bool:
    """Strict parser for MAGI2_POST_TEXT_ENC_EMPTY_CACHE (None/'1' -> True legacy default; '0' -> False; else fail-closed)."""
    if raw is None:
        return True
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise ValueError(f"Invalid MAGI2_POST_TEXT_ENC_EMPTY_CACHE={raw!r}; must be '0' or '1'")


def run_post_text_enc_empty_cache_if_enabled(
    is_roundtrip: bool,
    enabled: bool,
    empty_cache_fn: Callable[[], None],
) -> int:
    """Invoke post-text_enc torch.cuda.empty_cache() ONLY in ROUNDTRIP mode when enabled; return 1 if called else 0."""
    if is_roundtrip and enabled:
        empty_cache_fn()
        return 1
    return 0


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sigmas_exact(sigmas: list[float] | tuple[float, ...]) -> None:
    if not isinstance(sigmas, (list, tuple)) or len(sigmas) != len(V2_8NFE_SIGMAS):
        raise ValueError(f"Expected {len(V2_8NFE_SIGMAS)} sigmas, got {type(sigmas).__name__}")
    for i, (got, exp) in enumerate(zip(sigmas, V2_8NFE_SIGMAS)):
        fval, err = _parse_finite_float(got, f"sigma[{i}]")
        if err is not None or fval is None:
            raise ValueError(f"Invalid sigma at index {i}: {err}")
        if abs(fval - exp) > 1e-12:
            raise ValueError(f"Sigma mismatch at index {i}: got {fval!r} != frozen {exp!r}")


def verify_preview_load_binding(cfg_load_value: str | None, ckpt_root: Path) -> str:
    if not cfg_load_value or not isinstance(cfg_load_value, str):
        raise RuntimeError(f"cfg.engine_config.load is missing or empty ({cfg_load_value!r})")
    expanded = os.path.expandvars(cfg_load_value)
    if "$" in expanded:
        raise RuntimeError(f"Unexpanded variable in cfg.engine_config.load: {cfg_load_value!r}")
    resolved_load = Path(expanded).resolve()
    expected_preview = (ckpt_root / "preview").resolve()
    if resolved_load != expected_preview:
        raise RuntimeError(
            f"Verify-A/Load-B violation: resolved cfg.engine_config.load={resolved_load} != verified {expected_preview}"
        )
    if not resolved_load.is_dir():
        raise FileNotFoundError(f"Resolved preview load directory does not exist: {resolved_load}")
    return str(resolved_load)


def verify_candidate_provenance(
    candidate_id: str,
    ckpt_root: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    if candidate_id not in M1_CANDIDATE_SPECS:
        raise ValueError(f"Unknown candidate_id: {candidate_id!r}")
    cspec = M1_CANDIDATE_SPECS[candidate_id]
    env_checks = {
        "MAGI2_QUANT_ENABLE": cspec["quant_enable"],
        "MAGI2_SM120_EP": cspec["ep_size"],
        "MAGI2_SM120_PREVIEW_ATTN": cspec["preview_attn"],
        "MAGI2_SM120_EXCHANGE": cspec["exchange"],
        "MAGI2_SM120_SHARED_OVERLAP": "0",
        "MAGI2_SM120_POINTWISE": "0",
    }
    for k, want in env_checks.items():
        got = env.get(k)
        if got != want:
            raise RuntimeError(f"Candidate {candidate_id} env mismatch: {k}={got!r} != {want!r}")

    preview_dir = (ckpt_root / "preview").resolve()
    if not preview_dir.is_dir():
        raise FileNotFoundError(f"Missing preview directory under {ckpt_root}: {preview_dir}")

    prov_path = ckpt_root / "q3_track_provenance.json"
    if not prov_path.exists():
        raise FileNotFoundError(f"Missing mandatory provenance manifest: {prov_path}")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("recipe") != cspec["expected_recipe"]:
        raise RuntimeError(f"Recipe mismatch in {prov_path}: {prov.get('recipe')!r} != {cspec['expected_recipe']!r}")
    if prov.get("preview_moe_format") != cspec["expected_moe_fmt"]:
        raise RuntimeError(f"MoE format mismatch: {prov.get('preview_moe_format')!r} != {cspec['expected_moe_fmt']!r}")
    if prov.get("preview_dense_format") != cspec["expected_dense_fmt"]:
        raise RuntimeError(f"Dense format mismatch: {prov.get('preview_dense_format')!r} != {cspec['expected_dense_fmt']!r}")
    if prov.get("source_merged_post_fp") != EXPECTED_MERGED_POST_FP:
        raise RuntimeError(
            f"v2 LoRA merge fingerprint mismatch: {prov.get('source_merged_post_fp')!r} != {EXPECTED_MERGED_POST_FP!r}"
        )

    out: dict[str, Any] = {
        "candidate_id": candidate_id,
        "ckpt_root": str(ckpt_root.resolve()),
        "expected_preview_dir": str(preview_dir),
        "provenance_path": str(prov_path),
        "provenance_sha256": sha256_file(prov_path),
        "recipe": prov["recipe"],
        "preview_moe_format": prov["preview_moe_format"],
        "preview_dense_format": prov["preview_dense_format"],
        "source_merged_post_fp": prov["source_merged_post_fp"],
    }
    if cspec["quant_enable"] == "1":
        qmeta_path = preview_dir / "quant_meta.json"
        if not qmeta_path.is_file():
            raise FileNotFoundError(
                f"Quantized candidate {candidate_id} missing mandatory loader metadata {qmeta_path} (root manifest fallback forbidden)"
            )
        qmeta = json.loads(qmeta_path.read_text(encoding="utf-8"))
        if qmeta.get("component") != "preview":
            raise RuntimeError(f"quant_meta.json component mismatch: {qmeta.get('component')!r} != 'preview'")
        if qmeta.get("recipe") != cspec["expected_recipe"]:
            raise RuntimeError(
                f"quant_meta.json recipe mismatch: {qmeta.get('recipe')!r} != {cspec['expected_recipe']!r}"
            )
        qt = qmeta.get("quantized_tensors")
        if not isinstance(qt, int) or isinstance(qt, bool) or qt <= 0:
            raise RuntimeError(f"quant_meta.json quantized_tensors invalid: {qt!r}")
        out["quant_meta_path"] = str(qmeta_path)
        out["quant_meta_sha256"] = sha256_file(qmeta_path)
        out["quant_meta_recipe"] = qmeta["recipe"]
        out["quant_meta_quantized_tensors"] = qt
    return out


def normalize_and_audit_audio_pcm(audio_arr: Any, sample_rate: int = FROZEN_AUDIO_SAMPLE_RATE) -> tuple[Any, dict[str, Any]]:
    if _np is not None:
        arr = _np.asarray(audio_arr, dtype=_np.float32)
        if arr.ndim == 1:
            norm = _np.stack([arr, arr], axis=1)
        elif arr.ndim == 2:
            if arr.shape[0] in (1, 2) and arr.shape[1] > 2:
                arr = arr.T
            if arr.shape[1] == 1:
                norm = _np.repeat(arr, 2, axis=1)
            elif arr.shape[1] == 2:
                norm = arr
            else:
                raise ValueError(f"Unsupported audio array shape {arr.shape!r}")
        else:
            raise ValueError(f"Unsupported audio ndim={arr.ndim}; shape={arr.shape!r}")
        norm = _np.ascontiguousarray(norm, dtype=_np.float32)
        n_samples = int(norm.shape[0])
        finite = bool(_np.isfinite(norm).all())
        if not finite:
            return norm, {
                "audio_finite": False, "audio_pcm_samples": n_samples, "audio_pcm_sr": sample_rate,
                "audio_rms": float("nan"), "audio_peak_abs": float("nan"),
                "audio_clip_count": -1, "audio_clip_ratio": float("nan"),
            }
        rms = float(_np.sqrt(_np.mean(_np.square(norm, dtype=_np.float64))))
        peak_abs = float(_np.max(_np.abs(norm))) if norm.size else 0.0
        clip_count = int(_np.sum(_np.abs(norm) >= FROZEN_MAX_AUDIO_CLIP_ABS))
        clip_ratio = float(clip_count / float(norm.size)) if norm.size else 0.0
        return norm, {
            "audio_finite": True, "audio_pcm_samples": n_samples, "audio_pcm_sr": sample_rate,
            "audio_rms": round(rms, 6), "audio_peak_abs": round(peak_abs, 6),
            "audio_clip_count": clip_count, "audio_clip_ratio": round(clip_ratio, 6),
        }

    if not isinstance(audio_arr, (list, tuple)) or not audio_arr:
        raise ValueError("Empty or invalid audio sequence")
    if isinstance(audio_arr[0], (int, float)):
        rows = [(float(x), float(x)) for x in audio_arr]
    else:
        r0, c0 = len(audio_arr), len(audio_arr[0])
        if r0 in (1, 2) and c0 > 2:
            rows = [(float(audio_arr[0][i]), float(audio_arr[0 if r0 == 1 else 1][i])) for i in range(c0)]
        elif c0 == 1:
            rows = [(float(r[0]), float(r[0])) for r in audio_arr]
        elif c0 == 2:
            rows = [(float(r[0]), float(r[1])) for r in audio_arr]
        else:
            raise ValueError(f"Unsupported audio shape ({r0}, {c0})")

    n_samples = len(rows)
    total_vals = n_samples * 2
    sq_sum = 0.0
    peak_abs = 0.0
    clip_count = 0
    for l, r in rows:
        for v in (l, r):
            if not math.isfinite(v):
                return rows, {
                    "audio_finite": False, "audio_pcm_samples": n_samples, "audio_pcm_sr": sample_rate,
                    "audio_rms": float("nan"), "audio_peak_abs": float("nan"),
                    "audio_clip_count": -1, "audio_clip_ratio": float("nan"),
                }
            av = abs(v)
            sq_sum += v * v
            if av > peak_abs:
                peak_abs = av
            if av >= FROZEN_MAX_AUDIO_CLIP_ABS:
                clip_count += 1
    rms = math.sqrt(sq_sum / total_vals) if total_vals else 0.0
    return rows, {
        "audio_finite": True, "audio_pcm_samples": n_samples, "audio_pcm_sr": sample_rate,
        "audio_rms": round(rms, 6), "audio_peak_abs": round(peak_abs, 6),
        "audio_clip_count": clip_count, "audio_clip_ratio": round(clip_count / float(total_vals), 6),
    }


def _flatten_nums(x: Any, out: list[float]) -> None:
    if isinstance(x, (int, float)):
        out.append(float(x))
    else:
        for item in x:
            _flatten_nums(item, out)


def audit_video_frames_u8(frames_u8: Any) -> dict[str, float]:
    if _np is not None:
        arr = _np.asarray(frames_u8, dtype=_np.float32)
        if arr.ndim != 4 or arr.shape[0] == 0:
            raise ValueError(f"Expected (T, H, W, C) video array, got {arr.shape!r}")
        flat = arr.reshape(arr.shape[0], -1)
        means = flat.mean(axis=1)
        p99s = _np.percentile(flat, 99.0, axis=1)
        black_ratio = float(((means < FROZEN_BLACK_FRAME_MEAN_THRESH) & (p99s < FROZEN_BLACK_FRAME_P99_THRESH)).mean())
        flash_ratio = float((_np.abs(_np.diff(means)) > FROZEN_FLASH_DELTA_THRESH).mean()) if arr.shape[0] > 1 else 0.0
        return {
            "black_frame_ratio": round(black_ratio, 6),
            "flash_spike_ratio": round(flash_ratio, 6),
            "min_frame_mean": round(float(means.min()), 4),
            "min_frame_p99": round(float(p99s.min()), 4),
        }

    if not frames_u8:
        raise ValueError("Empty video frames")
    means_l: list[float] = []
    p99s_l: list[float] = []
    for fr in frames_u8:
        vals: list[float] = []
        _flatten_nums(fr, vals)
        means_l.append(sum(vals) / len(vals))
        p99s_l.append(percentile_linear(vals, 99.0) or 0.0)
    blacks = sum(1 for m, p in zip(means_l, p99s_l) if m < FROZEN_BLACK_FRAME_MEAN_THRESH and p < FROZEN_BLACK_FRAME_P99_THRESH)
    flashes = sum(1 for i in range(1, len(means_l)) if abs(means_l[i] - means_l[i - 1]) > FROZEN_FLASH_DELTA_THRESH)
    return {
        "black_frame_ratio": round(blacks / len(means_l), 6),
        "flash_spike_ratio": round(flashes / max(1, len(means_l) - 1), 6) if len(means_l) > 1 else 0.0,
        "min_frame_mean": round(min(means_l), 4),
        "min_frame_p99": round(min(p99s_l), 4),
    }


def resolve_m1_grid(resolution: str) -> dict[str, Any]:
    if resolution not in M1_RESOLUTIONS:
        raise ValueError(f"Unsupported M1 resolution {resolution!r}; expected one of {sorted(M1_RESOLUTIONS)}")
    r = M1_RESOLUTIONS[resolution]
    return {
        "resolution": resolution,
        "width": r["width"],
        "height": r["height"],
        "latent_w": r["latent_w"],
        "latent_h": r["latent_h"],
        "t_prev_latent": FROZEN_T_PREV_LATENT,
        "vae_native_frames": FROZEN_VAE_NATIVE_FRAMES,
        "exported_video_frames": FROZEN_EXPORTED_VIDEO_FRAMES,
        "video_fps": FROZEN_VIDEO_FPS,
        "exported_video_duration_s": FROZEN_EXPORTED_VIDEO_DURATION_S,
        "audio_latent_length": FROZEN_AUDIO_LATENT_LENGTH,
        "audio_target_s": FROZEN_AUDIO_TARGET_S,
        "audio_sample_rate": FROZEN_AUDIO_SAMPLE_RATE,
        "audio_channels": FROZEN_AUDIO_CHANNELS,
        "use_refiner": False,
    }


def build_m1_schedule(
    prompts: list[dict[str, str]],
    base_seed: int = 1000,
    dev_smoke_2req: bool = False,
    dev_diag_540p_4req: bool = False,
    dev_profile_540p_4req: bool = False,
    m1_stab_540p_25req: bool = False,
) -> list[M1RequestSpec]:
    if sum(bool(x) for x in (dev_smoke_2req, dev_diag_540p_4req, dev_profile_540p_4req, m1_stab_540p_25req)) > 1:
        raise ValueError("At most one of dev_smoke_2req, dev_diag_540p_4req, dev_profile_540p_4req, m1_stab_540p_25req may be True")
    if m1_stab_540p_25req:
        if len(prompts) < 12:
            raise ValueError(f"m1_stab_540p_25req requires at least 12 prompts (6 buckets x 2), got {len(prompts)}")
        selected12 = prompts[:12]
        seen_ids: set[str] = set()
        shas12: list[str] = []
        bucket_counts: dict[str, int] = {}
        for i, p in enumerate(selected12):
            pid = p.get("id")
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f"Missing or non-string prompt id at index {i}: {pid!r}")
            pid_s = pid.strip()
            if pid_s in seen_ids:
                raise ValueError(f"Duplicate prompt id detected among 12 prompts in m1_stab_540p_25req: {pid_s!r}")
            seen_ids.add(pid_s)
            ptxt = p.get("prompt")
            if not isinstance(ptxt, str) or not ptxt.strip():
                raise ValueError(f"Empty or non-string prompt at index {i} ({pid_s})")
            shas12.append(sha256_text(ptxt))
            b = p.get("bucket")
            if not isinstance(b, str) or not b.strip():
                raise ValueError(f"Missing non-empty bucket for prompt index {i} ({pid_s})")
            b_s = b.strip()
            bucket_counts[b_s] = bucket_counts.get(b_s, 0) + 1
        if len(set(shas12)) != 12:
            raise ValueError("Anti-cache guard violated: duplicate prompt detected among 12 prompts in m1_stab_540p_25req")
        if len(bucket_counts) != 6 or any(c != 2 for c in bucket_counts.values()):
            raise ValueError(f"m1_stab_540p_25req requires exactly 6 buckets x 2 prompts each, got {bucket_counts}")
        grid = resolve_m1_grid("540p")
        out25: list[M1RequestSpec] = []
        # Req 0: dedicated cold / first-shape compile request (excluded from 24 warm P50/P95)
        p0 = selected12[0]
        out25.append(
            M1RequestSpec(
                req_idx=0,
                req_id="540p_cold_0",
                resolution="540p",
                phase="cold",
                phase_iter=0,
                width=grid["width"],
                height=grid["height"],
                latent_w=grid["latent_w"],
                latent_h=grid["latent_h"],
                t_prev_latent=grid["t_prev_latent"],
                audio_latent_length=grid["audio_latent_length"],
                prompt_id=p0["id"],
                prompt_text=p0["prompt"],
                prompt_sha256=shas12[0],
                seed=base_seed,
                bucket=str(p0["bucket"]).strip(),
                scheduled_cold_post_init=True,
            )
        )
        # Req 1..24: 2 frozen seeds x 12 prompts (6 buckets x 2) consecutive warm requests
        req_idx = 1
        for seed_offset in (1, 2):
            seed_val = base_seed + seed_offset
            for i, p in enumerate(selected12):
                out25.append(
                    M1RequestSpec(
                        req_idx=req_idx,
                        req_id=f"540p_warm_s{seed_val}_{p['id']}",
                        resolution="540p",
                        phase="warm",
                        phase_iter=req_idx,
                        width=grid["width"],
                        height=grid["height"],
                        latent_w=grid["latent_w"],
                        latent_h=grid["latent_h"],
                        t_prev_latent=grid["t_prev_latent"],
                        audio_latent_length=grid["audio_latent_length"],
                        prompt_id=p["id"],
                        prompt_text=p["prompt"],
                        prompt_sha256=shas12[i],
                        seed=seed_val,
                        bucket=str(p["bucket"]).strip(),
                        scheduled_cold_post_init=False,
                    )
                )
                req_idx += 1
        return out25
    if dev_diag_540p_4req or dev_profile_540p_4req:
        if len(prompts) < 2:
            raise ValueError("540p 4-req mode requires at least 2 prompts (uses index 1 = v2_test_01 for 540p)")
        p = prompts[1]
        if not p["prompt"].strip():
            raise ValueError("Empty prompt for 540p 4-req mode")
        psha = sha256_text(p["prompt"])
        grid = resolve_m1_grid("540p")
        out: list[M1RequestSpec] = []
        phase_seq = (
            (("cold", 0), ("warm", 1), ("warm", 2), ("warm_profiled", 3))
            if dev_profile_540p_4req
            else (("cold", 0), ("warm", 1), ("warm", 2), ("warm", 3))
        )
        for idx, (phase, phase_iter) in enumerate(phase_seq):
            out.append(
                M1RequestSpec(
                    req_idx=idx,
                    req_id=("540p_profile_3" if phase == "warm_profiled" else f"540p_{phase}_{phase_iter}"),
                    resolution="540p",
                    phase=phase,
                    phase_iter=phase_iter,
                    width=grid["width"],
                    height=grid["height"],
                    latent_w=grid["latent_w"],
                    latent_h=grid["latent_h"],
                    t_prev_latent=grid["t_prev_latent"],
                    audio_latent_length=grid["audio_latent_length"],
                    prompt_id=p["id"],
                    prompt_text=p["prompt"],
                    prompt_sha256=psha,
                    seed=base_seed + 1,
                )
            )
        return out

    phases = (("dev_smoke", 0),) if dev_smoke_2req else (("cold", 0), ("warm", 1), ("warm", 2), ("warm", 3))
    need = 2 * len(phases)
    if len(prompts) < need:
        raise ValueError(f"M1 schedule requires at least {need} distinct prompts, got {len(prompts)}")
    selected = prompts[:need]
    shas = [sha256_text(p["prompt"]) for p in selected]
    if len(set(shas)) != need:
        raise ValueError(f"Anti-cache guard violated: duplicate prompt detected in M1 {need}-request schedule")
    for i, p in enumerate(selected):
        if not p["prompt"].strip():
            raise ValueError(f"Empty prompt at index {i}")

    schedule: list[M1RequestSpec] = []
    idx = 0
    for res in ("272p", "540p"):
        grid = resolve_m1_grid(res)
        for phase, phase_iter in phases:
            p = selected[idx]
            schedule.append(
                M1RequestSpec(
                    req_idx=idx,
                    req_id=f"{res}_{phase}_{phase_iter}",
                    resolution=res,
                    phase=phase,
                    phase_iter=phase_iter,
                    width=grid["width"],
                    height=grid["height"],
                    latent_w=grid["latent_w"],
                    latent_h=grid["latent_h"],
                    t_prev_latent=grid["t_prev_latent"],
                    audio_latent_length=grid["audio_latent_length"],
                    prompt_id=p["id"],
                    prompt_text=p["prompt"],
                    prompt_sha256=shas[idx],
                    seed=base_seed + idx,
                )
            )
            idx += 1
    return schedule


def validate_grid_and_streams(
    *,
    expected_width: int,
    expected_height: int,
    t_prev_latent: int,
    audio_latent_length: int,
    vae_native_frames: int,
    exported_video_frames: int,
    audio_pcm_samples: int,
    audio_pcm_sr: int,
    stream_probe: dict[str, Any],
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if t_prev_latent != FROZEN_T_PREV_LATENT:
        errs.append(f"t_prev_latent={t_prev_latent} != frozen {FROZEN_T_PREV_LATENT}")
    if audio_latent_length != FROZEN_AUDIO_LATENT_LENGTH:
        errs.append(f"audio_latent_length={audio_latent_length} != frozen {FROZEN_AUDIO_LATENT_LENGTH}")
    if vae_native_frames != FROZEN_VAE_NATIVE_FRAMES:
        errs.append(f"vae_native_frames={vae_native_frames} != frozen {FROZEN_VAE_NATIVE_FRAMES}")
    if exported_video_frames != FROZEN_EXPORTED_VIDEO_FRAMES:
        errs.append(f"exported_video_frames={exported_video_frames} != frozen {FROZEN_EXPORTED_VIDEO_FRAMES}")
    if audio_pcm_sr != FROZEN_AUDIO_SAMPLE_RATE:
        errs.append(f"audio_pcm_sr={audio_pcm_sr} != {FROZEN_AUDIO_SAMPLE_RATE}")
    else:
        pcm_n, err_n = _parse_exact_int(audio_pcm_samples, "audio_pcm_samples")
        if err_n or pcm_n is None or pcm_n <= 0:
            errs.append(f"invalid audio_pcm_samples: {err_n or pcm_n}")
        else:
            pcm_dur = pcm_n / float(audio_pcm_sr)
            if not math.isfinite(pcm_dur) or abs(pcm_dur - FROZEN_AUDIO_TARGET_S) > FROZEN_AUDIO_PCM_TOL_S:
                errs.append(f"raw_audio_pcm_dur={pcm_dur:.4f}s outside independent 15.00s +/- {FROZEN_AUDIO_PCM_TOL_S}s")

    if not isinstance(stream_probe, dict):
        return False, errs + ["stream_probe is not a dict"]
    if not stream_probe.get("video_stream_ok", False):
        errs.append("missing or unreadable video stream")
    if not stream_probe.get("audio_stream_ok", False):
        errs.append("missing or unreadable audio stream")
    if errs:
        return False, errs

    vw, e = _parse_exact_int(stream_probe.get("width"), "width")
    if e: errs.append(e)
    vh, e = _parse_exact_int(stream_probe.get("height"), "height")
    if e: errs.append(e)
    vframes, e = _parse_exact_int(stream_probe.get("video_frames"), "video_frames")
    if e: errs.append(e)
    vfps, e = _parse_finite_float(stream_probe.get("video_fps"), "video_fps")
    if e: errs.append(e)
    vdur, e = _parse_finite_float(stream_probe.get("video_duration_s"), "video_duration_s")
    if e: errs.append(e)
    asr, e = _parse_exact_int(stream_probe.get("audio_sample_rate"), "audio_sample_rate")
    if e: errs.append(e)
    ach, e = _parse_exact_int(stream_probe.get("audio_channels"), "audio_channels")
    if e: errs.append(e)
    adur, e = _parse_finite_float(stream_probe.get("audio_duration_s"), "audio_duration_s")
    if e: errs.append(e)
    if errs:
        return False, errs

    assert vw is not None and vh is not None and vframes is not None and vfps is not None
    assert vdur is not None and asr is not None and ach is not None and adur is not None

    if vw != expected_width or vh != expected_height:
        errs.append(f"resolution {vw}x{vh} != expected {expected_width}x{expected_height}")
    if vframes != FROZEN_EXPORTED_VIDEO_FRAMES:
        errs.append(f"mp4 video_frames={vframes} != {FROZEN_EXPORTED_VIDEO_FRAMES}")
    if vfps <= 0.0 or abs(vfps - FROZEN_VIDEO_FPS) > 1e-3:
        errs.append(f"mp4 video_fps={vfps:.6f} != frozen {FROZEN_VIDEO_FPS} (fps tampering forbidden)")
    if vdur <= 0.0 or abs(vdur - FROZEN_EXPORTED_VIDEO_DURATION_S) > 0.02:
        errs.append(f"mp4 video_duration_s={vdur:.4f} != expected {FROZEN_EXPORTED_VIDEO_DURATION_S:.2f}s")
    if abs(vdur - FROZEN_VIDEO_TARGET_S) > FROZEN_VIDEO_QUANT_TOL_S + 1e-6:
        errs.append(f"mp4 video_duration_s={vdur:.4f} exceeds 1-frame quantization tol around 15.00s")
    if asr != FROZEN_AUDIO_SAMPLE_RATE:
        errs.append(f"mp4 audio_sample_rate={asr} != {FROZEN_AUDIO_SAMPLE_RATE}")
    if ach != FROZEN_AUDIO_CHANNELS:
        errs.append(f"mp4 audio_channels={ach} != {FROZEN_AUDIO_CHANNELS}")
    if adur <= 0.0 or abs(adur - FROZEN_AUDIO_TARGET_S) > FROZEN_AUDIO_AAC_TOL_S:
        errs.append(f"mp4 audio_duration_s={adur:.4f}s outside independent 15.00s +/- {FROZEN_AUDIO_AAC_TOL_S}s")
    return len(errs) == 0, errs


def evaluate_m1_redlines(
    *,
    req: M1RequestSpec,
    text_enc_s: float,
    text_enc_invocations: int,
    text_emb_sha256: str,
    seen_text_emb_shas: set[str],
    forward_count: int,
    latent_video_finite: bool,
    latent_audio_finite: bool,
    decoded_video_finite: bool | None,
    decoded_audio_finite: bool | None,
    black_frame_ratio: float | None,
    flash_spike_ratio: float | None,
    audio_rms: float | None,
    audio_clip_count: int | None,
    vae_native_frames: int | None,
    exported_video_frames: int | None,
    audio_pcm_samples: int | None,
    audio_pcm_sr: int | None,
    mp4_exists: bool,
    stream_probe: dict[str, Any] | None,
    allow_fixed_prompt: bool = False,
    max_alloc_retries_delta: int = 0,
    max_ooms_delta: int = 0,
) -> tuple[bool, str, list[str]]:
    reasons: list[str] = []
    if max_ooms_delta > 0 or max_alloc_retries_delta > 0:
        reasons.append(
            f"allocator stability breach: max_ooms_delta={max_ooms_delta}, max_alloc_retries_delta={max_alloc_retries_delta} (must be 0)"
        )
        return False, "HARD_FAIL_ALLOCATOR_OOM_OR_RETRY", reasons

    # Strict raw non-bool int check (NO prior int() coercion: rejects True, 1.9, "1", None, etc.)!
    if allow_fixed_prompt:
        if type(text_enc_invocations) is not int or text_enc_invocations != 1:
            reasons.append(
                f"text_enc_invocations={text_enc_invocations!r} != 1 (strict int required, type={type(text_enc_invocations).__name__})"
            )
    else:
        if type(text_enc_invocations) is not int or text_enc_invocations < 1:
            reasons.append(
                f"text_enc_invocations={text_enc_invocations!r} (type={type(text_enc_invocations).__name__}) < 1 or non-int (live text encoder call required)"
            )

    t_enc, err_t = _parse_finite_float(text_enc_s, "text_enc_s")
    if err_t or t_enc is None or t_enc <= 0.0:
        reasons.append(f"invalid text_enc_s={text_enc_s}")
    if not text_emb_sha256:
        reasons.append("empty text_emb_sha256")
    elif (not allow_fixed_prompt) and (text_emb_sha256 in seen_text_emb_shas):
        reasons.append("duplicate text_emb_sha256 (prompt-cache reuse forbidden)")

    if type(forward_count) is not int or forward_count != FROZEN_EXPECTED_FORWARD_COUNT:
        reasons.append(
            f"forward_count={forward_count!r} (type={type(forward_count).__name__}) != frozen strict int {FROZEN_EXPECTED_FORWARD_COUNT}"
        )
    if not latent_video_finite or not latent_audio_finite:
        reasons.append("non-finite denoised latent (fail-closed before decode)")
        return False, "HARD_FAIL_NONFINITE_LATENT", reasons
    if not decoded_video_finite or not decoded_audio_finite:
        reasons.append("non-finite decoded video or audio")
        return False, "HARD_FAIL_NONFINITE_DECODED", reasons
    bfr, err_b = _parse_finite_float(black_frame_ratio, "black_frame_ratio")
    if err_b or bfr is None or bfr < 0.0 or bfr > FROZEN_MAX_BLACK_FRAME_RATIO:
        reasons.append(f"black_frame_ratio={black_frame_ratio} invalid or > {FROZEN_MAX_BLACK_FRAME_RATIO}")
    fsr, err_f = _parse_finite_float(flash_spike_ratio, "flash_spike_ratio")
    if err_f or fsr is None or fsr < 0.0 or fsr > FROZEN_MAX_FLASH_SPIKE_RATIO:
        reasons.append(f"flash_spike_ratio={flash_spike_ratio} invalid or > {FROZEN_MAX_FLASH_SPIKE_RATIO}")
    rms, err_r = _parse_finite_float(audio_rms, "audio_rms")
    if err_r or rms is None or rms < FROZEN_MIN_AUDIO_RMS:
        reasons.append(f"audio_rms={audio_rms} invalid or < {FROZEN_MIN_AUDIO_RMS}")
    if audio_clip_count is None or isinstance(audio_clip_count, bool) or audio_clip_count != 0:
        reasons.append(f"pre-encode audio clipping detected: audio_clip_count={audio_clip_count} (|x| >= 1.0)")
    if not mp4_exists or stream_probe is None:
        reasons.append("missing mp4 or post-verify stream_probe")
        return False, "HARD_FAIL_MP4_MISSING", reasons

    grid_ok, grid_errs = validate_grid_and_streams(
        expected_width=req.width,
        expected_height=req.height,
        t_prev_latent=req.t_prev_latent,
        audio_latent_length=req.audio_latent_length,
        vae_native_frames=int(vae_native_frames or 0),
        exported_video_frames=int(exported_video_frames or 0),
        audio_pcm_samples=int(audio_pcm_samples or 0),
        audio_pcm_sr=int(audio_pcm_sr or 0),
        stream_probe=stream_probe,
    )
    if not grid_ok:
        reasons.extend(grid_errs)

    if reasons:
        return False, "FAIL_REDLINE_OR_SPEC", reasons
    return True, "QUALIFIED", []


def percentile_linear(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    if any(not math.isfinite(v) for v in vals):
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (k - lo) * (s[hi] - s[lo])


def write_preloop_plan(
    plan_path: Path,
    *,
    run_id: str,
    candidate_id: str,
    schedule: list[M1RequestSpec],
    extra: dict[str, Any],
) -> None:
    payload = {
        "schema": "m1_run_plan_v2_3_1",
        "run_id": run_id,
        "candidate_id": candidate_id,
        "planned_count": len(schedule),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schedule": [asdict(r) for r in schedule],
        **extra,
    }
    atomic_write_json(plan_path, payload)



SUBTIMER_PARENT_CHILD_TOL_S = 1e-3  # 1 ms clock/rounding tolerance for child <= parent & residual >= -tol


def validate_video_audit_meta_strict(
    vam: Any,
    *,
    expected_impl: str | None = None,
    expected_frames: int = FROZEN_EXPORTED_VIDEO_FRAMES,
) -> list[str]:
    """Strict schema & domain validator for video_audit_meta (rejects bool-as-int, wrong frame count,
    out-of-range fallbacks, contradictory used_histogram/fallback_reason, or impl mismatch)."""
    errs: list[str] = []
    if not isinstance(vam, dict):
        return [f"video_audit_meta must be dict, got {type(vam).__name__}"]
    impl = vam.get("impl")
    if impl not in ("legacy_float32", "uint8_hist_exact"):
        errs.append(f"video_audit_meta.impl invalid: {impl!r}")
    elif expected_impl is not None and impl != expected_impl:
        errs.append(f"video_audit_meta.impl={impl!r} != expected {expected_impl!r}")
    uh = vam.get("used_histogram")
    if type(uh) is not bool:
        errs.append(f"video_audit_meta.used_histogram must be strict bool, got {uh!r}")
    elif impl == "legacy_float32" and uh is not False:
        errs.append("video_audit_meta.used_histogram must be False for legacy_float32")

    nf = vam.get("n_frames")
    if type(nf) is not int or nf != expected_frames:
        errs.append(f"video_audit_meta.n_frames={nf!r} (type={type(nf).__name__}) != strict int {expected_frames}")

    fbm = vam.get("fallback_mean_frames")
    fbp = vam.get("fallback_p99_frames")
    for fk, fv in (("fallback_mean_frames", fbm), ("fallback_p99_frames", fbp)):
        if type(fv) is not int or fv < 0 or (type(nf) is int and fv > nf):
            errs.append(f"video_audit_meta.{fk}={fv!r} (type={type(fv).__name__}) out of [0, {nf!r}]")

    fbr = vam.get("fallback_reason")
    if type(uh) is bool:
        if uh is True:
            if fbr is not None:
                errs.append(f"video_audit_meta.fallback_reason must be None when used_histogram=True, got {fbr!r}")
        else:
            if not isinstance(fbr, str) or not fbr:
                errs.append(f"video_audit_meta.fallback_reason must be non-empty str when used_histogram=False, got {fbr!r}")
            elif impl == "legacy_float32" and fbr != "legacy_mode":
                errs.append(f"video_audit_meta.fallback_reason={fbr!r} != 'legacy_mode' for legacy_float32")
            elif impl == "uint8_hist_exact" and fbr == "legacy_mode":
                errs.append("video_audit_meta.fallback_reason cannot be 'legacy_mode' for uint8_hist_exact")
            if type(nf) is int and type(fbm) is int and fbm != nf:
                errs.append(f"video_audit_meta.fallback_mean_frames={fbm} != n_frames={nf} on full legacy fallback")
            if type(nf) is int and type(fbp) is int and fbp != nf:
                errs.append(f"video_audit_meta.fallback_p99_frames={fbp} != n_frames={nf} on full legacy fallback")
    return errs


def validate_and_build_sub_timers(
    *,
    raw_overhead_s: float,
    mux_write_fsync_s: float,
    stage_mem_sync_s: float,
    r0_payload: dict[str, Any],
    require_active: bool = False,
    expected_video_audit_impl: str | None = None,
) -> tuple[bool, list[str], dict[str, Any] | None]:
    """Strict validator for non-overlapping sub-timers and video_audit_meta.

    When require_active=False and expected_video_audit_impl is None and NO v2.9.6/v2.9.7 keys
    appear in r0_payload (historical callers/fixtures), preserves legacy compatibility and returns
    (True, [], None).
    When require_active=True OR expected_video_audit_impl is provided OR ANY new key appears,
    enforces full strict leaf validation, parent-child bounds, and video_audit_meta binding!
    """
    errs: list[str] = []
    has_any = any(
        k in r0_payload for k in ("audio_audit_s", "video_audit_s", "mux_breakdown_s", "video_audit_meta")
    )
    active_contract = bool(require_active or (expected_video_audit_impl is not None))
    strict_mode = bool(active_contract or has_any)
    if not strict_mode:
        return True, [], None

    def _check_nonneg_leaf(val: Any, name: str) -> float | None:
        fv, err = _parse_finite_float(val, name)
        if err is not None or fv is None:
            errs.append(err or f"{name} missing/invalid")
            return None
        if fv < 0.0:
            errs.append(f"{name}={fv} < 0")
            return None
        return fv

    ro_v, ro_err = _parse_finite_float(raw_overhead_s, "raw_overhead_s")
    if ro_err or ro_v is None:
        errs.append(ro_err or "raw_overhead_s invalid")
    mx_v = _check_nonneg_leaf(mux_write_fsync_s, "mux_write_fsync_s")
    sm_v = _check_nonneg_leaf(stage_mem_sync_s, "stage_mem_sync_s")

    aa_v = _check_nonneg_leaf(r0_payload.get("audio_audit_s"), "audio_audit_s") if "audio_audit_s" in r0_payload else (
        errs.append("missing audio_audit_s") or None
    )
    va_v = _check_nonneg_leaf(r0_payload.get("video_audit_s"), "video_audit_s") if "video_audit_s" in r0_payload else (
        errs.append("missing video_audit_s") or None
    )

    unattr_v: float | None = None
    if ro_v is not None and sm_v is not None and aa_v is not None and va_v is not None:
        child_ovh_sum = aa_v + va_v + sm_v
        unattr_v = ro_v - child_ovh_sum
        if child_ovh_sum > ro_v + SUBTIMER_PARENT_CHILD_TOL_S:
            errs.append(
                f"overhead children sum ({child_ovh_sum:.6f}s) exceeds raw_overhead_s ({ro_v:.6f}s) by > {SUBTIMER_PARENT_CHILD_TOL_S}s"
            )
        if not math.isfinite(unattr_v) or unattr_v < -SUBTIMER_PARENT_CHILD_TOL_S:
            errs.append(f"unattributed_residual_s={unattr_v!r} below -{SUBTIMER_PARENT_CHILD_TOL_S}s tolerance")

    mux_bd_out: dict[str, Any] | None = None
    if "mux_breakdown_s" in r0_payload:
        mb = r0_payload["mux_breakdown_s"]
        if mb is None:
            if active_contract or (mx_v is not None and mx_v > 0.0):
                errs.append("mux_breakdown_s is None under active sub-timer contract")
        elif not isinstance(mb, dict):
            errs.append(f"mux_breakdown_s must be dict, got {type(mb).__name__}")
        else:
            ve = _check_nonneg_leaf(mb.get("video_enc_s"), "mux_breakdown_s.video_enc_s")
            ae = _check_nonneg_leaf(mb.get("audio_enc_s"), "mux_breakdown_s.audio_enc_s")
            fs = _check_nonneg_leaf(mb.get("fsync_replace_s"), "mux_breakdown_s.fsync_replace_s")
            if ve is not None and ae is not None and fs is not None and mx_v is not None:
                mux_child_sum = ve + ae + fs
                other_m = mx_v - mux_child_sum
                if mux_child_sum > mx_v + SUBTIMER_PARENT_CHILD_TOL_S:
                    errs.append(
                        f"mux children sum ({mux_child_sum:.6f}s) exceeds mux_write_fsync_s ({mx_v:.6f}s) by > {SUBTIMER_PARENT_CHILD_TOL_S}s"
                    )
                mux_bd_out = {
                    "video_enc_s": round(ve, 4),
                    "audio_enc_s": round(ae, 4),
                    "fsync_replace_s": round(fs, 4),
                    "mux_container_other_s": round(other_m, 4),
                }
    elif active_contract or (mx_v is not None and mx_v > 0.0):
        errs.append("missing mux_breakdown_s under active sub-timer contract")

    vam_out: dict[str, Any] | None = None
    if "video_audit_meta" in r0_payload and r0_payload["video_audit_meta"] is not None:
        vam = r0_payload["video_audit_meta"]
        vam_errs = validate_video_audit_meta_strict(
            vam, expected_impl=expected_video_audit_impl, expected_frames=FROZEN_EXPORTED_VIDEO_FRAMES
        )
        errs.extend(vam_errs)
        if not vam_errs:
            vam_out = vam
    elif active_contract:
        errs.append("missing video_audit_meta under active sub-timer contract")

    if errs:
        return False, errs, None

    return True, [], {
        "tolerance_s": SUBTIMER_PARENT_CHILD_TOL_S,
        "overhead_breakdown_s": {
            "audio_audit_s": round(aa_v, 4),
            "video_audit_s": round(va_v, 4),
            "stage_mem_sync_s": round(sm_v, 4),
            "unattributed_residual_s": round(unattr_v, 4),
        },
        "mux_breakdown_s": mux_bd_out,
        "video_audit_meta": vam_out,
    }




def validate_r0_authoritative_timing(r0_auth: Any, *, require_sub_timers_if_reached: bool = False) -> tuple[bool, list[str]]:
    """Strictly validate rank-0's authoritative full-precision timing & sub-timer payload."""
    errs: list[str] = []
    if not isinstance(r0_auth, dict):
        return False, [f"r0_authoritative_timing must be dict, got {type(r0_auth).__name__}"]
    ar = r0_auth.get("authoritative_rank")
    if type(ar) is not int or ar != 0:
        errs.append(f"r0_authoritative_timing.authoritative_rank={ar!r} (type={type(ar).__name__}) != strict int 0")
    sub_ok = r0_auth.get("sub_ok")
    if type(sub_ok) is not bool:
        errs.append(f"r0_authoritative_timing.sub_ok must be strict bool, got {sub_ok!r}")
    sub_errs = r0_auth.get("sub_errs")
    if not isinstance(sub_errs, list) or not all(isinstance(x, str) and x for x in sub_errs):
        errs.append("r0_authoritative_timing.sub_errs must be list of non-empty str")
    elif type(sub_ok) is bool:
        if sub_ok and len(sub_errs) > 0:
            errs.append("r0_authoritative_timing.sub_ok=True contradictory with non-empty sub_errs")
        if (not sub_ok) and len(sub_errs) == 0:
            errs.append("r0_authoritative_timing.sub_ok=False contradictory with empty sub_errs")
        if sub_ok and r0_auth.get("sub_timers_obj") is not None and not isinstance(r0_auth.get("sub_timers_obj"), dict):
            errs.append("r0_authoritative_timing.sub_timers_obj must be dict or None when sub_ok=True")
        if (not sub_ok) and r0_auth.get("sub_timers_obj") is not None:
            errs.append("r0_authoritative_timing.sub_timers_obj must be None when sub_ok=False")
        if require_sub_timers_if_reached and sub_ok and r0_auth.get("reached_va") is True and not isinstance(r0_auth.get("sub_timers_obj"), dict):
            errs.append("r0_authoritative_timing.sub_timers_obj must be dict when active contract reached_va=True and sub_ok=True")
    reached_va = r0_auth.get("reached_va")
    if type(reached_va) is not bool:
        errs.append(f"r0_authoritative_timing.reached_va must be strict bool, got {reached_va!r}")

    req_floats = (
        "total_wall_s_raw",
        "text_enc_s",
        "preview_denoise_s",
        "vae_decode_s",
        "audio_decode_s",
        "mux_write_fsync_s",
        "stage_sum_s",
        "raw_overhead_s",
        "stage_mem_sync_s",
    )
    for fk in req_floats:
        if fk not in r0_auth:
            errs.append(f"r0_authoritative_timing missing {fk}")
            continue
        fv, ferr = _parse_finite_float(r0_auth.get(fk), f"r0_authoritative_timing.{fk}")
        if ferr is not None or fv is None:
            errs.append(ferr or f"r0_authoritative_timing.{fk} invalid")
        elif fk != "raw_overhead_s" and fv < 0.0:
            errs.append(f"r0_authoritative_timing.{fk}={fv} < 0")
    return (len(errs) == 0), errs


def validate_and_resolve_rank_consensus(
    gathered_votes: Any,
    *,
    expected_world: int | None,
    req_idx: int,
    req_id: str,
    expected_stage: str = "post_eval_consensus",
    r0_auth: Any = None,
    require_sub_timers_if_reached: bool = False,
) -> dict[str, Any]:
    """Deterministic all-rank consensus validator & resolver executed identically on every rank.

    Strict invariants:
    - Rejects empty list (NEVER all([]) == True), non-list, wrong count vs expected_world,
      missing/duplicate/out-of-range/non-int/bool ranks, mismatched req_idx/req_id/stage,
      non-bool local_qualified, contradictory local_qualified vs local_status, invalid
      local_reasons, invalid local_stage_mem_sync_s, or invalid/missing r0_authoritative_timing.
    - Preserves per-rank local_stage_mem_sync_s strictly as diagnostic (NEVER mixed into rank-0's
      parent/child sub-timer check).
    - Guarantees every rank resolves the identical (qualified, status, reasons) decision.
    """
    schema_errs: list[str] = []
    if expected_world is not None and (type(expected_world) is not int or expected_world < 1):
        schema_errs.append(f"expected_world invalid: {expected_world!r}")
    if type(req_idx) is not int or req_idx < 0:
        schema_errs.append(f"req_idx invalid: {req_idx!r}")
    if not isinstance(gathered_votes, list) or len(gathered_votes) == 0:
        schema_errs.append(f"consensus votes must be non-empty list, got {type(gathered_votes).__name__} len={len(gathered_votes) if isinstance(gathered_votes, list) else 'N/A'}")
        return {
            "consensus_valid": False,
            "qualified": False,
            "status": "HARD_FAIL_CONSENSUS_INVALID",
            "reasons": schema_errs,
            "peer_stage_mem_sync_s_by_rank": [],
        }

    w_target = expected_world if (type(expected_world) is int and expected_world >= 1) else len(gathered_votes)
    if len(gathered_votes) != w_target:
        schema_errs.append(f"consensus vote count={len(gathered_votes)} != expected_world={w_target}")

    r0_ok, r0_errs = validate_r0_authoritative_timing(r0_auth, require_sub_timers_if_reached=require_sub_timers_if_reached)
    if not r0_ok:
        schema_errs.extend(r0_errs)

    by_rank: dict[int, dict[str, Any]] = {}
    for idx, v in enumerate(gathered_votes):
        if not isinstance(v, dict):
            schema_errs.append(f"vote[{idx}] must be dict, got {type(v).__name__}")
            continue
        rk = v.get("rank")
        if type(rk) is not int or rk < 0 or rk >= w_target:
            schema_errs.append(f"vote[{idx}].rank={rk!r} (type={type(rk).__name__}) invalid for world={w_target}")
            continue
        if rk in by_rank:
            schema_errs.append(f"duplicate consensus vote for rank={rk}")
            continue
        if type(v.get("req_idx")) is not int or v.get("req_idx") != req_idx:
            schema_errs.append(f"rank={rk} req_idx={v.get('req_idx')!r} != {req_idx}")
        if not isinstance(v.get("req_id"), str) or v.get("req_id") != req_id:
            schema_errs.append(f"rank={rk} req_id={v.get('req_id')!r} != {req_id!r}")
        if not isinstance(v.get("stage"), str) or v.get("stage") != expected_stage:
            schema_errs.append(f"rank={rk} stage={v.get('stage')!r} != {expected_stage!r}")
        lq = v.get("local_qualified")
        ls = v.get("local_status")
        lr = v.get("local_reasons")
        if type(lq) is not bool:
            schema_errs.append(f"rank={rk} local_qualified must be strict bool, got {lq!r}")
        if not isinstance(ls, str) or not ls.strip():
            schema_errs.append(f"rank={rk} local_status must be non-empty str, got {ls!r}")
        if not isinstance(lr, list) or not all(isinstance(x, str) for x in lr):
            schema_errs.append(f"rank={rk} local_reasons must be list[str]")
        if type(lq) is bool and isinstance(ls, str) and ls.strip():
            if lq is True and ls != "QUALIFIED":
                schema_errs.append(f"rank={rk} local_qualified=True contradictory with local_status={ls!r}")
            if lq is False and ls == "QUALIFIED":
                schema_errs.append(f"rank={rk} local_qualified=False contradictory with local_status='QUALIFIED'")
        sm, sm_err = _parse_finite_float(v.get("local_stage_mem_sync_s"), f"rank={rk}.local_stage_mem_sync_s")
        if sm_err is not None or sm is None or sm < 0.0:
            schema_errs.append(sm_err or f"rank={rk}.local_stage_mem_sync_s={sm!r} < 0")
        by_rank[rk] = v

    missing_ranks = [r for r in range(w_target) if r not in by_rank]
    if missing_ranks:
        schema_errs.append(f"missing consensus votes for ranks={missing_ranks}")

    peer_diag = [
        {
            "rank": r,
            "stage_mem_sync_s": round(float(by_rank[r]["local_stage_mem_sync_s"]), 4),
        }
        for r in sorted(by_rank.keys())
        if _parse_finite_float(by_rank[r].get("local_stage_mem_sync_s"), "d")[0] is not None
    ]

    if schema_errs:
        return {
            "consensus_valid": False,
            "qualified": False,
            "status": "HARD_FAIL_CONSENSUS_INVALID",
            "reasons": schema_errs,
            "peer_stage_mem_sync_s_by_rank": peer_diag,
        }

    # All schema checks passed across exact unique ranks 0..w_target-1 and r0_auth is valid.
    failing_ranks = [r for r in range(w_target) if by_rank[r]["local_qualified"] is False]
    r0_sub_ok = bool(r0_auth["sub_ok"])
    r0_sub_errs = list(r0_auth["sub_errs"])
    r0_reached_va = bool(r0_auth["reached_va"])

    if not failing_ranks and r0_sub_ok:
        return {
            "consensus_valid": True,
            "qualified": True,
            "status": "QUALIFIED",
            "reasons": [],
            "peer_stage_mem_sync_s_by_rank": peer_diag,
        }

    merged_reasons: list[str] = []
    # Deterministic canonical status selection across all ranks:
    if failing_ranks:
        first_fail = by_rank[failing_ranks[0]]
        if failing_ranks[0] == 0:
            chosen_status = first_fail["local_status"]
        else:
            chosen_status = first_fail["local_status"]
        for r in failing_ranks:
            rv = by_rank[r]
            if rv["local_reasons"]:
                for rs in rv["local_reasons"]:
                    merged_reasons.append(rs if r == 0 else f"peer_rank={r}:{rv['local_status']}:{rs}")
            else:
                merged_reasons.append(f"rank={r}:{rv['local_status']}")
    else:
        chosen_status = "HARD_FAIL_SUBTIMER_INVALID"

    if not r0_sub_ok:
        if (not failing_ranks) or (failing_ranks == [0] and r0_reached_va):
            chosen_status = "HARD_FAIL_SUBTIMER_INVALID"
        for se in r0_sub_errs:
            merged_reasons.append(f"stage=sub_timer_validate:{se}")

    return {
        "consensus_valid": True,
        "qualified": False,
        "status": chosen_status,
        "reasons": merged_reasons,
        "peer_stage_mem_sync_s_by_rank": peer_diag,
    }


def run_m1_loop(
    *,
    schedule: list[M1RequestSpec],
    journal_path: Path,
    rank: int,
    sync_fn: Callable[[], None],
    all_gather_fn: Callable[[Any], list[Any]],
    encode_text_fn: Callable[[M1RequestSpec], tuple[Any, str, int]],
    denoise_fn: Callable[[M1RequestSpec, Any], dict[str, Any]],
    decode_and_mux_fn: Callable[[M1RequestSpec, Any, Any], dict[str, Any]],
    post_verify_fn: Callable[[M1RequestSpec, dict[str, Any]], dict[str, Any]],
    stage_mem_fn: Callable[[], dict[str, Any]] | None = None,
    allow_fixed_prompt: bool = False,
    multi_seed_prompt_reuse: bool = False,
    expected_world: int | None = None,
    expect_profile_req_idx: int | None = None,
    expected_video_audit_impl: str | None = None,
) -> dict[str, Any]:
    """Production Milestone-1 loop (v2.3.1):
    - Immediately validates all-rank stage memory telemetry after EACH stage (text_enc, preview_denoise,
      decode_and_mux, post_verify) and EARLY-STOPS on any telemetry invalidity or allocator retry/OOM,
      skipping all subsequent GPU stages for that request!
    - Local stage exceptions write atomic per-rank error file and IMMEDIATELY RE-RAISE.
    """
    if expected_video_audit_impl is not None and expected_video_audit_impl not in ("legacy_float32", "uint8_hist_exact"):
        raise ValueError(f"Invalid expected_video_audit_impl={expected_video_audit_impl!r}")
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    seen_text_shas: set[str] = set()
    seen_prompt_seed_pairs: set[tuple[str, int]] = set()
    emb_to_prompt_sha: dict[str, str] = {}
    seen_grid_shapes: set[tuple[int, ...]] = set()
    seen_text_shapes: set[tuple[int, ...]] = set()
    records: list[dict[str, Any]] = []

    def _raw_scalar(val: Any) -> Any:
        return val if isinstance(val, (int, float, bool, str, type(None))) else repr(val)

    def _extract_tensor_shape(obj: Any) -> tuple[int, ...] | None:
        shp = getattr(obj, "shape", None)
        if shp is None:
            return None
        try:
            dims = tuple(int(d) for d in shp)
        except Exception:
            return None
        return dims if dims else None
    aborted = False
    abort_reason: str | None = None

    def append_journal(obj: dict[str, Any]) -> None:
        if rank == 0:
            with journal_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def record_and_raise(req: M1RequestSpec, stage: str, exc: Exception) -> None:
        err_payload = {
            "event": "rank_exception",
            "rank": rank,
            "req_idx": req.req_idx,
            "req_id": req.req_id,
            "resolution": req.resolution,
            "phase": req.phase,
            "stage": stage,
            "status": "FAILED_EXCEPTION",
            "exception_type": type(exc).__name__,
            "exception_msg": str(exc),
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_write_json(journal_path.parent / f"m1_rank{rank}_error.json", err_payload)
        if rank == 0:
            append_journal({
                "event": "terminal",
                "req_idx": req.req_idx,
                "req_id": req.req_id,
                "resolution": req.resolution,
                "phase": req.phase,
                "seed": req.seed,
                "status": "FAILED_EXCEPTION",
                "qualified": False,
                "reasons": [f"rank={rank} stage={stage} {type(exc).__name__}: {exc}"],
            })
        raise exc

    def check_stage_mem(
        st_name: str,
        stage_peaks: dict[str, Any],
        stage_summaries: dict[str, Any],
    ) -> tuple[bool, str, list[str]]:
        if stage_mem_fn is None:
            return True, "OK", []
        gathered = all_gather_fn(stage_mem_fn())
        stage_peaks[st_name] = gathered
        w = expected_world if expected_world is not None else (len(gathered) if isinstance(gathered, list) else 1)
        ok_m, st_code, st_reasons, st_sum = validate_stage_mem_snapshot(st_name, gathered, w)
        stage_summaries[st_name] = st_sum
        return ok_m, st_code, st_reasons

    def emit_early_stop(
        req: M1RequestSpec,
        *,
        failed_stage: str,
        status_code: str,
        reasons: list[str],
        text_enc_s: float,
        txt_invocations: Any,
        txt_emb_sha: str,
        preview_denoise_s: float,
        forward_count: Any,
        observed_shapes: dict[str, Any] | None = None,
        first_observed_grid_shape: bool | str = "unknown",
        first_observed_text_shape: bool | str = "unknown",
        den: dict[str, Any],
        decode_called: bool,
        total_wall_s_raw: float,
        stage_peaks: dict[str, Any],
        stage_summaries: dict[str, Any],
    ) -> None:
        nonlocal aborted, abort_reason
        rec = {
            "event": "terminal",
            "req_idx": req.req_idx,
            "req_id": req.req_id,
            "resolution": req.resolution,
            "phase": req.phase,
            "seed": req.seed,
            "bucket": req.bucket,
            "scheduled_cold_post_init": req.scheduled_cold_post_init,
            "observed_shapes": observed_shapes,
            "first_observed_grid_shape": first_observed_grid_shape,
            "first_observed_text_shape": first_observed_text_shape,
            "compile_triggered": "unknown",
            "prompt_id": req.prompt_id,
            "prompt_sha256": req.prompt_sha256,
            "text_enc_invocations": _raw_scalar(txt_invocations),
            "text_emb_sha256": txt_emb_sha,
            "forward_count": _raw_scalar(forward_count),
            "denoise_step_ms": den.get("denoise_step_ms"),
            "prompt_mode": ("multi_prompt_6bucket_2seed_live_encode_verified" if multi_seed_prompt_reuse else ("fixed_prompt_seed_diag_live_encode_verified" if allow_fixed_prompt else "distinct_prompt_anti_cache")),
            "early_stopped_after_stage": failed_stage,
            "decode_called": decode_called,
            "status": status_code,
            "qualified": False,
            "reasons": reasons,
            "total_wall_s_raw": total_wall_s_raw,
            "total_wall_s": round(total_wall_s_raw, 4),
            "post_verify_s": 0.0,
            "stages_s": {
                "text_enc_s": round(text_enc_s, 4),
                "preview_denoise_s": round(preview_denoise_s, 4),
            },
            "allocator_stage_summaries": stage_summaries,
            "stage_peak_vram_by_rank": stage_peaks,
        }
        append_journal(rec)
        records.append(rec)
        aborted = True
        abort_reason = f"{req.req_id}:{status_code}:{failed_stage}"

    for req in schedule:
        if aborted:
            rec = {
                "event": "terminal",
                "req_idx": req.req_idx,
                "req_id": req.req_id,
                "resolution": req.resolution,
                "phase": req.phase,
                "seed": req.seed,
                "bucket": req.bucket,
                "scheduled_cold_post_init": req.scheduled_cold_post_init,
                "prompt_id": req.prompt_id,
                "status": "NOT_RUN",
                "qualified": False,
                "reasons": [f"aborted_earlier:{abort_reason}"],
            }
            append_journal(rec)
            records.append(rec)
            continue

        append_journal({
            "event": "started",
            "req_idx": req.req_idx,
            "req_id": req.req_id,
            "resolution": req.resolution,
            "phase": req.phase,
            "seed": req.seed,
            "bucket": req.bucket,
            "scheduled_cold_post_init": req.scheduled_cold_post_init,
            "prompt_id": req.prompt_id,
            "prompt_sha256": req.prompt_sha256,
            "t_prev_latent": req.t_prev_latent,
            "audio_latent_length": req.audio_latent_length,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

        stage = "pre_sync"
        stage_peaks: dict[str, Any] = {}
        stage_summaries: dict[str, Any] = {}
        text_enc_s = 0.0
        preview_denoise_s = 0.0
        stage_mem_sync_s = 0.0
        txt_invocations = 0
        txt_emb_sha = ""
        den: dict[str, Any] = {}
        forward_count = 0
        decode_called = False
        local_out: dict[str, Any] = {}
        outer_t0 = time.perf_counter()

        try:
            sync_fn()
            outer_t0 = time.perf_counter()

            # Stage 1: live text encode + immediate stage memory/allocator gate
            stage = "text_enc"
            grid_shape_t = (req.width, req.height, req.latent_w, req.latent_h, req.t_prev_latent, req.audio_latent_length)
            first_obs_grid = grid_shape_t not in seen_grid_shapes
            seen_grid_shapes.add(grid_shape_t)
            t_txt0 = time.perf_counter()
            txt_feat, txt_emb_sha, txt_invocations = encode_text_fn(req)
            sync_fn()
            text_enc_s = time.perf_counter() - t_txt0
            text_shape_t = _extract_tensor_shape(txt_feat)
            if text_shape_t is not None:
                first_obs_text: bool | str = text_shape_t not in seen_text_shapes
                seen_text_shapes.add(text_shape_t)
            else:
                first_obs_text = "unknown"
            observed_shapes = {
                "grid_shape": list(grid_shape_t),
                "text_emb_shape": list(text_shape_t) if text_shape_t is not None else None,
            }
            _t_ms0 = time.perf_counter()
            ok_m, st_code, st_reasons = check_stage_mem("text_enc", stage_peaks, stage_summaries)
            stage_mem_sync_s += time.perf_counter() - _t_ms0
            if not ok_m:
                emit_early_stop(
                    req, failed_stage="text_enc", status_code=st_code, reasons=st_reasons,
                    text_enc_s=text_enc_s, txt_invocations=txt_invocations, txt_emb_sha=txt_emb_sha,
                    preview_denoise_s=0.0, forward_count=0, den={}, decode_called=False,
                    total_wall_s_raw=time.perf_counter() - outer_t0,
                    stage_peaks=stage_peaks, stage_summaries=stage_summaries,
                    observed_shapes=observed_shapes,
                    first_observed_grid_shape=first_obs_grid,
                    first_observed_text_shape=first_obs_text,
                )
                continue

            # Stage 2: Preview 8-NFE denoise + immediate stage memory/allocator gate
            stage = "preview_denoise"
            t_den0 = time.perf_counter()
            den = denoise_fn(req, txt_feat)
            sync_fn()
            preview_denoise_s = time.perf_counter() - t_den0
            forward_count = den.get("forward_count", 0)
            _t_ms1 = time.perf_counter()
            ok_m, st_code, st_reasons = check_stage_mem("preview_denoise", stage_peaks, stage_summaries)
            stage_mem_sync_s += time.perf_counter() - _t_ms1
            if not ok_m:
                emit_early_stop(
                    req, failed_stage="preview_denoise", status_code=st_code, reasons=st_reasons,
                    text_enc_s=text_enc_s, txt_invocations=txt_invocations, txt_emb_sha=txt_emb_sha,
                    preview_denoise_s=preview_denoise_s, forward_count=forward_count, den=den, decode_called=False,
                    total_wall_s_raw=time.perf_counter() - outer_t0,
                    stage_peaks=stage_peaks, stage_summaries=stage_summaries,
                    observed_shapes=observed_shapes,
                    first_observed_grid_shape=first_obs_grid,
                    first_observed_text_shape=first_obs_text,
                )
                continue

            v_lat = den["video_latent"]
            a_lat = den["audio_latent"]
            local_v_fin = bool(den["video_finite"])
            local_a_fin = bool(den["audio_finite"])

            stage = "finite_gather"
            _t_fg0 = time.perf_counter()
            fin_flags = all_gather_fn((local_v_fin, local_a_fin))
            stage_mem_sync_s += time.perf_counter() - _t_fg0
            all_v_fin = all(x[0] for x in fin_flags)
            all_a_fin = all(x[1] for x in fin_flags)

            # Stage 3: decode + MP4 write + os.fsync() + wall-clock stop + immediate stage memory gate
            stage = "decode_and_mux"
            if all_v_fin and all_a_fin:
                decode_called = True
                local_out = decode_and_mux_fn(req, v_lat, a_lat) or {}
            _t_es0 = time.perf_counter()
            sync_fn()
            stage_mem_sync_s += time.perf_counter() - _t_es0
            total_wall_s_raw = time.perf_counter() - outer_t0
            ok_m, st_code, st_reasons = check_stage_mem("decode_and_mux", stage_peaks, stage_summaries)
            if not ok_m:
                emit_early_stop(
                    req, failed_stage="decode_and_mux", status_code=st_code, reasons=st_reasons,
                    text_enc_s=text_enc_s, txt_invocations=txt_invocations, txt_emb_sha=txt_emb_sha,
                    preview_denoise_s=preview_denoise_s, forward_count=forward_count, den=den, decode_called=decode_called,
                    total_wall_s_raw=total_wall_s_raw,
                    stage_peaks=stage_peaks, stage_summaries=stage_summaries,
                    observed_shapes=observed_shapes,
                    first_observed_grid_shape=first_obs_grid,
                    first_observed_text_shape=first_obs_text,
                )
                continue

            # Stage 4: post_verify (after wall-clock stop) + continuous tail boundary memory check
            stage = "post_verify"
            t_pv0 = time.perf_counter()
            if decode_called and rank == 0 and local_out.get("mp4_exists"):
                pv = post_verify_fn(req, local_out) or {}
                local_out.update(pv)
            sync_fn()
            post_verify_s = time.perf_counter() - t_pv0
            ok_m, st_code, st_reasons = check_stage_mem("post_verify_tail", stage_peaks, stage_summaries)
            if not ok_m:
                emit_early_stop(
                    req, failed_stage="post_verify_tail", status_code=st_code, reasons=st_reasons,
                    text_enc_s=text_enc_s, txt_invocations=txt_invocations, txt_emb_sha=txt_emb_sha,
                    preview_denoise_s=preview_denoise_s, forward_count=forward_count, den=den, decode_called=decode_called,
                    total_wall_s_raw=total_wall_s_raw,
                    stage_peaks=stage_peaks, stage_summaries=stage_summaries,
                    observed_shapes=observed_shapes,
                    first_observed_grid_shape=first_obs_grid,
                    first_observed_text_shape=first_obs_text,
                )
                continue
        except Exception as exc:
            record_and_raise(req, stage, exc)

        # Step A (v2.9.8): Rank 0 builds the authoritative full-precision timing bundle and executes
        # sub-timer validation on its OWN consistent timing boundary BEFORE the shared r0 broadcast.
        # Any exception on rank 0 is converted to a structured failure so rank 0 NEVER skips the
        # subsequent all-rank collectives!
        r0_bundle: dict[str, Any] | None = None
        if rank == 0:
            _r0_stage_errs: list[str] = []
            _r0_vd = 0.0
            _r0_ad = 0.0
            _r0_mx = 0.0
            _r0_stage_sum = text_enc_s + preview_denoise_s
            _r0_raw_ovh = total_wall_s_raw - _r0_stage_sum
            _r0_reached_va = False
            _r0_sub_timers_obj: dict[str, Any] | None = None
            try:
                _vd, _e1 = _parse_finite_float(local_out.get("vae_decode_s", 0.0), "vae_decode_s")
                _ad, _e2 = _parse_finite_float(local_out.get("audio_decode_s", 0.0), "audio_decode_s")
                _mx, _e3 = _parse_finite_float(local_out.get("mux_write_fsync_s", 0.0), "mux_write_fsync_s")
                for _er in (_e1, _e2, _e3):
                    if _er:
                        _r0_stage_errs.append(_er)
                _r0_vd = _vd if (_vd is not None and _vd >= 0.0) else 0.0
                _r0_ad = _ad if (_ad is not None and _ad >= 0.0) else 0.0
                _r0_mx = _mx if (_mx is not None and _mx >= 0.0) else 0.0
                if (_vd is not None and _vd < 0.0) or (_ad is not None and _ad < 0.0) or (_mx is not None and _mx < 0.0):
                    _r0_stage_errs.append("negative parent stage duration")
                _r0_stage_sum = text_enc_s + preview_denoise_s + _r0_vd + _r0_ad + _r0_mx
                _r0_raw_ovh = total_wall_s_raw - _r0_stage_sum
                _r0_reached_va = bool(
                    decode_called
                    and local_out.get("decoded_video_finite") is True
                    and local_out.get("decoded_audio_finite") is True
                )
                _req_active = bool(expected_video_audit_impl is not None and _r0_reached_va)
                _sub_ok, _sub_errs, _r0_sub_timers_obj = validate_and_build_sub_timers(
                    raw_overhead_s=_r0_raw_ovh,
                    mux_write_fsync_s=_r0_mx,
                    stage_mem_sync_s=stage_mem_sync_s,
                    r0_payload=local_out,
                    require_active=_req_active,
                    expected_video_audit_impl=(expected_video_audit_impl if _r0_reached_va else None),
                )
                _r0_stage_errs.extend(_sub_errs)
            except Exception as _r0_exc:
                _r0_stage_errs.append(f"rank0_subtimer_exception:{type(_r0_exc).__name__}:{_r0_exc}")
                _r0_sub_timers_obj = None
            r0_bundle = {
                "payload": local_out,
                "r0_authoritative_timing": {
                    "authoritative_rank": 0,
                    "total_wall_s_raw": float(total_wall_s_raw),
                    "text_enc_s": float(text_enc_s),
                    "preview_denoise_s": float(preview_denoise_s),
                    "vae_decode_s": float(_r0_vd),
                    "audio_decode_s": float(_r0_ad),
                    "mux_write_fsync_s": float(_r0_mx),
                    "stage_sum_s": float(_r0_stage_sum),
                    "raw_overhead_s": float(_r0_raw_ovh),
                    "stage_mem_sync_s": float(stage_mem_sync_s),
                    "sub_ok": (len(_r0_stage_errs) == 0),
                    "sub_errs": list(_r0_stage_errs),
                    "sub_timers_obj": _r0_sub_timers_obj,
                    "reached_va": bool(_r0_reached_va),
                },
            }

        # Collective 1: ALL ranks gather rank-0's payload + authoritative full-precision timing bundle in lockstep.
        gathered_r0 = all_gather_fn(r0_bundle if rank == 0 else None)
        _r0_list_ok = (
            isinstance(gathered_r0, list)
            and len(gathered_r0) >= 1
            and (expected_world is None or len(gathered_r0) == expected_world)
            and isinstance(gathered_r0[0], dict)
        )
        _non_none_r0 = [x for x in (gathered_r0 if _r0_list_ok else []) if x is not None]
        _r0_conflict = (len(_non_none_r0) > 1 and any(x != _non_none_r0[0] for x in _non_none_r0[1:]))
        _r0_entry = gathered_r0[0] if (_r0_list_ok and not _r0_conflict) else None
        if isinstance(_r0_entry, dict) and "payload" in _r0_entry and "r0_authoritative_timing" in _r0_entry:
            r0_payload = _r0_entry["payload"] if isinstance(_r0_entry["payload"], dict) else {}
            r0_auth = _r0_entry["r0_authoritative_timing"]
        else:
            r0_payload = _r0_entry if isinstance(_r0_entry, dict) else {}
            r0_auth = None

        # Aggregate validated continuous allocator deltas across all stages
        max_alloc_retries = max((int(s.get("max_alloc_retries_delta", 0)) for s in stage_summaries.values()), default=0)
        max_ooms = max((int(s.get("max_ooms_delta", 0)) for s in stage_summaries.values()), default=0)
        free_vals = [float(s["min_driver_free_gib"]) for s in stage_summaries.values() if s.get("min_driver_free_gib") is not None]
        min_driver_free_gib = min(free_vals) if free_vals else None

        # Step B (v2.9.8): Each rank evaluates local redlines/seed/profile inside a structured try/except
        # so NO surviving rank can raise/skip before the all-rank consensus checkpoint.
        prof_inv = den.get("profile_invocations", 0)
        prof_scope = den.get("profile_scope")
        try:
            local_qualified, local_status, local_reasons = evaluate_m1_redlines(
                req=req,
                text_enc_s=text_enc_s,
                text_enc_invocations=txt_invocations,
                text_emb_sha256=txt_emb_sha,
                seen_text_emb_shas=seen_text_shas,
                forward_count=forward_count,
                latent_video_finite=all_v_fin,
                latent_audio_finite=all_a_fin,
                decoded_video_finite=r0_payload.get("decoded_video_finite"),
                decoded_audio_finite=r0_payload.get("decoded_audio_finite"),
                black_frame_ratio=r0_payload.get("black_frame_ratio"),
                flash_spike_ratio=r0_payload.get("flash_spike_ratio"),
                audio_rms=r0_payload.get("audio_rms"),
                audio_clip_count=r0_payload.get("audio_clip_count"),
                vae_native_frames=r0_payload.get("vae_native_frames"),
                exported_video_frames=r0_payload.get("exported_video_frames"),
                audio_pcm_samples=r0_payload.get("audio_pcm_samples"),
                audio_pcm_sr=r0_payload.get("audio_pcm_sr"),
                mp4_exists=bool(r0_payload.get("mp4_exists", False)),
                stream_probe=r0_payload.get("stream_probe"),
                allow_fixed_prompt=(allow_fixed_prompt or multi_seed_prompt_reuse),
                max_alloc_retries_delta=max_alloc_retries,
                max_ooms_delta=max_ooms,
            )
            if multi_seed_prompt_reuse:
                pair = (req.prompt_sha256, int(req.seed))
                if pair in seen_prompt_seed_pairs:
                    local_qualified = False
                    local_status = "HARD_FAIL_DUPLICATE_PROMPT_SEED"
                    local_reasons.append(f"duplicate (prompt_sha256, seed) pair: {req.prompt_id}, seed={req.seed}")
                seen_prompt_seed_pairs.add(pair)
                if txt_emb_sha:
                    prev_psha = emb_to_prompt_sha.get(txt_emb_sha)
                    if prev_psha is not None and prev_psha != req.prompt_sha256:
                        local_qualified = False
                        local_status = "HARD_FAIL_TEXT_EMB_COLLISION"
                        local_reasons.append(
                            f"distinct prompts produced identical text_emb_sha256={txt_emb_sha[:12]} ({req.prompt_id})"
                        )
                    emb_to_prompt_sha[txt_emb_sha] = req.prompt_sha256
            if expect_profile_req_idx is not None:
                want_inv = 1 if req.req_idx == expect_profile_req_idx else 0
                if isinstance(prof_inv, bool) or not isinstance(prof_inv, int) or prof_inv != want_inv:
                    local_qualified = False
                    local_status = "HARD_FAIL_PROFILE_CONTRACT"
                    local_reasons.append(f"req_idx={req.req_idx}: profile_invocations={prof_inv} != expected {want_inv}")
                if want_inv == 1 and prof_scope != "preview_8nfe_only":
                    local_qualified = False
                    local_status = "HARD_FAIL_PROFILE_CONTRACT"
                    local_reasons.append(f"req_idx={req.req_idx}: profile_scope={prof_scope!r} != 'preview_8nfe_only'")
                if want_inv == 1 and den.get("profile_budget_ok") is False:
                    local_qualified = False
                    local_status = "HARD_FAIL_PROFILE_BUDGET"
                    local_reasons.append(f"req_idx={req.req_idx}: profile artifact budget/completeness check failed: {den.get('profile_budget_errors')}")
            if txt_emb_sha:
                seen_text_shas.add(txt_emb_sha)
        except Exception as _eval_exc:
            local_qualified = False
            local_status = "HARD_FAIL_LOCAL_EVAL_EXCEPTION"
            local_reasons = [f"local_eval_exception:{type(_eval_exc).__name__}:{_eval_exc}"]

        # Collective 2 (v2.9.8): Strict all-rank consensus checkpoint reached in identical order by ALL ranks.
        local_vote = {
            "rank": rank,
            "req_idx": req.req_idx,
            "req_id": req.req_id,
            "stage": "post_eval_consensus",
            "local_qualified": bool(local_qualified),
            "local_status": str(local_status),
            "local_reasons": [str(x) for x in local_reasons],
            "local_stage_mem_sync_s": float(stage_mem_sync_s),
        }
        gathered_votes = all_gather_fn(local_vote)
        consensus = validate_and_resolve_rank_consensus(
            gathered_votes,
            expected_world=expected_world,
            req_idx=req.req_idx,
            req_id=req.req_id,
            expected_stage="post_eval_consensus",
            r0_auth=r0_auth,
            require_sub_timers_if_reached=(expected_video_audit_impl is not None),
        )
        qualified = bool(consensus["qualified"])
        status = str(consensus["status"])
        reasons = list(consensus["reasons"])
        peer_stage_mem_sync_by_rank = consensus["peer_stage_mem_sync_s_by_rank"]

        # Authoritative full-precision timings come strictly from rank 0's consistent timing boundary!
        if isinstance(r0_auth, dict) and validate_r0_authoritative_timing(r0_auth)[0]:
            auth_total_wall_s_raw = float(r0_auth["total_wall_s_raw"])
            auth_text_enc_s = float(r0_auth["text_enc_s"])
            auth_preview_denoise_s = float(r0_auth["preview_denoise_s"])
            auth_vae_decode_s = float(r0_auth["vae_decode_s"])
            auth_audio_decode_s = float(r0_auth["audio_decode_s"])
            auth_mux_write_fsync_s = float(r0_auth["mux_write_fsync_s"])
            auth_stage_sum_s = float(r0_auth["stage_sum_s"])
            auth_raw_overhead_s = float(r0_auth["raw_overhead_s"])
            sub_timers_obj = r0_auth.get("sub_timers_obj")
        else:
            auth_total_wall_s_raw = float(total_wall_s_raw)
            auth_text_enc_s = float(text_enc_s)
            auth_preview_denoise_s = float(preview_denoise_s)
            auth_vae_decode_s = 0.0
            auth_audio_decode_s = 0.0
            auth_mux_write_fsync_s = 0.0
            auth_stage_sum_s = auth_text_enc_s + auth_preview_denoise_s
            auth_raw_overhead_s = auth_total_wall_s_raw - auth_stage_sum_s
            sub_timers_obj = None

        rec = {
            "event": "terminal",
            "req_idx": req.req_idx,
            "req_id": req.req_id,
            "resolution": req.resolution,
            "phase": req.phase,
            "seed": req.seed,
            "bucket": req.bucket,
            "scheduled_cold_post_init": req.scheduled_cold_post_init,
            "observed_shapes": observed_shapes,
            "first_observed_grid_shape": first_obs_grid,
            "first_observed_text_shape": first_obs_text,
            "compile_triggered": "unknown",
            "prompt_id": req.prompt_id,
            "prompt_sha256": req.prompt_sha256,
            "text_enc_invocations": _raw_scalar(txt_invocations),
            "text_emb_sha256": txt_emb_sha,
            "forward_count": _raw_scalar(forward_count),
            "profile_invocations": int(prof_inv) if isinstance(prof_inv, int) and not isinstance(prof_inv, bool) else 0,
            "profile_scope": prof_scope,
            "profile_artifact_report": den.get("profile_artifact_report"),
            "denoise_step_ms": den.get("denoise_step_ms"),
            "prompt_mode": ("multi_prompt_6bucket_2seed_live_encode_verified" if multi_seed_prompt_reuse else ("fixed_prompt_seed_diag_live_encode_verified" if allow_fixed_prompt else "distinct_prompt_anti_cache")),
            "allocator_summary": {
                "max_alloc_retries_delta": max_alloc_retries,
                "max_ooms_delta": max_ooms,
                "min_driver_free_gib": round(min_driver_free_gib, 3) if min_driver_free_gib is not None else None,
            },
            "allocator_stage_summaries": stage_summaries,
            "actual_sigmas": den.get("actual_sigmas"),
            "initial_noise_meta": den.get("initial_noise_meta"),
            "decode_called": decode_called,
            "status": status,
            "qualified": qualified,
            "reasons": reasons,
            "total_wall_s_raw": auth_total_wall_s_raw,
            "total_wall_s": round(auth_total_wall_s_raw, 4),
            "post_verify_s": round(post_verify_s, 4),
            "stages_s": {
                "text_enc_s": round(auth_text_enc_s, 4),
                "preview_denoise_s": round(auth_preview_denoise_s, 4),
                "vae_decode_s": round(auth_vae_decode_s, 4),
                "audio_decode_s": round(auth_audio_decode_s, 4),
                "mux_write_fsync_s": round(auth_mux_write_fsync_s, 4),
                "stage_sum_s": round(auth_stage_sum_s, 4),
                "overhead_s": round(auth_raw_overhead_s, 4),
            },
            **({"sub_timers_s": sub_timers_obj} if (sub_timers_obj is not None or expected_video_audit_impl is not None) else {}),
            "peer_stage_mem_sync_s_by_rank": peer_stage_mem_sync_by_rank,
            "stage_peak_vram_by_rank": stage_peaks if stage_peaks else None,
            "metrics": {
                "black_frame_ratio": r0_payload.get("black_frame_ratio"),
                "flash_spike_ratio": r0_payload.get("flash_spike_ratio"),
                "audio_rms": r0_payload.get("audio_rms"),
                "audio_peak_abs": r0_payload.get("audio_peak_abs"),
                "audio_clip_count": r0_payload.get("audio_clip_count"),
                "vae_native_frames": r0_payload.get("vae_native_frames"),
                "exported_video_frames": r0_payload.get("exported_video_frames"),
                "audio_pcm_samples": r0_payload.get("audio_pcm_samples"),
                "mp4_path": r0_payload.get("mp4_path"),
                "mp4_sha256": r0_payload.get("mp4_sha256"),
                "stream_probe": r0_payload.get("stream_probe"),
            },
        }
        # Journal terminal & loop abort decision happen STRICTLY AFTER all-rank consensus resolves!
        append_journal(rec)
        records.append(rec)

        if not qualified:
            aborted = True
            abort_reason = f"{req.req_id}:{status}"

    summary = summarize_m1_results(records, aborted=aborted, abort_reason=abort_reason, require_seed_and_bucket=multi_seed_prompt_reuse)
    total_fwds = sum(r["forward_count"] for r in records if r.get("status") != "NOT_RUN" and type(r.get("forward_count")) is int)
    total_profs = sum(r["profile_invocations"] for r in records if r.get("status") != "NOT_RUN" and type(r.get("profile_invocations")) is int)
    summary["execution_counts"] = {
        "total_forward_count": total_fwds,
        "total_profile_invocations": total_profs,
        "expected_forward_count_if_complete": len(schedule) * FROZEN_EXPECTED_FORWARD_COUNT,
        "expected_profile_invocations_if_complete": (1 if expect_profile_req_idx is not None else 0),
    }
    if expect_profile_req_idx is not None and not summary["aborted"]:
        exp_fwds = len(schedule) * FROZEN_EXPECTED_FORWARD_COUNT
        if total_fwds != exp_fwds or total_profs != 1:
            summary["aborted"] = True
            summary["abort_reason"] = f"profile_contract_mismatch:fwds={total_fwds}/{exp_fwds},profs={total_profs}/1"
            summary["m1_all_pass"] = False
    return summary


def summarize_m1_results(
    records: list[dict[str, Any]],
    *,
    aborted: bool,
    abort_reason: str | None,
    require_seed_and_bucket: bool = False,
) -> dict[str, Any]:
    record_validation_errors: list[str] = []
    valid_records: list[dict[str, Any]] = []
    for idx, r in enumerate(records):
        if not isinstance(r, dict):
            record_validation_errors.append(f"record[{idx}]: not a dict ({type(r).__name__})")
            continue
        valid_records.append(r)
        st = r.get("status")
        q = r.get("qualified")
        if not isinstance(st, str) or not st.strip():
            record_validation_errors.append(f"record[{idx}]: invalid status ({st!r})")
        if type(q) is not bool:
            record_validation_errors.append(f"record[{idx}]: qualified must be strict bool (got {q!r} type={type(q).__name__})")
        else:
            if st == "NOT_RUN" and q is not False:
                record_validation_errors.append(f"record[{idx}]: NOT_RUN record cannot have qualified=True")
            elif q is True and st != "QUALIFIED":
                record_validation_errors.append(f"record[{idx}]: qualified=True inconsistent with status={st!r}")
            elif st == "QUALIFIED" and q is not True:
                record_validation_errors.append(f"record[{idx}]: status='QUALIFIED' inconsistent with qualified={q!r}")
        if "seed" in r and r["seed"] is not None:
            if type(r["seed"]) is not int:
                record_validation_errors.append(f"record[{idx}]: seed must be strict non-bool int (got {r['seed']!r} type={type(r['seed']).__name__})")

    is_stab_batch = require_seed_and_bucket or any(
        r.get("prompt_mode") == "multi_prompt_6bucket_2seed_live_encode_verified"
        for r in valid_records
    )
    has_any_seed = any("seed" in r and r["seed"] is not None for r in valid_records)
    has_any_bucket = any(isinstance(r.get("bucket"), str) and bool(r["bucket"].strip()) for r in valid_records)
    for idx, r in enumerate(valid_records):
        st = r.get("status")
        if is_stab_batch or (has_any_seed and st != "NOT_RUN"):
            if "seed" not in r or r["seed"] is None or type(r["seed"]) is not int:
                if not any(f"record[{idx}]: seed" in e for e in record_validation_errors):
                    record_validation_errors.append(
                        f"record[{idx}] ({r.get('req_id', '?')}): missing or invalid seed ({r.get('seed')!r}) in seeded/STAB batch"
                    )
        if (is_stab_batch or has_any_bucket) and r.get("phase") == "warm" and st != "NOT_RUN":
            bval = r.get("bucket")
            if not isinstance(bval, str) or not bval.strip():
                record_validation_errors.append(
                    f"record[{idx}] ({r.get('req_id', '?')}): missing or empty bucket ({bval!r}) in bucketed/STAB batch"
                )

    def _is_valid_qualified(r: dict[str, Any]) -> bool:
        return r.get("status") == "QUALIFIED" and type(r.get("qualified")) is bool and r["qualified"] is True

    def _strict_raw_wall(r: dict[str, Any], label: str) -> tuple[float | None, str | None]:
        if "total_wall_s_raw" not in r:
            return None, f"{label}: missing required raw field total_wall_s_raw (display fallback forbidden)"
        w, err = _parse_finite_float(r.get("total_wall_s_raw"), f"{label}.total_wall_s_raw")
        if err or w is None or w < 0.0:
            return None, err or f"{label}.total_wall_s_raw negative ({w})"
        return w, None

    planned = len(records)
    not_run = sum(1 for r in valid_records if r.get("status") == "NOT_RUN")
    executed = planned - not_run
    qualified = sum(1 for r in valid_records if _is_valid_qualified(r))
    failed = executed - qualified  # Guaranteed >= 0 because qualified subset of executed

    by_res: dict[str, Any] = {}
    for res in ("272p", "540p"):
        res_recs = [r for r in valid_records if r.get("resolution") == res]
        cold_recs = [r for r in res_recs if r.get("phase") == "cold"]
        warm_recs = [r for r in res_recs if r.get("phase") == "warm"]
        prof_recs = [r for r in res_recs if r.get("phase") == "warm_profiled"]
        warm_exec = [r for r in warm_recs if r.get("status") != "NOT_RUN"]
        warm_qual = [r for r in warm_recs if _is_valid_qualified(r)]
        warm_walls: list[float] = []
        wall_valid = True
        for r in warm_qual:
            w, err = _strict_raw_wall(r, f"{res}/{r.get('req_id', '?')}")
            if err or w is None:
                wall_valid = False
                record_validation_errors.append(err or f"{res}: invalid total_wall_s_raw")
            else:
                warm_walls.append(w)
        if not wall_valid:
            warm_walls = []
        warm_p50_raw = percentile_linear(warm_walls, 50.0) if (wall_valid and warm_walls) else None
        warm_p95_raw = percentile_linear(warm_walls, 95.0) if (wall_valid and warm_walls) else None
        warm_max_raw = max(warm_walls) if (wall_valid and warm_walls) else None
        warm_fail_cnt = len(warm_recs) - len(warm_qual)
        warm_fail_rate = warm_fail_cnt / float(len(warm_recs)) if warm_recs else 1.0
        res_gate_pass = (
            wall_valid
            and not record_validation_errors
            and len(warm_recs) == 3
            and len(warm_qual) == 3
            and warm_p50_raw is not None
            and warm_p50_raw <= FROZEN_REALTIME_GATE_S
        )
        by_res[res] = {
            "cold": {
                "planned": len(cold_recs),
                "qualified": sum(1 for r in cold_recs if _is_valid_qualified(r)),
                "total_wall_s": cold_recs[0].get("total_wall_s") if cold_recs and cold_recs[0].get("status") != "NOT_RUN" else None,
            },
            "warm_profiled_excluded_from_p50": {
                "planned": len(prof_recs),
                "qualified": sum(1 for r in prof_recs if _is_valid_qualified(r)),
                "excluded_from_warm_p50": True,
                "total_wall_s": prof_recs[0].get("total_wall_s") if prof_recs and prof_recs[0].get("status") != "NOT_RUN" else None,
            },
            "warm": {
                "planned": len(warm_recs),
                "executed": len(warm_exec),
                "qualified": len(warm_qual),
                "failed_or_not_run": warm_fail_cnt,
                "fail_rate": round(warm_fail_rate, 4),
                "raw_wall_valid": wall_valid,
                "walls_s_raw": warm_walls,
                "p50_wall_s_raw": warm_p50_raw,
                "p95_wall_s_raw": warm_p95_raw,
                "max_wall_s_raw": warm_max_raw,
                "p50_wall_s": round(warm_p50_raw, 4) if warm_p50_raw is not None else None,
                "p95_wall_s": round(warm_p95_raw, 4) if warm_p95_raw is not None else None,
                "max_wall_s": round(warm_max_raw, 4) if warm_max_raw is not None else None,
                "realtime_gate_s": FROZEN_REALTIME_GATE_S,
                "m1_realtime_gate_pass": res_gate_pass,
            },
        }

    def _group_warm_stats(group_label: str, group_recs: list[dict[str, Any]]) -> dict[str, Any]:
        g_not_run = sum(1 for r in group_recs if r.get("status") == "NOT_RUN")
        g_exec = len(group_recs) - g_not_run
        g_qual = [r for r in group_recs if _is_valid_qualified(r)]
        g_fail = g_exec - len(g_qual)
        group_consistent = True
        for r in group_recs:
            st = r.get("status")
            q = r.get("qualified")
            if type(q) is not bool or (st == "NOT_RUN" and q is not False) or (q is True and st != "QUALIFIED") or (st == "QUALIFIED" and q is not True):
                group_consistent = False
            if "seed" in r and r["seed"] is not None and type(r["seed"]) is not int:
                group_consistent = False
        walls: list[float] = []
        raw_valid = group_consistent
        for r in g_qual:
            w, err = _strict_raw_wall(r, f"{group_label}/{r.get('req_id', '?')}")
            if err or w is None:
                raw_valid = False
            else:
                walls.append(w)
        if not raw_valid:
            walls = []
        return {
            "planned": len(group_recs),
            "executed": g_exec,
            "qualified": len(g_qual),
            "failed": g_fail,
            "not_run": g_not_run,
            "raw_wall_valid": raw_valid,
            "walls_s_raw": walls,
            "p50_wall_s_raw": percentile_linear(walls, 50.0) if (raw_valid and walls) else None,
            "p95_wall_s_raw": percentile_linear(walls, 95.0) if (raw_valid and walls) else None,
            "max_wall_s_raw": max(walls) if (raw_valid and walls) else None,
        }

    warm_all = [r for r in valid_records if r.get("phase") == "warm"]
    buckets_present = sorted({r.get("bucket").strip() for r in warm_all if isinstance(r.get("bucket"), str) and r.get("bucket").strip()})
    by_bucket = {b: _group_warm_stats(f"bucket:{b}", [r for r in warm_all if isinstance(r.get("bucket"), str) and r.get("bucket").strip() == b]) for b in buckets_present}
    seeds_present = sorted({r["seed"] for r in warm_all if type(r.get("seed")) is int})
    by_seed = {str(sd): _group_warm_stats(f"seed:{sd}", [r for r in warm_all if type(r.get("seed")) is int and r["seed"] == sd]) for sd in seeds_present}

    if warm_all and (is_stab_batch or has_any_seed):
        if is_stab_batch:
            seed_covered = sum(st["planned"] for st in by_seed.values())
            if seed_covered != len(warm_all):
                record_validation_errors.append(
                    f"by_seed coverage incomplete: covered={seed_covered} != expected_warm={len(warm_all)}"
                )
        else:
            warm_exec = [r for r in warm_all if r.get("status") != "NOT_RUN"]
            seed_covered_exec = sum(1 for r in warm_exec if type(r.get("seed")) is int)
            if seed_covered_exec != len(warm_exec):
                record_validation_errors.append(
                    f"by_seed legacy executed coverage incomplete: covered={seed_covered_exec} != expected_exec_warm={len(warm_exec)}"
                )
    if warm_all and (is_stab_batch or has_any_bucket):
        if is_stab_batch:
            bucket_covered = sum(st["planned"] for st in by_bucket.values())
            if bucket_covered != len(warm_all):
                record_validation_errors.append(
                    f"by_bucket coverage incomplete: covered={bucket_covered} != expected_warm={len(warm_all)}"
                )
        else:
            warm_exec = [r for r in warm_all if r.get("status") != "NOT_RUN"]
            bucket_covered_exec = sum(1 for r in warm_exec if isinstance(r.get("bucket"), str) and bool(r["bucket"].strip()))
            if bucket_covered_exec != len(warm_exec):
                record_validation_errors.append(
                    f"by_bucket legacy executed coverage incomplete: covered={bucket_covered_exec} != expected_exec_warm={len(warm_exec)}"
                )

    stats_valid = len(record_validation_errors) == 0
    final_aborted = aborted or (not stats_valid)
    final_abort_reason = abort_reason
    if not stats_valid:
        err_snip = "; ".join(record_validation_errors[:5])
        final_abort_reason = f"{abort_reason}; stats_validation_failed:{err_snip}" if abort_reason else f"stats_validation_failed:{err_snip}"

    return {
        "milestone_name": "non-1080p single-request realtime engineering milestone (M1)",
        "aborted": final_aborted,
        "abort_reason": final_abort_reason,
        "stats_valid": stats_valid,
        "record_validation_errors": record_validation_errors,
        "denominators": {
            "planned": planned,
            "executed": executed,
            "qualified": qualified,
            "failed": failed,
            "not_run": not_run,
        },
        "by_resolution": by_res,
        "by_bucket": by_bucket,
        "by_seed": by_seed,
        "m1_all_pass": (
            not final_aborted
            and stats_valid
            and qualified == planned == 8
            and by_res["272p"]["warm"]["m1_realtime_gate_pass"]
            and by_res["540p"]["warm"]["m1_realtime_gate_pass"]
        ),
        "records": records,
    }
