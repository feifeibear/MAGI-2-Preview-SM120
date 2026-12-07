#!/usr/bin/env python3
"""Bounded-domain uint8 histogram video redline audit & policy gate (v2.9.8 portable release).

Supported fast-path domain & scope honesty:
  - Fast histogram path runs ONLY on 4D C-contiguous uint8 numpy.ndarray (T, H, W, C) with size > 0.
  - ANY non-C-contiguous array, non-uint8 dtype, non-ndarray sequence, or no-numpy environment
    falls back IN FULL to untouched frozen audit_video_frames_u8() (preserving exact NumPy axis-1
    layout/pairwise reduction behavior, e.g. non-C-contiguous 512x896x3 frames).
  - Preserves exact native return dtype of np.percentile(float32_array, 99.0, axis=1) (float64 on
    NumPy 1.26.x, float32 on NumPy 2.x) — NEVER downcasts fallback p99 values to float32, preventing
    threshold flips such as float64(9.999999999068677) < 10.0 rounding up to float32(10.0)!
  - Safety-margin single-frame fallback:
      * mean_margin=1e-2 around FROZEN_BLACK_FRAME_MEAN_THRESH (2.0) and min(means)
      * flash_margin=5e-2 around FROZEN_FLASH_DELTA_THRESH (35.0) for adjacent pairs (i, i+1)
      * p99_margin=1e-2 around FROZEN_BLACK_FRAME_P99_THRESH (10.0) (ALWAYS, regardless of v_lo==v_hi)
        and around min(p99) (for any fractional p99 or single argmin representative).
  - Margin validity assumption: applies to 4D C-contiguous uint8 frames where single-frame float32
    pairwise mean error relative to exact integer sum/N stays well inside mean_margin (1e-2) and
    flash_margin (5e-2). Parity on tested domain + boundary counterexamples + 12 exported MP4s is
    reported strictly within tested NumPy versions and does NOT claim universal equivalence over
    untested NumPy builds or extreme synthetic dimensions where float32 accumulation error > margin.
"""

from __future__ import annotations

import math
from typing import Any

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

from m1_e2e_spec import (
    FROZEN_BLACK_FRAME_MEAN_THRESH,
    FROZEN_BLACK_FRAME_P99_THRESH,
    FROZEN_FLASH_DELTA_THRESH,
    audit_video_frames_u8,
)

VALID_VIDEO_AUDIT_IMPLS = ("legacy_float32", "uint8_hist_exact")
DEFAULT_VIDEO_AUDIT_IMPL = "legacy_float32"
DEFAULT_MEAN_SAFETY_MARGIN = 1e-2
DEFAULT_P99_SAFETY_MARGIN = 1e-2
DEFAULT_FLASH_SAFETY_MARGIN = 5e-2

_NATIVE_PCT_DTYPE = (
    _np.percentile(_np.zeros((1, 2), dtype=_np.float32), 99.0, axis=1).dtype
    if _np is not None
    else None
)


def parse_video_audit_impl_flag(raw: Any) -> str:
    """Strict parser for MAGI2_VIDEO_AUDIT_IMPL (None -> legacy_float32 default; fail-closed otherwise)."""
    if raw is None:
        return DEFAULT_VIDEO_AUDIT_IMPL
    if not isinstance(raw, str):
        raise ValueError(f"Invalid MAGI2_VIDEO_AUDIT_IMPL type={type(raw).__name__}; expected str or None")
    if raw in VALID_VIDEO_AUDIT_IMPLS:
        return raw
    raise ValueError(f"Invalid MAGI2_VIDEO_AUDIT_IMPL={raw!r}; must be one of {VALID_VIDEO_AUDIT_IMPLS}")


def _is_strict_nonneg_int(v: Any) -> bool:
    return type(v) is int and v >= 0


def make_video_audit_stats(impl: str) -> dict[str, Any]:
    impl_v = parse_video_audit_impl_flag(impl)
    return {
        "impl": impl_v,
        "invocations": 0,
        "failed": 0,
        "histogram_calls": 0,
        "full_legacy_calls": 0,
        "fallback_mean_frames_total": 0,
        "fallback_p99_frames_total": 0,
        "fallback_reasons": [],
    }


def _full_legacy_fallback(
    frames_u8: Any,
    *,
    impl_v: str,
    reason: str,
    stats: dict[str, Any] | None,
) -> tuple[dict[str, float], dict[str, Any]]:
    res = audit_video_frames_u8(frames_u8)
    n_frames = (
        int(frames_u8.shape[0])
        if (_np is not None and isinstance(frames_u8, _np.ndarray) and frames_u8.ndim >= 1)
        else (len(frames_u8) if hasattr(frames_u8, "__len__") else 0)
    )
    meta = {
        "impl": impl_v,
        "used_histogram": False,
        "n_frames": n_frames,
        "fallback_mean_frames": n_frames,
        "fallback_p99_frames": n_frames,
        "fallback_reason": reason,
    }
    if stats is not None:
        stats["invocations"] += 1
        stats["full_legacy_calls"] += 1
        stats["fallback_mean_frames_total"] += n_frames
        stats["fallback_p99_frames_total"] += n_frames
        if reason != "legacy_mode":
            stats["fallback_reasons"].append(reason)
    return res, meta


def audit_video_frames_u8_dispatch(
    frames_u8: Any,
    *,
    impl: str = DEFAULT_VIDEO_AUDIT_IMPL,
    stats: dict[str, Any] | None = None,
    mean_margin: float = DEFAULT_MEAN_SAFETY_MARGIN,
    p99_margin: float = DEFAULT_P99_SAFETY_MARGIN,
    flash_margin: float = DEFAULT_FLASH_SAFETY_MARGIN,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run video frame redline audit under selected impl, returning (audit_dict, call_meta)."""
    impl_v = parse_video_audit_impl_flag(impl)
    try:
        if impl_v == "legacy_float32":
            return _full_legacy_fallback(frames_u8, impl_v="legacy_float32", reason="legacy_mode", stats=stats)

        if _np is None:
            return _full_legacy_fallback(frames_u8, impl_v=impl_v, reason="no_numpy", stats=stats)
        if not isinstance(frames_u8, _np.ndarray):
            return _full_legacy_fallback(
                frames_u8, impl_v=impl_v, reason=f"non_ndarray:{type(frames_u8).__name__}", stats=stats
            )

        if frames_u8.ndim != 4 or frames_u8.shape[0] == 0:
            raise ValueError(f"Expected (T, H, W, C) video array, got {frames_u8.shape!r}")
        if frames_u8.size == 0:
            raise ValueError(f"Empty spatial/channel dimension in video array, got {frames_u8.shape!r}")

        if frames_u8.dtype != _np.uint8:
            return _full_legacy_fallback(
                frames_u8, impl_v=impl_v, reason=f"non_uint8_dtype:{frames_u8.dtype}", stats=stats
            )

        # CRITICAL: non-C-contiguous layout changes NumPy axis-1 float32 reduction order -> full legacy fallback!
        if not frames_u8.flags["C_CONTIGUOUS"]:
            return _full_legacy_fallback(frames_u8, impl_v=impl_v, reason="non_c_contiguous", stats=stats)

        T = int(frames_u8.shape[0])
        uflat = frames_u8.reshape(T, -1)
        n_pix = int(uflat.shape[1])

        pos = 0.99 * (n_pix - 1)
        lo_idx = int(math.floor(pos))
        hi_idx = int(math.ceil(pos))
        frac = pos - lo_idx

        vals_i64 = _np.arange(256, dtype=_np.int64)
        means_f64 = _np.empty(T, dtype=_np.float64)
        p99_f64 = _np.empty(T, dtype=_np.float64)
        p99_fractional = _np.zeros(T, dtype=bool)
        for fi in range(T):
            hist = _np.bincount(uflat[fi], minlength=256)
            means_f64[fi] = float((hist * vals_i64).sum()) / float(n_pix)
            cdf = hist.cumsum()
            v_lo = int(_np.searchsorted(cdf, lo_idx + 1))
            v_hi = int(_np.searchsorted(cdf, hi_idx + 1))
            if v_lo == v_hi:
                p99_f64[fi] = float(v_lo)
            else:
                p99_fractional[fi] = True
                p99_f64[fi] = v_lo + frac * (v_hi - v_lo)

        fb_mean: set[int] = set()
        fb_p99: set[int] = set()

        min_m64 = float(means_f64.min())
        min_p64 = float(p99_f64.min())
        min_p_idx = int(_np.argmin(p99_f64))

        for fi in range(T):
            if abs(means_f64[fi] - FROZEN_BLACK_FRAME_MEAN_THRESH) <= mean_margin:
                fb_mean.add(fi)
            if abs(means_f64[fi] - min_m64) <= mean_margin:
                fb_mean.add(fi)
            # ALWAYS fallback near FROZEN_BLACK_FRAME_P99_THRESH (10.0) even when v_lo==v_hi!
            if abs(p99_f64[fi] - FROZEN_BLACK_FRAME_P99_THRESH) <= p99_margin:
                fb_p99.add(fi)
            if p99_fractional[fi] and abs(p99_f64[fi] - min_p64) <= p99_margin:
                fb_p99.add(fi)
        if p99_fractional[min_p_idx]:
            fb_p99.add(min_p_idx)

        if T > 1:
            diffs_f64 = _np.abs(_np.diff(means_f64))
            for i in range(T - 1):
                if abs(float(diffs_f64[i]) - FROZEN_FLASH_DELTA_THRESH) <= flash_margin:
                    fb_mean.add(i)
                    fb_mean.add(i + 1)

        means_f32 = means_f64.astype(_np.float32)
        # Preserve EXACT native np.percentile return dtype (float64 on NumPy 1.26.x, float32 on NumPy 2.x)!
        p99_out = p99_f64.astype(_NATIVE_PCT_DTYPE, copy=True)

        for fi in sorted(fb_mean | fb_p99):
            row_f32 = _np.asarray(uflat[fi], dtype=_np.float32)
            if fi in fb_mean:
                means_f32[fi] = row_f32.mean()
            if fi in fb_p99:
                p99_out[fi] = _np.percentile(row_f32.reshape(1, -1), 99.0, axis=1)[0]

        black_ratio = float(
            ((means_f32 < FROZEN_BLACK_FRAME_MEAN_THRESH) & (p99_out < FROZEN_BLACK_FRAME_P99_THRESH)).mean()
        )
        flash_ratio = (
            float((_np.abs(_np.diff(means_f32)) > FROZEN_FLASH_DELTA_THRESH).mean()) if T > 1 else 0.0
        )
        res = {
            "black_frame_ratio": round(black_ratio, 6),
            "flash_spike_ratio": round(flash_ratio, 6),
            "min_frame_mean": round(float(means_f32.min()), 4),
            "min_frame_p99": round(float(p99_out.min()), 4),
        }
        meta = {
            "impl": "uint8_hist_exact",
            "used_histogram": True,
            "n_frames": T,
            "fallback_mean_frames": len(fb_mean),
            "fallback_p99_frames": len(fb_p99),
            "fallback_reason": None,
        }
        if stats is not None:
            stats["invocations"] += 1
            stats["histogram_calls"] += 1
            stats["fallback_mean_frames_total"] += len(fb_mean)
            stats["fallback_p99_frames_total"] += len(fb_p99)
        return res, meta
    except Exception:
        if stats is not None:
            stats["failed"] += 1
        raise


def validate_video_audit_policy_gate(
    expected_impl: Any,
    rank0_stats: Any,
    *,
    expected_executed: int,
) -> dict[str, Any]:
    """Fail-closed validation of rank-0 video audit implementation & raw stats completeness."""
    reasons: list[str] = []
    try:
        exp_impl = parse_video_audit_impl_flag(expected_impl)
    except ValueError as exc:
        return {"passed": False, "status": "HARD_FAIL_VIDEO_AUDIT_POLICY", "reasons": [str(exc)]}
    if not _is_strict_nonneg_int(expected_executed):
        return {
            "passed": False,
            "status": "HARD_FAIL_VIDEO_AUDIT_POLICY",
            "reasons": [f"expected_executed invalid: {expected_executed!r}"],
        }
    if not isinstance(rank0_stats, dict):
        return {
            "passed": False,
            "status": "HARD_FAIL_VIDEO_AUDIT_POLICY",
            "reasons": [f"rank0_stats must be dict, got {type(rank0_stats).__name__}"],
        }
    got_impl = rank0_stats.get("impl")
    if got_impl != exp_impl:
        reasons.append(f"impl mismatch: got {got_impl!r} != expected {exp_impl!r}")
    for k in (
        "invocations",
        "failed",
        "histogram_calls",
        "full_legacy_calls",
        "fallback_mean_frames_total",
        "fallback_p99_frames_total",
    ):
        if not _is_strict_nonneg_int(rank0_stats.get(k)):
            reasons.append(f"{k} invalid: {rank0_stats.get(k)!r}")
    fb_reasons = rank0_stats.get("fallback_reasons")
    if not isinstance(fb_reasons, list) or any(not isinstance(x, str) for x in fb_reasons):
        reasons.append(f"fallback_reasons must be list[str], got {fb_reasons!r}")
    if not reasons:
        if rank0_stats["failed"] != 0:
            reasons.append(f"failed={rank0_stats['failed']} != 0")
        if rank0_stats["invocations"] != expected_executed:
            reasons.append(f"invocations={rank0_stats['invocations']} != expected_executed={expected_executed}")
        if exp_impl == "legacy_float32":
            if rank0_stats["histogram_calls"] != 0 or rank0_stats["full_legacy_calls"] != expected_executed:
                reasons.append(
                    f"legacy_float32 call split mismatch: hist={rank0_stats['histogram_calls']}, legacy={rank0_stats['full_legacy_calls']}"
                )
        else:
            if rank0_stats["histogram_calls"] + rank0_stats["full_legacy_calls"] != expected_executed:
                reasons.append(
                    f"uint8_hist_exact call conservation mismatch: hist+legacy != {expected_executed}"
                )
    return {
        "passed": len(reasons) == 0,
        "status": "OK" if len(reasons) == 0 else "HARD_FAIL_VIDEO_AUDIT_POLICY",
        "expected_impl": exp_impl,
        "expected_executed": expected_executed,
        "rank0_stats": rank0_stats,
        "reasons": reasons,
    }
