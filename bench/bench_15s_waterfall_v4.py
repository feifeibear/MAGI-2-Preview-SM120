"""Audit-Grade Single-Path Wall-Clock & Frozen-Spec Media Gate v4 (with Real PyAV Schema Adapter)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import numpy as np
import torch

NATIVE_FPS = 12.5
VIDEO_FRAME_MS = 1000.0 / NATIVE_FPS           # 80.00 ms
AAC_FRAME_MS = (1024.0 / 44100.0) * 1000.0     # 23.22 ms
CODEC_PADDING_BUDGET_MS = VIDEO_FRAME_MS + AAC_FRAME_MS  # 103.22 ms


@dataclass(frozen=True)
class ExpectedMediaSpec:
    spec_id: str
    expected_frames: int
    expected_width: int
    expected_height: int
    expected_fps: float
    expected_video_dur_s: float
    expected_audio_dur_s: float
    expected_audio_sr: int = 44100
    expected_audio_channels: int = 2
    codec_padding_budget_ms: float = CODEC_PADDING_BUDGET_MS


SPEC_Q3_448x256_10S = ExpectedMediaSpec(
    spec_id="448x256_10s_125f_12.5fps",
    expected_frames=125,
    expected_width=448,
    expected_height=256,
    expected_fps=12.5,
    expected_video_dur_s=10.00,
    expected_audio_dur_s=10.00,
    expected_audio_sr=44100,
    expected_audio_channels=2,
)

SPEC_540P_15S = ExpectedMediaSpec(
    spec_id="896x512_15s_189f_12.5fps",
    expected_frames=189,
    expected_width=896,
    expected_height=512,
    expected_fps=12.5,
    expected_video_dur_s=15.12,
    expected_audio_dur_s=15.00,
    expected_audio_sr=44100,
    expected_audio_channels=2,
)


def adapt_pyav_probe_to_spec_schema(raw_probe: dict[str, Any]) -> dict[str, Any]:
    """Adapt exact `bench_15s_waterfall_v2.probe_mp4_streams_pyav` output keys to canonical spec schema.
    Real PyAV probe returns: video_nb_frames, video_width, video_height, video_avg_fps,
    video_stream_dur_s, audio_sample_rate, audio_channels, audio_stream_dur_s.
    """
    return {
        "video_frames": raw_probe.get("video_nb_frames", raw_probe.get("video_frames")),
        "width": raw_probe.get("video_width", raw_probe.get("width")),
        "height": raw_probe.get("video_height", raw_probe.get("height")),
        "video_fps": raw_probe.get("video_avg_fps", raw_probe.get("video_fps")),
        "video_stream_dur_s": raw_probe.get("video_stream_dur_s"),
        "audio_stream_dur_s": raw_probe.get("audio_stream_dur_s"),
        "audio_sr": raw_probe.get("audio_sample_rate", raw_probe.get("audio_sr")),
        "audio_channels": raw_probe.get("audio_channels"),
    }


def stats_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None, "min_ms": None, "max_ms": None, "runs_ms": []}
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "runs_ms": [round(float(x), 2) for x in vals],
    }


def tensor_finite_stat(t: torch.Tensor) -> dict[str, Any]:
    tf = t.detach().float()
    nan_c = int(torch.isnan(tf).sum().item())
    inf_c = int(torch.isinf(tf).sum().item())
    is_fin = (nan_c == 0 and inf_c == 0)
    fin = tf[torch.isfinite(tf)]
    amax = round(float(fin.abs().max().item()), 4) if fin.numel() > 0 else None
    return {"finite": is_fin, "nan_count": nan_c, "inf_count": inf_c, "finite_absmax": amax}


def aggregate_all_rank_finite(rank_stats: list[dict[str, Any]]) -> dict[str, Any]:
    bad_ranks = [i for i, st in enumerate(rank_stats) if not st.get("finite", False)]
    return {
        "finite": len(bad_ranks) == 0,
        "bad_ranks": bad_ranks,
        "nan_count_total": sum(int(st.get("nan_count", 0)) for st in rank_stats),
        "inf_count_total": sum(int(st.get("inf_count", 0)) for st in rank_stats),
        "per_rank": rank_stats,
    }


def evaluate_stream_spec_v4(
    decoded_frames: int,
    raw_stream_probe: dict[str, Any],
    spec: ExpectedMediaSpec,
) -> dict[str, Any]:
    stream_probe = adapt_pyav_probe_to_spec_schema(raw_stream_probe)
    reasons: list[str] = []
    if decoded_frames != spec.expected_frames:
        reasons.append(f"decoded_frames={decoded_frames}!=expected({spec.expected_frames})")

    c_frames = stream_probe.get("video_frames")
    if c_frames != spec.expected_frames:
        reasons.append(f"container_frames={c_frames}!=expected({spec.expected_frames})")

    w, h = stream_probe.get("width"), stream_probe.get("height")
    if w != spec.expected_width or h != spec.expected_height:
        reasons.append(f"resolution={w}x{h}!=expected({spec.expected_width}x{spec.expected_height})")

    fps = stream_probe.get("video_fps")
    if fps is None or abs(float(fps) - spec.expected_fps) > 1e-3:
        reasons.append(f"video_fps={fps}!=expected({spec.expected_fps})")

    vdur = stream_probe.get("video_stream_dur_s")
    adur = stream_probe.get("audio_stream_dur_s")
    v_err_ms = None if vdur is None else round(abs(float(vdur) - spec.expected_video_dur_s) * 1000.0, 2)
    a_err_ms = None if adur is None else round(abs(float(adur) - spec.expected_audio_dur_s) * 1000.0, 2)
    if v_err_ms is None or v_err_ms > spec.codec_padding_budget_ms:
        reasons.append(f"video_dur_err_ms={v_err_ms}>budget({spec.codec_padding_budget_ms:.2f})")
    if a_err_ms is None or a_err_ms > spec.codec_padding_budget_ms:
        reasons.append(f"audio_dur_err_ms={a_err_ms}>budget({spec.codec_padding_budget_ms:.2f})")

    asr = stream_probe.get("audio_sr")
    ach = stream_probe.get("audio_channels")
    if asr != spec.expected_audio_sr:
        reasons.append(f"audio_sr={asr}!=expected({spec.expected_audio_sr})")
    if ach != spec.expected_audio_channels:
        reasons.append(f"audio_channels={ach}!=expected({spec.expected_audio_channels})")

    tail_diff_ms = None if (vdur is None or adur is None) else round(abs(float(vdur) - float(adur)) * 1000.0, 2)
    return {
        "spec_pass": len(reasons) == 0,
        "spec_fail_reasons": reasons,
        "expected_spec": asdict(spec),
        "adapted_probe": stream_probe,
        "decoded_frames": decoded_frames,
        "video_dur_err_ms": v_err_ms,
        "audio_dur_err_ms": a_err_ms,
        "actual_tail_diff_ms": tail_diff_ms,
        "perceptual_av_sync_checked": False,
        "note": "Frozen-spec container/frame/duration gate only; NOT perceptual lip-sync.",
    }


def evaluate_redlines_v4(
    frames_uint8: np.ndarray,
    audio_np: np.ndarray,
    all_rank_finite: dict[str, dict[str, Any]],
    mp4_exists: bool,
    raw_stream_probe: dict[str, Any],
    spec: ExpectedMediaSpec,
) -> dict[str, Any]:
    hard_fail_reasons: list[str] = []
    ordinary_fail_reasons: list[str] = []

    for stage_k, st in all_rank_finite.items():
        if not st.get("finite", False):
            hard_fail_reasons.append(
                f"non_finite:{stage_k}(bad_ranks={st.get('bad_ranks')},nan={st.get('nan_count_total')},inf={st.get('inf_count_total')})"
            )

    if not mp4_exists:
        hard_fail_reasons.append("mp4_missing_or_empty")

    spec_check = evaluate_stream_spec_v4(int(frames_uint8.shape[0]), raw_stream_probe, spec)
    if not spec_check["spec_pass"]:
        hard_fail_reasons.extend(f"spec:{r}" for r in spec_check["spec_fail_reasons"])

    aud_f64 = audio_np.astype(np.float64)
    aud_all_finite = bool(np.isfinite(aud_f64).all())
    if not aud_all_finite:
        hard_fail_reasons.append("audio_non_finite")

    luma = frames_uint8.astype(np.float32).mean(axis=(1, 2, 3))
    black_ratio = float(np.mean(luma < 5.0))
    diffs = np.abs(np.diff(frames_uint8.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))
    med_diff = float(np.median(diffs)) if len(diffs) else 0.0
    flash_ratio = float(np.mean(diffs > max(3.0 * med_diff + 25.0, 45.0))) if len(diffs) else 0.0

    rms = float(np.sqrt(np.mean(np.square(aud_f64)))) if aud_all_finite else None
    clip_ratio = float(np.mean(np.abs(aud_f64) >= 0.999)) if aud_all_finite else None
    silent = (not aud_all_finite) or (rms is None) or (rms < 1e-4)

    if black_ratio > 0.05:
        ordinary_fail_reasons.append(f"black_frame_ratio={black_ratio:.4f}>0.05")
    if flash_ratio > 0.05:
        ordinary_fail_reasons.append(f"flash_frame_ratio={flash_ratio:.4f}>0.05")
    if aud_all_finite and silent:
        ordinary_fail_reasons.append(f"audio_silent(rms={rms})")
    if clip_ratio is not None and clip_ratio > 0.01:
        ordinary_fail_reasons.append(f"audio_clipping_ratio={clip_ratio:.4f}>0.01")

    all_reasons = hard_fail_reasons + ordinary_fail_reasons
    return {
        "qualified": len(all_reasons) == 0,
        "hard_fail": len(hard_fail_reasons) > 0,
        "hard_fail_reasons": hard_fail_reasons,
        "ordinary_fail_reasons": ordinary_fail_reasons,
        "fail_reasons": all_reasons,
        "black_frame_ratio": round(black_ratio, 4),
        "flash_frame_ratio": round(flash_ratio, 4),
        "audio_all_finite": aud_all_finite,
        "audio_rms": round(rms, 6) if rms is not None else None,
        "audio_silent": silent,
        "audio_clipping_ratio": round(clip_ratio, 6) if clip_ratio is not None else None,
        "stream_spec": spec_check,
    }


def summarize_attempts_v4(cold_attempt: dict[str, Any] | None, warm_attempts: list[dict[str, Any]]) -> dict[str, Any]:
    executed = [a for a in warm_attempts if a["status"] != "not_run"]
    not_run = [a for a in warm_attempts if a["status"] == "not_run"]
    prog_fails = [a for a in executed if a["status"] == "program_error"]
    hard_fails = [a for a in executed if a["status"] == "hard_fail"]
    completed = [a for a in executed if a["status"] == "completed"]
    qual_pass = [a for a in completed if a.get("redlines", {}).get("qualified") is True]
    qual_fails = [a for a in completed if a.get("redlines", {}).get("qualified") is not True]

    all_warm_timed = [a["e2e_wall_clock_ms"] for a in executed if a.get("e2e_wall_clock_ms") is not None]
    qual_warm_timed = [a["e2e_wall_clock_ms"] for a in qual_pass if a.get("e2e_wall_clock_ms") is not None]
    return {
        "cold_attempt": cold_attempt,
        "warm_attempts": warm_attempts,
        "counts": {
            "expected_cases": len(warm_attempts),
            "warm_attempts_executed": len(executed),
            "warm_not_run": len(not_run),
            "warm_program_failures": len(prog_fails),
            "warm_pre_decode_hard_failures": len(hard_fails),
            "warm_quality_failures": len(qual_fails),
            "warm_qualified": len(qual_pass),
            "warm_total_failures": len(prog_fails) + len(hard_fails) + len(qual_fails),
        },
        "all_warm_attempts_wall_ms": stats_summary(all_warm_timed),
        "all_warm_attempts_missing_time_count": len(executed) - len(all_warm_timed),
        "qualified_only_warm_wall_ms": stats_summary(qual_warm_timed),
    }
