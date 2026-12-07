#!/usr/bin/env python3
"""Minimal v2.8 pre-text-encode GC + empty_cache policy, host-call timer, and strict 8-rank gate.

Scoped strictly to the two pre-text-encode calls inside encode_text_live()
(originally run_m1_realtime_bench.py L475 gc.collect() and L476 torch.cuda.empty_cache()):
  - MAGI2_PRE_TEXT_ENC_GC: default enabled ("1" or unset -> True); strictly accepts only "0" or "1".
    NEVER calls gc.disable() or modifies Python automatic cyclic GC or any other GC/EC call site.
  - MAGI2_PRE_TEXT_ENC_EMPTY_CACHE: default enabled ("1" or unset -> True); strictly accepts only "0" or "1".
  - Strict raw stats validation BEFORE update (no default-0 fabrication, no int() truncation/coercion).
  - Snapshot preserves raw values verbatim without int() coercion or default key fabrication, so any
    malformed/missing/bool/float value passes through unchanged and fails closed at the gate.
  - Handles huge integer OverflowError in duration float conversion as structured FAILED.
  - Enforces strict types on gate parameters (enabled_ec: bool; enabled_gc: bool;
    expected_world: non-bool int >= 1; executed_requests: non-bool int >= 0).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

REQUIRED_COUNT_KEYS = (
    "gc_calls",
    "gc_failed",
    "empty_cache_calls",
    "empty_cache_failed",
)
REQUIRED_LIST_KEYS = (
    "gc_host_call_s",
    "empty_cache_host_call_s",
)
REQUIRED_ALL_KEYS = REQUIRED_COUNT_KEYS + REQUIRED_LIST_KEYS


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def parse_pre_text_enc_empty_cache_flag(raw: str | None) -> bool:
    """Strict 0/1 parser for MAGI2_PRE_TEXT_ENC_EMPTY_CACHE (None -> True, preserving default=1)."""
    if raw is None:
        return True
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise ValueError(
        f"MAGI2_PRE_TEXT_ENC_EMPTY_CACHE must be strictly '0' or '1' when set (got {raw!r})"
    )


def parse_pre_text_enc_gc_flag(raw: str | None) -> bool:
    """Strict 0/1 parser for MAGI2_PRE_TEXT_ENC_GC (None -> True, preserving default=1)."""
    if raw is None:
        return True
    if raw == "1":
        return True
    if raw == "0":
        return False
    raise ValueError(
        f"MAGI2_PRE_TEXT_ENC_GC must be strictly '0' or '1' when set (got {raw!r})"
    )


def make_pre_ec_stats() -> dict[str, Any]:
    return {
        "gc_calls": 0,
        "gc_failed": 0,
        "gc_host_call_s": [],
        "empty_cache_calls": 0,
        "empty_cache_failed": 0,
        "empty_cache_host_call_s": [],
    }


def _validate_raw_stats_before_update(stats: Any) -> None:
    """Fail closed before mutating stats or invoking callbacks; never fabricate 0 or coerce."""
    if not isinstance(stats, dict):
        raise ValueError(f"pre_ec_stats must be dict (got {type(stats).__name__})")
    for k in REQUIRED_COUNT_KEYS:
        if k not in stats:
            raise ValueError(f"pre_ec_stats missing required key: {k}")
        if not _is_nonneg_int(stats[k]):
            raise ValueError(f"pre_ec_stats[{k!r}] must be non-bool non-negative int (got {stats[k]!r})")
    for k in REQUIRED_LIST_KEYS:
        if k not in stats:
            raise ValueError(f"pre_ec_stats missing required key: {k}")
        if not isinstance(stats[k], list):
            raise ValueError(f"pre_ec_stats[{k!r}] must be list (got {type(stats[k]).__name__})")


def run_pre_text_enc_gc_and_optional_empty_cache(
    enabled: bool,
    gc_fn: Callable[[], Any],
    empty_cache_fn: Callable[[], Any],
    stats: dict[str, Any],
    *,
    enabled_gc: bool = True,
) -> None:
    """Optionally run explicit gc.collect() (if enabled_gc), then optionally empty_cache() (if enabled)."""
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be strictly bool (got {type(enabled).__name__}: {enabled!r})")
    if not isinstance(enabled_gc, bool):
        raise TypeError(f"enabled_gc must be strictly bool (got {type(enabled_gc).__name__}: {enabled_gc!r})")
    _validate_raw_stats_before_update(stats)

    if enabled_gc:
        t0 = time.perf_counter()
        try:
            gc_fn()
        except BaseException:
            stats["gc_failed"] = stats["gc_failed"] + 1
            raise
        dt_gc = time.perf_counter() - t0
        stats["gc_calls"] = stats["gc_calls"] + 1
        stats["gc_host_call_s"].append(round(float(dt_gc), 6))

    if enabled:
        t1 = time.perf_counter()
        try:
            empty_cache_fn()
        except BaseException:
            stats["empty_cache_failed"] = stats["empty_cache_failed"] + 1
            raise
        dt_ec = time.perf_counter() - t1
        stats["empty_cache_calls"] = stats["empty_cache_calls"] + 1
        stats["empty_cache_host_call_s"].append(round(float(dt_ec), 6))


def snapshot_pre_ec_stats(rank: Any, stats: Any) -> Any:
    """Preserve raw rank and stats verbatim (no int() coercion, no missing-key default fabrication)."""
    if not isinstance(stats, dict):
        return stats
    out: dict[str, Any] = {"rank": rank}
    for k in REQUIRED_COUNT_KEYS:
        if k in stats:
            out[k] = stats[k]
    for k in REQUIRED_LIST_KEYS:
        if k in stats:
            val = stats[k]
            out[k] = list(val) if isinstance(val, list) else val
    return out


def _is_valid_nonneg_float_list(vals: Any, expected_len: int) -> bool:
    if not isinstance(vals, list) or len(vals) != expected_len:
        return False
    for x in vals:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return False
        try:
            fx = float(x)
        except (OverflowError, ValueError, TypeError):
            return False
        if not math.isfinite(fx) or fx < 0.0:
            return False
    return True


def validate_pre_text_enc_ec_gate(
    enabled: Any,
    rank_snapshots: Any,
    *,
    enabled_gc: Any = True,
    expected_world: Any = 8,
    executed_requests: Any = 4,
) -> dict[str, Any]:
    """Strict 8-rank verification of pre-text-encode GC + empty_cache policy."""
    reasons: list[str] = []

    if not isinstance(enabled, bool):
        reasons.append(f"invalid_enabled_param:{type(enabled).__name__}:{enabled!r}")
    if not isinstance(enabled_gc, bool):
        reasons.append(f"invalid_enabled_gc_param:{type(enabled_gc).__name__}:{enabled_gc!r}")
    if not (_is_nonneg_int(expected_world) and expected_world >= 1):
        reasons.append(f"invalid_expected_world_param:{type(expected_world).__name__}:{expected_world!r}")
    if not _is_nonneg_int(executed_requests):
        reasons.append(f"invalid_executed_requests_param:{type(executed_requests).__name__}:{executed_requests!r}")

    if reasons:
        return {
            "passed": False,
            "status": "FAILED",
            "pre_text_enc_gc": enabled_gc,
            "pre_text_enc_empty_cache": enabled,
            "executed_requests": executed_requests,
            "timing_scope_note": "host_call_wall_time_only_not_gpu_exclusive",
            "reasons": reasons,
            "ranks": rank_snapshots,
        }

    if not isinstance(rank_snapshots, list) or len(rank_snapshots) != expected_world:
        reasons.append(
            f"rank_snapshots_len_mismatch:{len(rank_snapshots) if isinstance(rank_snapshots, list) else type(rank_snapshots).__name__}!=expected({expected_world})"
        )
        return {
            "passed": False,
            "status": "FAILED",
            "pre_text_enc_gc": enabled_gc,
            "pre_text_enc_empty_cache": enabled,
            "executed_requests": executed_requests,
            "timing_scope_note": "host_call_wall_time_only_not_gpu_exclusive",
            "reasons": reasons,
            "ranks": rank_snapshots,
        }

    want_gc = executed_requests if enabled_gc else 0
    want_ec = executed_requests if enabled else 0
    seen_ranks: set[int] = set()
    gc_by_rank: list[int] = []
    ec_by_rank: list[int] = []
    ec_host_s_by_rank: list[list[float]] = []
    gc_host_s_by_rank: list[list[float]] = []

    for idx, snap in enumerate(rank_snapshots):
        if not isinstance(snap, dict):
            reasons.append(f"rank_entry_{idx}_not_dict:{type(snap).__name__}")
            continue
        if "rank" not in snap:
            reasons.append(f"rank_entry_{idx}_missing_rank")
            rtag: Any = idx
        else:
            r = snap["rank"]
            if not _is_nonneg_int(r) or r >= expected_world:
                reasons.append(f"rank_entry_{idx}_invalid_rank:{r!r}")
                rtag = idx
            else:
                seen_ranks.add(r)
                rtag = r

        missing = [k for k in REQUIRED_ALL_KEYS if k not in snap]
        if missing:
            reasons.append(f"rank_{rtag}_missing_keys:{','.join(missing)}")
            continue

        gc_c = snap["gc_calls"]
        gc_f = snap["gc_failed"]
        ec_c = snap["empty_cache_calls"]
        ec_f = snap["empty_cache_failed"]
        if not (_is_nonneg_int(gc_c) and _is_nonneg_int(gc_f) and _is_nonneg_int(ec_c) and _is_nonneg_int(ec_f)):
            reasons.append(
                f"rank_{rtag}_malformed_counts:gc={gc_c!r},gc_f={gc_f!r},ec={ec_c!r},ec_f={ec_f!r}"
            )
            continue

        gc_by_rank.append(gc_c)
        ec_by_rank.append(ec_c)

        if gc_f != 0:
            reasons.append(f"rank_{rtag}_gc_failed_nonzero:{gc_f}")
        if ec_f != 0:
            reasons.append(f"rank_{rtag}_empty_cache_failed_nonzero:{ec_f}")
        if gc_c != want_gc:
            reasons.append(f"rank_{rtag}_gc_calls_mismatch:{gc_c}!=expected({want_gc})")
        if ec_c != want_ec:
            reasons.append(f"rank_{rtag}_empty_cache_calls_mismatch:{ec_c}!=expected({want_ec})")

        gc_s = snap["gc_host_call_s"]
        ec_s = snap["empty_cache_host_call_s"]
        if not _is_valid_nonneg_float_list(gc_s, gc_c):
            reasons.append(f"rank_{rtag}_invalid_gc_host_call_s")
        else:
            gc_host_s_by_rank.append([float(x) for x in gc_s])
        if not _is_valid_nonneg_float_list(ec_s, ec_c):
            reasons.append(f"rank_{rtag}_invalid_empty_cache_host_call_s")
        else:
            ec_host_s_by_rank.append([float(x) for x in ec_s])

    if seen_ranks != set(range(expected_world)):
        reasons.append(f"rank_set_mismatch:{sorted(seen_ranks)}!=0..{expected_world - 1}")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "status": "OK" if passed else "FAILED",
        "pre_text_enc_gc": enabled_gc,
        "pre_text_enc_empty_cache": enabled,
        "executed_requests": executed_requests,
        "timing_scope_note": "host_call_wall_time_only_not_gpu_exclusive",
        "gc_calls_by_rank": gc_by_rank,
        "empty_cache_calls_by_rank": ec_by_rank,
        "gc_host_call_s_by_rank": gc_host_s_by_rank,
        "empty_cache_host_call_s_by_rank": ec_host_s_by_rank,
        "reasons": reasons,
        "ranks": rank_snapshots,
    }
