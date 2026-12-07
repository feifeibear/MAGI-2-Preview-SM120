#!/usr/bin/env python3
"""Minimal v2.6.1 QKV exchange flag parser, call-context branch probe, and strict 8-rank gate.

Fixes over v2.6:
  1. Hardcodes frozen SM120 source SHAs and allowed runtime module paths (never read from ENV);
     strictly validates nested module dicts, non-empty allowed file paths, and 64-lowercase-hex SHAs.
     Malformed/non-dict nested structures always return structured passed=False / status="FAILED".
  2. Tracks 3-tensor QKV calls inside batch_scatter_head_gather_seqlen by call context:
       - qkv_3tensor_attempted
       - qkv_3tensor_fused_ok       (returned cleanly after exchange_qkv succeeded inside the call)
       - qkv_3tensor_legacy_fp8_ok  (returned cleanly after fp8_all_to_all succeeded inside the call)
       - qkv_3tensor_non_compact_ok (returned cleanly without exchange_qkv or fp8_all_to_all)
       - qkv_3tensor_failed         (call or inner exchange raised an exception; never credited to *_ok)
     Tracks non-3-tensor batch calls, single-tensor output FP8 calls (outside batch_scatter_head_gather_seqlen),
     and stray exchange_qkv calls (outside 3-tensor QKV batch context) separately so unrelated calls can
     neither mask a fallback nor trigger false failures when global FP8 > 0.
  3. Under flag=1 (Arm B), enforces 100% fused coverage of target 3-tensor QKV calls
     (qkv_3tensor_fused_ok == qkv_3tensor_attempted > 0, zero legacy fallback, zero failed, zero stray);
     under flag=0 (Arm A), enforces 100% legacy compact FP8 coverage
     (qkv_3tensor_legacy_fp8_ok == qkv_3tensor_attempted > 0, zero fused, zero failed, zero stray).
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import re
import threading
from pathlib import Path
from typing import Any

# Hardcoded frozen SM120@f9643754 runtime source identity (NEVER overridden by ENV in production).
FROZEN_A2A_SHA256 = "0577bdb3949f12eb40b82cf4518487c5879541e5b771251b327e48ce5a10bb2c"
FROZEN_EXCH_SHA256 = "3adf34111f7692fa7b7aa9b2479f08aa09dcb9f8dee2ccd10c38544f72da9485"
ALLOWED_A2A_FILES: frozenset[str] = frozenset(
    {
        str(Path(__file__).resolve().parents[2] / "inference" / "infra" / "parallelism" / "all_to_all_primitive.py"),
    }
)
ALLOWED_EXCH_FILES: frozenset[str] = frozenset(
    {
        str(Path(__file__).resolve().parents[2] / "inference" / "infra" / "parallelism" / "sm120_exchange.py"),
    }
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_fuse_qkv_exchange_flag(raw: str | None) -> bool:
    """Strict 0/1 parser for MAGI2_SM120_FUSE_QKV_EXCHANGE (None -> False)."""
    if raw is None:
        return False
    if raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"MAGI2_SM120_FUSE_QKV_EXCHANGE must be strictly '0' or '1' when set (got {raw!r})"
    )


def _sha256_file_safe(path_str: str | None) -> str:
    if not path_str:
        return "MISSING"
    p = Path(path_str).resolve()
    if not p.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class QkvExchangeBranchProbe:
    """In-place call-context branch counter for 3-tensor QKV exchange vs single-tensor output FP8."""

    def __init__(self, a2a_mod: Any, exch_mod: Any) -> None:
        self._a2a_mod = a2a_mod
        self._exch_mod = exch_mod
        self._tls = threading.local()
        self.counts: dict[str, int] = {
            "qkv_3tensor_attempted": 0,
            "qkv_3tensor_fused_ok": 0,
            "qkv_3tensor_legacy_fp8_ok": 0,
            "qkv_3tensor_non_compact_ok": 0,
            "qkv_3tensor_failed": 0,
            "non_qkv_batch_calls": 0,
            "single_tensor_fp8_ok": 0,
            "single_tensor_fp8_failed": 0,
            "stray_exchange_qkv_calls": 0,
        }
        a2a_file = getattr(a2a_mod, "__file__", None)
        exch_file = getattr(exch_mod, "__file__", None)
        self.modules: dict[str, dict[str, str]] = {
            "all_to_all_primitive": {
                "file": str(Path(a2a_file).resolve()) if a2a_file else "UNKNOWN",
                "sha256": _sha256_file_safe(a2a_file),
            },
            "sm120_exchange": {
                "file": str(Path(exch_file).resolve()) if exch_file else "UNKNOWN",
                "sha256": _sha256_file_safe(exch_file),
            },
        }
        self._orig_batch = getattr(a2a_mod, "batch_scatter_head_gather_seqlen")
        self._orig_exchange_qkv = getattr(exch_mod, "exchange_qkv")
        self._orig_fp8_a2a = getattr(exch_mod, "fp8_all_to_all")
        self._rebound_callers: list[Any] = []
        self._installed = False

    def _ctx_stack(self) -> list[dict[str, Any]]:
        stk = getattr(self._tls, "stack", None)
        if stk is None:
            stk = []
            self._tls.stack = stk
        return stk

    def install(self) -> "QkvExchangeBranchProbe":
        if self._installed:
            return self
        orig_batch = self._orig_batch
        orig_exch = self._orig_exchange_qkv
        orig_fp8 = self._orig_fp8_a2a
        counts = self.counts
        get_stack = self._ctx_stack

        @functools.wraps(orig_batch)
        def _wrapped_batch(*args: Any, **kwargs: Any) -> Any:
            inputs = args[0] if args else kwargs.get("inputs")
            is_3tensor = isinstance(inputs, (list, tuple)) and len(inputs) == 3
            if is_3tensor:
                counts["qkv_3tensor_attempted"] += 1
            else:
                counts["non_qkv_batch_calls"] += 1
            frame = {"is_3tensor": is_3tensor, "fused_ok": 0, "fp8_ok": 0}
            stk = get_stack()
            stk.append(frame)
            try:
                res = orig_batch(*args, **kwargs)
            except BaseException:
                if is_3tensor:
                    counts["qkv_3tensor_failed"] += 1
                raise
            finally:
                stk.pop()
            if is_3tensor:
                if frame["fused_ok"] > 0 and frame["fp8_ok"] == 0:
                    counts["qkv_3tensor_fused_ok"] += 1
                elif frame["fp8_ok"] > 0 and frame["fused_ok"] == 0:
                    counts["qkv_3tensor_legacy_fp8_ok"] += 1
                elif frame["fused_ok"] == 0 and frame["fp8_ok"] == 0:
                    counts["qkv_3tensor_non_compact_ok"] += 1
                else:
                    # Mixed fused + fp8 inside a single 3-tensor call is abnormal; never credit as clean fused/legacy.
                    counts["qkv_3tensor_failed"] += 1
            return res

        @functools.wraps(orig_exch)
        def _wrapped_exchange_qkv(*args: Any, **kwargs: Any) -> Any:
            stk = get_stack()
            in_qkv = bool(stk and stk[-1]["is_3tensor"])
            res = orig_exch(*args, **kwargs)
            # Only record success AFTER clean return!
            if in_qkv:
                stk[-1]["fused_ok"] += 1
            else:
                counts["stray_exchange_qkv_calls"] += 1
            return res

        @functools.wraps(orig_fp8)
        def _wrapped_fp8_a2a(*args: Any, **kwargs: Any) -> Any:
            stk = get_stack()
            in_batch = bool(stk)
            try:
                res = orig_fp8(*args, **kwargs)
            except BaseException:
                if not in_batch:
                    counts["single_tensor_fp8_failed"] += 1
                raise
            # Only record success AFTER clean return!
            if in_batch:
                stk[-1]["fp8_ok"] += 1
            else:
                counts["single_tensor_fp8_ok"] += 1
            return res

        setattr(self._a2a_mod, "batch_scatter_head_gather_seqlen", _wrapped_batch)
        setattr(self._exch_mod, "exchange_qkv", _wrapped_exchange_qkv)
        setattr(self._exch_mod, "fp8_all_to_all", _wrapped_fp8_a2a)

        # Rebind any already-imported caller modules (e.g. magi2_preview, sm120_ring_attention)
        # that imported batch_scatter_head_gather_seqlen by value prior to probe.install().
        import sys as _sys

        self._rebound_callers = []
        for _mod in list(_sys.modules.values()):
            if _mod is None or _mod is self._a2a_mod:
                continue
            try:
                if getattr(_mod, "batch_scatter_head_gather_seqlen", None) is orig_batch:
                    setattr(_mod, "batch_scatter_head_gather_seqlen", _wrapped_batch)
                    self._rebound_callers.append(_mod)
            except Exception:
                continue
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        setattr(self._a2a_mod, "batch_scatter_head_gather_seqlen", self._orig_batch)
        for _mod in self._rebound_callers:
            try:
                setattr(_mod, "batch_scatter_head_gather_seqlen", self._orig_batch)
            except Exception:
                pass
        self._rebound_callers = []
        setattr(self._exch_mod, "exchange_qkv", self._orig_exchange_qkv)
        setattr(self._exch_mod, "fp8_all_to_all", self._orig_fp8_a2a)
        self._installed = False

    def snapshot(self, rank: int) -> dict[str, Any]:
        return {
            "rank": int(rank),
            "qkv_3tensor_attempted": int(self.counts["qkv_3tensor_attempted"]),
            "qkv_3tensor_fused_ok": int(self.counts["qkv_3tensor_fused_ok"]),
            "qkv_3tensor_legacy_fp8_ok": int(self.counts["qkv_3tensor_legacy_fp8_ok"]),
            "qkv_3tensor_non_compact_ok": int(self.counts["qkv_3tensor_non_compact_ok"]),
            "qkv_3tensor_failed": int(self.counts["qkv_3tensor_failed"]),
            "non_qkv_batch_calls": int(self.counts["non_qkv_batch_calls"]),
            "single_tensor_fp8_ok": int(self.counts["single_tensor_fp8_ok"]),
            "single_tensor_fp8_failed": int(self.counts["single_tensor_fp8_failed"]),
            "stray_exchange_qkv_calls": int(self.counts["stray_exchange_qkv_calls"]),
            "modules": self.modules,
        }


def install_qkv_exchange_branch_probe(
    a2a_mod: Any | None = None,
    exch_mod: Any | None = None,
) -> QkvExchangeBranchProbe:
    """Import real SM120 exchange modules (unless injected in unit tests) and install probe."""
    if a2a_mod is None:
        a2a_mod = importlib.import_module("inference.infra.parallelism.all_to_all_primitive")
    if exch_mod is None:
        exch_mod = importlib.import_module("inference.infra.parallelism.sm120_exchange")
    return QkvExchangeBranchProbe(a2a_mod, exch_mod).install()


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_module_entry(
    mods: Any,
    key: str,
    expected_sha: str,
    allowed_files: frozenset[str],
    rank_tag: Any,
    reasons: list[str],
) -> tuple[str | None, str | None]:
    if not isinstance(mods, dict):
        reasons.append(f"rank_{rank_tag}_modules_not_dict:{type(mods).__name__}")
        return None, None
    entry = mods.get(key)
    if not isinstance(entry, dict):
        reasons.append(f"rank_{rank_tag}_{key}_not_dict:{type(entry).__name__}")
        return None, None
    fpath = entry.get("file")
    sha = entry.get("sha256")
    if not isinstance(fpath, str) or not fpath.strip():
        reasons.append(f"rank_{rank_tag}_{key}_missing_or_empty_file:{fpath!r}")
        fpath = None
    elif fpath not in allowed_files:
        reasons.append(f"rank_{rank_tag}_{key}_disallowed_file:{fpath!r}")
    if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
        reasons.append(f"rank_{rank_tag}_{key}_invalid_hex64_sha:{sha!r}")
        sha = None
    elif sha != expected_sha:
        reasons.append(f"rank_{rank_tag}_{key}_sha_mismatch:{sha}!=expected({expected_sha})")
    return fpath, sha


def validate_qkv_exchange_branch_gate(
    fuse_enabled: bool,
    rank_snapshots: list[dict[str, Any]],
    *,
    expected_world: int = 8,
    executed_requests: int = 4,
    expected_a2a_sha: str = FROZEN_A2A_SHA256,
    expected_exch_sha: str = FROZEN_EXCH_SHA256,
    allowed_a2a_files: frozenset[str] = ALLOWED_A2A_FILES,
    allowed_exch_files: frozenset[str] = ALLOWED_EXCH_FILES,
) -> dict[str, Any]:
    """Strict 8-rank verification of frozen source identity and per-context QKV exchange counts."""
    reasons: list[str] = []
    if not isinstance(rank_snapshots, list) or len(rank_snapshots) != expected_world:
        reasons.append(
            f"rank_snapshots_len_mismatch:{len(rank_snapshots) if isinstance(rank_snapshots, list) else type(rank_snapshots).__name__}!=expected({expected_world})"
        )
        return {
            "passed": False,
            "status": "FAILED",
            "fuse_qkv_exchange": bool(fuse_enabled),
            "executed_requests": int(executed_requests),
            "reasons": reasons,
            "ranks": rank_snapshots,
        }

    seen_ranks: set[int] = set()
    attempted_by_rank: list[int] = []
    fused_by_rank: list[int] = []
    legacy_by_rank: list[int] = []
    non_compact_by_rank: list[int] = []
    failed_by_rank: list[int] = []
    single_fp8_by_rank: list[int] = []
    single_fp8_fail_by_rank: list[int] = []
    stray_by_rank: list[int] = []

    count_keys = (
        "qkv_3tensor_attempted",
        "qkv_3tensor_fused_ok",
        "qkv_3tensor_legacy_fp8_ok",
        "qkv_3tensor_non_compact_ok",
        "qkv_3tensor_failed",
        "non_qkv_batch_calls",
        "single_tensor_fp8_ok",
        "single_tensor_fp8_failed",
        "stray_exchange_qkv_calls",
    )

    for idx, snap in enumerate(rank_snapshots):
        if not isinstance(snap, dict):
            reasons.append(f"rank_entry_{idx}_not_dict:{type(snap).__name__}")
            continue
        r = snap.get("rank")
        if not _is_nonneg_int(r) or r >= expected_world:
            reasons.append(f"rank_entry_{idx}_invalid_rank:{r!r}")
            rank_tag = idx
        else:
            seen_ranks.add(r)
            rank_tag = r

        # 1. Strict frozen source identity check (nested dicts, allowed paths, 64-lower-hex SHAs)
        mods = snap.get("modules")
        if not isinstance(mods, dict):
            reasons.append(f"rank_{rank_tag}_modules_not_dict:{type(mods).__name__}")
        else:
            _validate_module_entry(
                mods, "all_to_all_primitive", expected_a2a_sha, allowed_a2a_files, rank_tag, reasons
            )
            _validate_module_entry(
                mods, "sm120_exchange", expected_exch_sha, allowed_exch_files, rank_tag, reasons
            )

        # 2. Strict non-bool non-negative int checks on all counters
        vals: dict[str, int] = {}
        bad_counts = False
        for ck in count_keys:
            v = snap.get(ck)
            if not _is_nonneg_int(v):
                reasons.append(f"rank_{rank_tag}_malformed_{ck}:{v!r}")
                bad_counts = True
            else:
                vals[ck] = v
        if bad_counts:
            continue

        att = vals["qkv_3tensor_attempted"]
        fus = vals["qkv_3tensor_fused_ok"]
        leg = vals["qkv_3tensor_legacy_fp8_ok"]
        ncm = vals["qkv_3tensor_non_compact_ok"]
        fld = vals["qkv_3tensor_failed"]
        sfp = vals["single_tensor_fp8_ok"]
        sff = vals["single_tensor_fp8_failed"]
        stray = vals["stray_exchange_qkv_calls"]

        attempted_by_rank.append(att)
        fused_by_rank.append(fus)
        legacy_by_rank.append(leg)
        non_compact_by_rank.append(ncm)
        failed_by_rank.append(fld)
        single_fp8_by_rank.append(sfp)
        single_fp8_fail_by_rank.append(sff)
        stray_by_rank.append(stray)

        # Conservation invariant: every attempted 3-tensor QKV call must land in exactly one outcome bucket
        if att != (fus + leg + ncm + fld):
            reasons.append(
                f"rank_{rank_tag}_qkv_3tensor_accounting_mismatch:attempted={att}!=sum({fus}+{leg}+{ncm}+{fld})"
            )
        if fld != 0:
            reasons.append(f"rank_{rank_tag}_qkv_3tensor_failed_nonzero:{fld}")
        if sff != 0:
            reasons.append(f"rank_{rank_tag}_single_tensor_fp8_failed_nonzero:{sff}")
        if stray != 0:
            reasons.append(f"rank_{rank_tag}_stray_exchange_qkv_calls_nonzero:{stray}")

        # 3. Pre-registered target QKV coverage gate
        if executed_requests > 0:
            if att <= 0:
                reasons.append(f"rank_{rank_tag}_qkv_3tensor_attempted_zero_with_executed_{executed_requests}")
            elif fuse_enabled:
                if fus != att:
                    reasons.append(
                        f"rank_{rank_tag}_fuse_enabled_incomplete_coverage:fused_ok={fus}/attempted={att},legacy_fallback={leg},non_compact={ncm}"
                    )
                if leg != 0:
                    reasons.append(f"rank_{rank_tag}_fuse_enabled_unexpected_legacy_fallback:{leg}")
                if ncm != 0:
                    reasons.append(f"rank_{rank_tag}_fuse_enabled_unexpected_non_compact:{ncm}")
            else:
                if fus != 0:
                    reasons.append(f"rank_{rank_tag}_fuse_disabled_unexpected_fused_ok:{fus}")
                if leg != att:
                    reasons.append(
                        f"rank_{rank_tag}_fuse_disabled_incomplete_legacy_coverage:legacy_fp8_ok={leg}/attempted={att},non_compact={ncm}"
                    )
        else:
            if not fuse_enabled and fus != 0:
                reasons.append(f"rank_{rank_tag}_fuse_disabled_unexpected_fused_ok:{fus}")

    if seen_ranks != set(range(expected_world)):
        reasons.append(f"rank_set_mismatch:{sorted(seen_ranks)}!=0..{expected_world - 1}")
    if len(attempted_by_rank) == expected_world and len(set(attempted_by_rank)) > 1:
        reasons.append(f"qkv_3tensor_attempted_skew_across_ranks:{attempted_by_rank}")
    if len(fused_by_rank) == expected_world and len(set(fused_by_rank)) > 1:
        reasons.append(f"qkv_3tensor_fused_ok_skew_across_ranks:{fused_by_rank}")
    if len(legacy_by_rank) == expected_world and len(set(legacy_by_rank)) > 1:
        reasons.append(f"qkv_3tensor_legacy_fp8_ok_skew_across_ranks:{legacy_by_rank}")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "status": "OK" if passed else "FAILED",
        "fuse_qkv_exchange": bool(fuse_enabled),
        "executed_requests": int(executed_requests),
        "expected_sources": {
            "all_to_all_primitive": {
                "sha256": expected_a2a_sha,
                "allowed_files": sorted(allowed_a2a_files),
            },
            "sm120_exchange": {
                "sha256": expected_exch_sha,
                "allowed_files": sorted(allowed_exch_files),
            },
        },
        "qkv_3tensor_attempted_by_rank": attempted_by_rank,
        "qkv_3tensor_fused_ok_by_rank": fused_by_rank,
        "qkv_3tensor_legacy_fp8_ok_by_rank": legacy_by_rank,
        "qkv_3tensor_non_compact_ok_by_rank": non_compact_by_rank,
        "qkv_3tensor_failed_by_rank": failed_by_rank,
        "single_tensor_fp8_ok_by_rank": single_fp8_by_rank,
        "single_tensor_fp8_failed_by_rank": single_fp8_fail_by_rank,
        "stray_exchange_qkv_calls_by_rank": stray_by_rank,
        "reasons": reasons,
        "ranks": rank_snapshots,
    }
