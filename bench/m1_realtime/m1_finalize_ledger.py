#!/usr/bin/env python3
"""Resilient host-side CPU ledger finalizer for Milestone-1 runs (v2.9.1).

v2.9.1 guarantees:
  - Locks authoritative STAB-25 mode/denominator (planned=25, run_kind=m1_stab_540p_25req) and run_id
    from host_intent FIRST (before inspecting plan), forbidding cross-mode escape or denominator downgrade
    even when plan is valid JSON with a short schedule (4/8) or host_intent itself has inconsistent fields.
  - Enforces strict per-executed-record checks in m1_stab_540p_25req: exact strict int forward_count==8,
    profile_invocations==0, text_enc_invocations==1 (NO sum-200 loophole, NO int() coercion), valid
    total_wall_s_raw (NO display fallback), and exact run_id agreement across host_intent / plan / m1_summary.
  - Verifies runner-emitted m1_summary.json post-loop gates (aborted is False, final_allocator_gate,
    pre_text_enc_empty_cache_gate, qkv_exchange_branch_gate, post_text_enc_empty_cache_calls_by_rank, and
    host_intent flag agreement) BEFORE setting finalized_status or writing m1_finalized_summary.json,
    rejecting contradictions even if container_run_rc==0.
    (Note: finalizer verifies runner-emitted m1_summary.json gate records & host_intent consistency; it
    does NOT perform independent GPU replay of allocator/GC/QKV counters.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_e2e_spec as spec
from m1_e2e_spec import SUBTIMER_PARENT_CHILD_TOL_S, _parse_finite_float
from m1_video_audit_fast import validate_video_audit_policy_gate

STAB25_KIND = "m1_stab_540p_25req"
STAB25_PLANNED = 25


def _load_json_safe(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None or not path.exists():
        return None, "missing"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"corrupt_json:{type(exc).__name__}:{exc}"
    if not isinstance(obj, dict):
        return None, f"non_dict_root:{type(obj).__name__}"
    return obj, None


def _collect_rank_errors(run_dir: Path) -> list[dict[str, Any]]:
    errs: list[dict[str, Any]] = []
    if not run_dir.is_dir():
        return errs
    for p in sorted(run_dir.glob("m1_rank*_error.json")):
        obj, err = _load_json_safe(p)
        if obj is not None:
            errs.append(obj)
        else:
            errs.append({"file": p.name, "parse_error": err})
    return errs


def _validate_plan_schema(plan: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    sched = plan.get("schedule")
    if not isinstance(sched, list) or not sched:
        return None, "missing_or_empty_schedule"
    for i, item in enumerate(sched):
        if not isinstance(item, dict):
            return None, f"schedule[{i}]_not_dict"
        for req_key in ("req_idx", "req_id", "resolution", "phase"):
            if req_key not in item:
                return None, f"schedule[{i}]_missing_{req_key}"
    return sched, None


def _resolve_expected_world(intent: dict[str, Any] | None, *, default_world: int = 8) -> tuple[int, list[str]]:
    errs: list[str] = []
    if intent is None:
        return default_world, errs
    worlds: list[tuple[str, int]] = []
    for k in ("gpu_ids", "expected_uuids"):
        if k in intent and intent[k] is not None:
            raw = intent[k]
            if not isinstance(raw, str) or not raw.strip():
                errs.append(f"host_intent.{k} invalid: {raw!r}")
                continue
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if not parts:
                errs.append(f"host_intent.{k} empty after split")
                continue
            worlds.append((k, len(parts)))
    if not worlds:
        return default_world, errs
    first_w = worlds[0][1]
    for k, w in worlds[1:]:
        if w != first_w:
            errs.append(f"host_intent world mismatch: {worlds[0][0]}={first_w} != {k}={w}")
    if first_w != default_world:
        errs.append(f"host_intent world={first_w} != expected STAB-25 world={default_world}")
    return default_world, errs


def _verify_run_summary_post_gates(
    run_summary: dict[str, Any] | None,
    run_sum_err: str | None,
    *,
    is_stab25: bool,
    expected_run_id: str | None,
    expected_run_kind: str,
    expected_candidate_id: str | None,
    intent: dict[str, Any] | None,
    plan: dict[str, Any] | None = None,
    final_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify runner-emitted m1_summary.json post-loop gate records, topology (world/cp/ep), nested policies, 8-rank cardinality, & host_intent consistency."""
    errors: list[str] = []
    if run_summary is None:
        if is_stab25:
            errors.append(f"m1_summary.json mandatory for {STAB25_KIND} but unusable ({run_sum_err})")
        return {
            "checked": is_stab25,
            "m1_summary_loaded": False,
            "m1_summary_error": run_sum_err,
            "passed": not errors,
            "errors": errors,
            "verification_scope": "runner_emitted_m1_summary_consistency_only_not_independent_gpu_replay",
        }

    expected_world = 8
    if is_stab25:
        if intent is None or "gpu_ids" not in intent:
            errors.append("host_intent missing mandatory gpu_ids for STAB-25 world verification")
        expected_world, w_errs = _resolve_expected_world(intent, default_world=8)
        errors.extend(w_errs)

    if expected_run_id and run_summary.get("run_id") != expected_run_id:
        errors.append(f"m1_summary.run_id={run_summary.get('run_id')!r} != expected {expected_run_id!r}")
    if is_stab25 and run_summary.get("run_kind") != expected_run_kind:
        errors.append(f"m1_summary.run_kind={run_summary.get('run_kind')!r} != expected {expected_run_kind!r}")

    ab = run_summary.get("aborted")
    if type(ab) is not bool:
        errors.append(f"m1_summary.aborted must be strict bool (got {ab!r})")
    elif ab is True:
        errors.append(f"m1_summary.aborted=True (abort_reason={run_summary.get('abort_reason')!r})")

    mandatory_gates = ("final_allocator_gate", "pre_text_enc_empty_cache_gate", "qkv_exchange_branch_gate")
    for gkey in mandatory_gates:
        g = run_summary.get(gkey)
        if g is None:
            if is_stab25:
                errors.append(f"m1_summary missing mandatory gate {gkey!r}")
            continue
        if not isinstance(g, dict):
            errors.append(f"m1_summary[{gkey!r}] must be dict (got {type(g).__name__})")
            continue
        gp = g.get("passed")
        gs = g.get("status")
        if type(gp) is not bool or gp is not True:
            errors.append(f"m1_summary[{gkey!r}].passed={gp!r} (reasons={g.get('reasons')!r})")
        if gs != "OK":
            errors.append(f"m1_summary[{gkey!r}].status={gs!r} != 'OK'")

    if is_stab25:
        # Candidate & mandatory actual_topology check (NEVER skip if absent!)
        cid = expected_candidate_id or run_summary.get("candidate_id")
        if not isinstance(cid, str) or cid not in spec.M1_CANDIDATE_SPECS:
            errors.append(f"unknown or missing candidate_id={cid!r} for STAB-25 topology verification")
            expected_ep = None
        else:
            expected_ep = int(spec.M1_CANDIDATE_SPECS[cid]["ep_size"])
            if run_summary.get("candidate_id") != cid:
                errors.append(f"m1_summary.candidate_id={run_summary.get('candidate_id')!r} != expected {cid!r}")

        topo = run_summary.get("actual_topology")
        if not isinstance(topo, dict):
            errors.append(f"m1_summary missing mandatory actual_topology dict (got {topo!r})")
        else:
            ws = topo.get("world_size")
            cp = topo.get("cp_size")
            ep = topo.get("ep_size")
            if type(ws) is not int or ws != expected_world:
                errors.append(f"actual_topology.world_size={ws!r} (type={type(ws).__name__}) != strict int {expected_world}")
            if type(cp) is not int or cp != expected_world:
                errors.append(f"actual_topology.cp_size={cp!r} (type={type(cp).__name__}) != strict int {expected_world}")
            if expected_ep is not None and (type(ep) is not int or ep != expected_ep):
                errors.append(f"actual_topology.ep_size={ep!r} (type={type(ep).__name__}) != frozen candidate strict int {expected_ep}")

        # Mandatory final_allocator_totals_by_rank (exact expected_world dicts; NEVER skip if absent!)
        fin_totals = run_summary.get("final_allocator_totals_by_rank")
        if (
            not isinstance(fin_totals, list)
            or len(fin_totals) != expected_world
            or any(not isinstance(item, dict) for item in fin_totals)
        ):
            errors.append(
                f"m1_summary.final_allocator_totals_by_rank must be list of {expected_world} dicts (got {type(fin_totals).__name__} len={len(fin_totals) if isinstance(fin_totals, list) else 'N/A'})"
            )

        # Mandatory host_intent policy & offload keys (NEVER skip when omitted!)
        for flag_k in ("pre_text_enc_gc", "pre_text_enc_empty_cache", "post_text_enc_empty_cache", "fuse_qkv_exchange"):
            sv = run_summary.get(flag_k)
            if type(sv) is not bool:
                errors.append(f"m1_summary[{flag_k!r}] must be strict bool (got {sv!r})")
            if intent is None or flag_k not in intent:
                errors.append(f"host_intent missing mandatory policy key {flag_k!r}")
            else:
                iv = intent[flag_k]
                if type(iv) is not int or iv not in (0, 1):
                    errors.append(f"host_intent[{flag_k!r}] invalid: {iv!r}")
                elif type(sv) is bool and sv is not bool(iv):
                    errors.append(f"m1_summary[{flag_k!r}]={sv!r} != host_intent {bool(iv)!r}")

        off_modes = run_summary.get("offload_modes")
        txt_mode = off_modes.get("text_enc") if isinstance(off_modes, dict) else None
        vae_mode = off_modes.get("vae") if isinstance(off_modes, dict) else None
        prev_mode = off_modes.get("preview") if isinstance(off_modes, dict) else None
        if txt_mode not in ("gpu", "roundtrip"):
            errors.append(f"m1_summary.offload_modes.text_enc invalid: {txt_mode!r}")
        if vae_mode not in ("gpu", "roundtrip"):
            errors.append(f"m1_summary.offload_modes.vae invalid: {vae_mode!r}")
        if prev_mode != "gpu":
            errors.append(f"m1_summary.offload_modes.preview={prev_mode!r} != 'gpu'")
        for h_k, s_v in (("text_enc_offload_mode", txt_mode), ("vae_offload_mode", vae_mode)):
            if intent is None or h_k not in intent:
                errors.append(f"host_intent missing mandatory offload key {h_k!r}")
            elif intent[h_k] != s_v:
                errors.append(f"m1_summary.offload_modes mismatch: {s_v!r} != host_intent[{h_k!r}]={intent[h_k]!r}")

        # Mandatory exact expected_world (8) post_text_enc_empty_cache_calls_by_rank
        post_calls = run_summary.get("post_text_enc_empty_cache_calls_by_rank")
        post_en = run_summary.get("post_text_enc_empty_cache")
        if (
            not isinstance(post_calls, list)
            or len(post_calls) != expected_world
            or any(type(c) is not int or c < 0 for c in post_calls)
        ):
            errors.append(
                f"m1_summary.post_text_enc_empty_cache_calls_by_rank must be list of {expected_world} non-neg ints (got {post_calls!r})"
            )
        elif type(post_en) is bool and txt_mode in ("gpu", "roundtrip"):
            want_post = STAB25_PLANNED if (txt_mode == "roundtrip" and post_en) else 0
            if any(c != want_post for c in post_calls):
                errors.append(
                    f"m1_summary.post_text_enc_empty_cache_calls_by_rank={post_calls!r} != expected [{want_post}]*{expected_world}"
                )

        # Mandatory nested PRE gate policy + rank + count fields (NO skipping on missing keys!)
        pre_g = run_summary.get("pre_text_enc_empty_cache_gate")
        if isinstance(pre_g, dict):
            for nk in ("pre_text_enc_gc", "pre_text_enc_empty_cache"):
                ngv = pre_g.get(nk)
                topv = run_summary.get(nk)
                if type(ngv) is not bool:
                    errors.append(f"pre_text_enc_empty_cache_gate[{nk!r}] must be strict bool (got {ngv!r})")
                elif type(topv) is bool and ngv is not topv:
                    errors.append(f"pre_text_enc_empty_cache_gate[{nk!r}]={ngv!r} contradicts top-level {topv!r}")
                if intent is not None and nk in intent and type(intent[nk]) is int and intent[nk] in (0, 1):
                    if type(ngv) is bool and ngv is not bool(intent[nk]):
                        errors.append(f"pre_text_enc_empty_cache_gate[{nk!r}]={ngv!r} contradicts host_intent {bool(intent[nk])!r}")
            ex_req = pre_g.get("executed_requests")
            if type(ex_req) is not int or ex_req != STAB25_PLANNED:
                errors.append(f"pre_text_enc_empty_cache_gate.executed_requests={ex_req!r} != {STAB25_PLANNED}")
            pre_ranks = pre_g.get("ranks")
            if not isinstance(pre_ranks, list) or len(pre_ranks) != expected_world or any(not isinstance(x, dict) for x in pre_ranks):
                errors.append(f"pre_text_enc_empty_cache_gate.ranks must be list of {expected_world} dicts")
            for ck, flag_name in (("gc_calls_by_rank", "pre_text_enc_gc"), ("empty_cache_calls_by_rank", "pre_text_enc_empty_cache")):
                arr = pre_g.get(ck)
                want_v = STAB25_PLANNED if (run_summary.get(flag_name) is True) else 0
                if not isinstance(arr, list) or len(arr) != expected_world or any(type(v) is not int or v != want_v for v in arr):
                    errors.append(f"pre_text_enc_empty_cache_gate.{ck}={arr!r} != expected [{want_v}]*{expected_world}")

        # Mandatory nested QKV gate policy + rank + count fields (NO skipping on missing keys!)
        qkv_g = run_summary.get("qkv_exchange_branch_gate")
        if isinstance(qkv_g, dict):
            nfuse = qkv_g.get("fuse_qkv_exchange")
            topf = run_summary.get("fuse_qkv_exchange")
            if type(nfuse) is not bool:
                errors.append(f"qkv_exchange_branch_gate.fuse_qkv_exchange must be strict bool (got {nfuse!r})")
            elif type(topf) is bool and nfuse is not topf:
                errors.append(f"qkv_exchange_branch_gate.fuse_qkv_exchange={nfuse!r} contradicts top-level {topf!r}")
            if intent is not None and "fuse_qkv_exchange" in intent and type(intent["fuse_qkv_exchange"]) is int and intent["fuse_qkv_exchange"] in (0, 1):
                if type(nfuse) is bool and nfuse is not bool(intent["fuse_qkv_exchange"]):
                    errors.append(f"qkv_exchange_branch_gate.fuse_qkv_exchange={nfuse!r} contradicts host_intent {bool(intent['fuse_qkv_exchange'])!r}")
            ex_req = qkv_g.get("executed_requests")
            if type(ex_req) is not int or ex_req != STAB25_PLANNED:
                errors.append(f"qkv_exchange_branch_gate.executed_requests={ex_req!r} != {STAB25_PLANNED}")
            qkv_ranks = qkv_g.get("ranks")
            if not isinstance(qkv_ranks, list) or len(qkv_ranks) != expected_world or any(not isinstance(x, dict) for x in qkv_ranks):
                errors.append(f"qkv_exchange_branch_gate.ranks must be list of {expected_world} dicts")
            att = qkv_g.get("qkv_3tensor_attempted_by_rank")
            if not isinstance(att, list) or len(att) != expected_world or any(type(v) is not int or v <= 0 for v in att) or len(set(att)) != 1:
                errors.append(f"qkv_exchange_branch_gate.qkv_3tensor_attempted_by_rank invalid: {att!r}")
            for zk in ("qkv_3tensor_failed_by_rank", "stray_exchange_qkv_calls_by_rank"):
                zarr = qkv_g.get(zk)
                if not isinstance(zarr, list) or len(zarr) != expected_world or any(type(v) is not int or v != 0 for v in zarr):
                    errors.append(f"qkv_exchange_branch_gate.{zk}={zarr!r} != expected [0]*{expected_world}")

        # Active v2.9.6/v2.9.7 video_audit & sub_timers contract:
        # Triggers if ANY top-level signal OR ANY record sub_timers_s signal is present (forbids downgrade to legacy!).
        # Truly historical v2.9.4 archives (none of these signals anywhere) remain 100% compatible.
        _recs_cand = final_records if isinstance(final_records, list) else run_summary.get("records")
        _any_rec_subtimers = (
            isinstance(final_records, list)
            and any(isinstance(r, dict) and (r.get("sub_timers_s") is not None) for r in final_records)
        ) or (
            isinstance(run_summary.get("records"), list)
            and any(isinstance(r, dict) and (r.get("sub_timers_s") is not None) for r in run_summary["records"])
        )
        _active_va = (
            (
                intent is not None
                and (
                    "video_audit_impl" in intent
                    or intent.get("owner_label") in ("m1_launcher_v2_9_5", "m1_launcher_v2_9_6", "m1_launcher_v2_9_7")
                )
            )
            or (plan is not None and "video_audit_impl" in plan)
            or ("video_audit_impl" in run_summary)
            or ("video_audit_policy_gate" in run_summary)
            or _any_rec_subtimers
        )
        if _active_va:
            va_i = intent.get("video_audit_impl") if isinstance(intent, dict) else None
            va_p = plan.get("video_audit_impl") if isinstance(plan, dict) else None
            va_s = run_summary.get("video_audit_impl")
            if va_i not in ("legacy_float32", "uint8_hist_exact"):
                errors.append(f"host_intent.video_audit_impl missing/invalid: {va_i!r}")
            if va_p not in ("legacy_float32", "uint8_hist_exact"):
                errors.append(f"plan.video_audit_impl missing/invalid: {va_p!r}")
            if va_s not in ("legacy_float32", "uint8_hist_exact"):
                errors.append(f"m1_summary.video_audit_impl missing/invalid: {va_s!r}")
            if va_i in ("legacy_float32", "uint8_hist_exact") and va_p in ("legacy_float32", "uint8_hist_exact") and va_p != va_i:
                errors.append(f"plan.video_audit_impl={va_p!r} != host_intent {va_i!r}")
            if va_i in ("legacy_float32", "uint8_hist_exact") and va_s in ("legacy_float32", "uint8_hist_exact") and va_s != va_i:
                errors.append(f"m1_summary.video_audit_impl={va_s!r} != host_intent {va_i!r}")
            if va_p in ("legacy_float32", "uint8_hist_exact") and va_s in ("legacy_float32", "uint8_hist_exact") and va_s != va_p:
                errors.append(f"m1_summary.video_audit_impl={va_s!r} != plan {va_p!r}")

            exp_va = va_i if va_i in ("legacy_float32", "uint8_hist_exact") else va_s
            exp_n = STAB25_PLANNED if is_stab25 else (len(_recs_cand) if isinstance(_recs_cand, list) else 0)

            va_g = run_summary.get("video_audit_policy_gate")
            r0_stats_valid: dict[str, Any] | None = None
            if not isinstance(va_g, dict) or va_g.get("passed") is not True or va_g.get("status") != "OK":
                errors.append(f"m1_summary.video_audit_policy_gate missing or not passed: {va_g!r}")
            else:
                if va_g.get("expected_impl") != exp_va:
                    errors.append(f"video_audit_policy_gate.expected_impl={va_g.get('expected_impl')!r} != {exp_va!r}")
                if type(va_g.get("expected_executed")) is not int or va_g.get("expected_executed") != exp_n:
                    errors.append(f"video_audit_policy_gate.expected_executed={va_g.get('expected_executed')!r} != {exp_n}")
                recheck = validate_video_audit_policy_gate(
                    exp_va, va_g.get("rank0_stats"), expected_executed=exp_n
                )
                if not recheck["passed"]:
                    errors.append(
                        f"video_audit_policy_gate raw rank0_stats re-validation failed: {'; '.join(recheck['reasons'])}"
                    )
                else:
                    r0_stats_valid = va_g["rank0_stats"]

            # Tolerance preserves established 0.001s subtimer tolerance + 4-decimal rounding (0.0005s); no -0.0 hard rule!
            tol_disp = SUBTIMER_PARENT_CHILD_TOL_S + 5e-4
            if not isinstance(_recs_cand, list) or len(_recs_cand) != exp_n or exp_n == 0:
                errors.append(f"active_v297: authoritative records missing or len != {exp_n}")
            else:
                agg_inv = 0
                agg_hist = 0
                agg_leg = 0
                agg_fbm = 0
                agg_fbp = 0
                agg_reasons: list[str] = []
                all_meta_ok = True

                for r_idx, r_rec in enumerate(_recs_cand):
                    if not isinstance(r_rec, dict) or r_rec.get("status") == "NOT_RUN":
                        continue
                    rid = r_rec.get("req_id", f"idx={r_idx}")
                    stages = r_rec.get("stages_s")
                    if not isinstance(stages, dict):
                        errors.append(f"record[{rid}]: missing or non-dict stages_s")
                        ovh_p = None
                        mux_p = None
                    else:
                        if "overhead_s" not in stages:
                            errors.append(f"record[{rid}]: missing stages_s.overhead_s")
                            ovh_p = None
                        else:
                            ovh_p, oe = _parse_finite_float(stages.get("overhead_s"), f"{rid}.stages_s.overhead_s")
                            if oe or ovh_p is None:
                                errors.append(f"record[{rid}]: invalid stages_s.overhead_s ({oe or ovh_p!r})")
                                ovh_p = None
                        if "mux_write_fsync_s" not in stages:
                            errors.append(f"record[{rid}]: missing stages_s.mux_write_fsync_s")
                            mux_p = None
                        else:
                            mux_p, me = _parse_finite_float(stages.get("mux_write_fsync_s"), f"{rid}.stages_s.mux_write_fsync_s")
                            if me or mux_p is None or mux_p < 0.0:
                                errors.append(f"record[{rid}]: invalid stages_s.mux_write_fsync_s ({me or mux_p!r})")
                                mux_p = None

                    st_obj = r_rec.get("sub_timers_s")
                    if not isinstance(st_obj, dict):
                        errors.append(f"record[{rid}]: missing/non-dict sub_timers_s under active contract")
                        all_meta_ok = False
                        continue

                    ob = st_obj.get("overhead_breakdown_s")
                    if not isinstance(ob, dict):
                        errors.append(f"record[{rid}]: missing overhead_breakdown_s")
                    else:
                        ob_vals: dict[str, float] = {}
                        for lk in ("audio_audit_s", "video_audit_s", "stage_mem_sync_s", "unattributed_residual_s"):
                            if lk not in ob:
                                errors.append(f"record[{rid}]: missing overhead_breakdown_s.{lk}")
                                continue
                            lv, le = _parse_finite_float(ob.get(lk), f"{rid}.overhead_breakdown_s.{lk}")
                            if le or lv is None:
                                errors.append(le or f"{rid}: invalid {lk}")
                            elif lk != "unattributed_residual_s" and lv < 0.0:
                                errors.append(f"{rid}: negative {lk}={lv}")
                            else:
                                ob_vals[lk] = lv
                        if len(ob_vals) == 4 and ovh_p is not None:
                            ch_sum = ob_vals["audio_audit_s"] + ob_vals["video_audit_s"] + ob_vals["stage_mem_sync_s"]
                            full_sum = ch_sum + ob_vals["unattributed_residual_s"]
                            if ch_sum > ovh_p + tol_disp:
                                errors.append(f"{rid}: overhead_breakdown children {ch_sum:.6f} > overhead_s {ovh_p:.6f}")
                            if ob_vals["unattributed_residual_s"] < -tol_disp:
                                errors.append(f"{rid}: unattributed_residual_s={ob_vals['unattributed_residual_s']} below tolerance")
                            if abs(full_sum - ovh_p) > tol_disp:
                                errors.append(
                                    f"{rid}: overhead additive identity violated: 4-term sum {full_sum:.6f} != overhead_s {ovh_p:.6f} (tol={tol_disp})"
                                )

                    mb = st_obj.get("mux_breakdown_s")
                    if not isinstance(mb, dict):
                        errors.append(f"record[{rid}]: missing mux_breakdown_s")
                    else:
                        mb_vals: dict[str, float] = {}
                        for lk in ("video_enc_s", "audio_enc_s", "fsync_replace_s", "mux_container_other_s"):
                            if lk not in mb:
                                errors.append(f"record[{rid}]: missing mux_breakdown_s.{lk}")
                                continue
                            lv, le = _parse_finite_float(mb.get(lk), f"{rid}.mux_breakdown_s.{lk}")
                            if le or lv is None:
                                errors.append(le or f"{rid}: invalid {lk}")
                            elif lk != "mux_container_other_s" and lv < 0.0:
                                errors.append(f"{rid}: negative {lk}={lv}")
                            else:
                                mb_vals[lk] = lv
                        if len(mb_vals) == 4 and mux_p is not None:
                            mch = mb_vals["video_enc_s"] + mb_vals["audio_enc_s"] + mb_vals["fsync_replace_s"]
                            mfull = mch + mb_vals["mux_container_other_s"]
                            if mch > mux_p + tol_disp:
                                errors.append(f"{rid}: mux_breakdown children {mch:.6f} > mux_write_fsync_s {mux_p:.6f}")
                            if mb_vals["mux_container_other_s"] < -tol_disp:
                                errors.append(f"{rid}: mux_container_other_s={mb_vals['mux_container_other_s']} below tolerance")
                            if abs(mfull - mux_p) > tol_disp:
                                errors.append(
                                    f"{rid}: mux additive identity violated: 4-term sum {mfull:.6f} != mux_write_fsync_s {mux_p:.6f} (tol={tol_disp})"
                                )

                    vam = st_obj.get("video_audit_meta")
                    vam_errs = spec.validate_video_audit_meta_strict(
                        vam, expected_impl=exp_va, expected_frames=spec.FROZEN_EXPORTED_VIDEO_FRAMES
                    )
                    if vam_errs:
                        all_meta_ok = False
                        for ve in vam_errs:
                            errors.append(f"record[{rid}]: {ve}")
                    else:
                        agg_inv += 1
                        if vam["used_histogram"]:
                            agg_hist += 1
                        else:
                            agg_leg += 1
                            if vam["fallback_reason"] != "legacy_mode":
                                agg_reasons.append(vam["fallback_reason"])
                        agg_fbm += vam["fallback_mean_frames"]
                        agg_fbp += vam["fallback_p99_frames"]

                if all_meta_ok and r0_stats_valid is not None:
                    if r0_stats_valid["invocations"] != agg_inv:
                        errors.append(f"rank0_stats.invocations={r0_stats_valid['invocations']} != aggregated records {agg_inv}")
                    if r0_stats_valid["histogram_calls"] != agg_hist:
                        errors.append(f"rank0_stats.histogram_calls={r0_stats_valid['histogram_calls']} != aggregated records {agg_hist}")
                    if r0_stats_valid["full_legacy_calls"] != agg_leg:
                        errors.append(f"rank0_stats.full_legacy_calls={r0_stats_valid['full_legacy_calls']} != aggregated records {agg_leg}")
                    if r0_stats_valid["fallback_mean_frames_total"] != agg_fbm:
                        errors.append(
                            f"rank0_stats.fallback_mean_frames_total={r0_stats_valid['fallback_mean_frames_total']} != aggregated records {agg_fbm}"
                        )
                    if r0_stats_valid["fallback_p99_frames_total"] != agg_fbp:
                        errors.append(
                            f"rank0_stats.fallback_p99_frames_total={r0_stats_valid['fallback_p99_frames_total']} != aggregated records {agg_fbp}"
                        )
                    if r0_stats_valid["fallback_reasons"] != agg_reasons:
                        errors.append(
                            f"rank0_stats.fallback_reasons={r0_stats_valid['fallback_reasons']!r} != aggregated records {agg_reasons!r}"
                        )
    return {
        "checked": True,
        "m1_summary_loaded": True,
        "m1_summary_error": None,
        "expected_world": expected_world,
        "passed": len(errors) == 0,
        "errors": errors,
        "verification_scope": "runner_emitted_m1_summary_consistency_only_not_independent_gpu_replay",
    }


def finalize_run_dir(
    run_dir: Path,
    run_rc: int,
    *,
    host_intent_path: Path | None = None,
) -> tuple[dict[str, Any], int]:
    plan_path = run_dir / "m1_run_plan_and_provenance.json"
    journal_path = run_dir / "m1_attempts_journal.jsonl"
    run_summary_path = run_dir / "m1_summary.json"
    out_path = run_dir / "m1_finalized_summary.json"

    # Step 1: Load host_intent FIRST and lock authoritative STAB-25 identity/denominator before touching plan
    intent, intent_err = _load_json_safe(host_intent_path)
    intent_errors: list[str] = []
    if host_intent_path is not None and intent is None:
        intent_errors.append(f"host_intent_unusable({intent_err})")

    host_declares_stab25 = (intent is not None) and (
        intent.get("run_kind") == STAB25_KIND or (type(intent.get("planned_count")) is int and intent.get("planned_count") == STAB25_PLANNED)
    )

    plan, plan_err = _load_json_safe(plan_path)
    plan_declares_stab25 = (plan is not None) and (
        plan.get("run_kind") == STAB25_KIND or (type(plan.get("planned_count")) is int and plan.get("planned_count") == STAB25_PLANNED)
    )
    is_stab25 = host_declares_stab25 or plan_declares_stab25

    default_planned = 8
    default_run_kind = "m1_target_realtime"
    if is_stab25:
        default_planned = STAB25_PLANNED
        default_run_kind = STAB25_KIND
        if intent is None:
            intent_errors.append(f"{STAB25_KIND} requires valid host_intent")
        else:
            if intent.get("run_kind") != STAB25_KIND:
                intent_errors.append(f"host_intent.run_kind={intent.get('run_kind')!r} != {STAB25_KIND!r}")
            if type(intent.get("planned_count")) is not int or intent["planned_count"] != STAB25_PLANNED:
                intent_errors.append(f"host_intent.planned_count={intent.get('planned_count')!r} != {STAB25_PLANNED}")
            if not isinstance(intent.get("run_id"), str) or not intent["run_id"].strip():
                intent_errors.append(f"host_intent.run_id missing or invalid: {intent.get('run_id')!r}")
    elif intent is not None:
        p_int = intent.get("planned_count")
        if type(p_int) is int and p_int > 0:
            default_planned = p_int
        else:
            intent_errors.append(f"host_intent.planned_count invalid: {p_int!r}")
        if isinstance(intent.get("run_kind"), str) and intent["run_kind"].strip():
            default_run_kind = intent["run_kind"].strip()
        else:
            intent_errors.append(f"host_intent.run_kind invalid: {intent.get('run_kind')!r}")

    rank_errors = _collect_rank_errors(run_dir)

    sched: list[dict[str, Any]] | None = None
    schema_err: str | None = None
    if plan is not None:
        sched, schema_err = _validate_plan_schema(plan)

    if plan is None or sched is None:
        reason = plan_err if plan is None else f"invalid_plan_schema:{schema_err}"
        summary: dict[str, Any] = {
            "schema": "m1_finalized_summary_v2_9_4",
            "finalized_status": "FAILED_MISSING_OR_CORRUPT_PLAN",
            "plan_error": reason,
            "host_intent_loaded": intent is not None,
            "host_intent_error": intent_err if host_intent_path is not None else None,
            "host_intent_validation_errors": intent_errors,
            "run_id": (intent or {}).get("run_id") or run_dir.name,
            "candidate_id": (intent or {}).get("candidate_id"),
            "run_kind": default_run_kind,
            "container_run_rc": run_rc,
            "denominators": {
                "planned": default_planned,
                "executed": 0,
                "qualified": 0,
                "failed": 0,
                "not_run": default_planned,
            },
            "aborted": True,
            "abort_reason": f"plan_unusable({reason}); container_run_rc={run_rc}",
            "rank_errors": rank_errors,
            "m1_all_pass": False,
        }
        spec.atomic_write_json(out_path, summary)
        return summary, 2

    # Step 2: Check authoritative run_kind / planned_count / run_id bindings (NO cross-mode escape!)
    binding_errors: list[str] = list(intent_errors)
    auth_run_kind = STAB25_KIND if is_stab25 else (
        intent["run_kind"].strip() if (intent is not None and isinstance(intent.get("run_kind"), str) and intent["run_kind"].strip())
        else str(plan.get("run_kind", default_run_kind))
    )
    auth_planned = STAB25_PLANNED if is_stab25 else (
        intent["planned_count"] if (intent is not None and type(intent.get("planned_count")) is int and intent["planned_count"] > 0)
        else len(sched)
    )

    plan_rk = plan.get("run_kind")
    if plan_rk is not None and plan_rk != auth_run_kind:
        binding_errors.append(f"plan_vs_authoritative_run_kind_mismatch(plan={plan_rk!r} != authoritative={auth_run_kind!r})")
    elif is_stab25 and plan_rk != STAB25_KIND:
        binding_errors.append(f"plan.run_kind={plan_rk!r} != {STAB25_KIND!r}")

    plan_pc = plan.get("planned_count")
    if plan_pc is not None and (type(plan_pc) is not int or plan_pc != len(sched)):
        binding_errors.append(f"plan.planned_count={plan_pc!r} != len(schedule)={len(sched)}")
    if len(sched) != auth_planned:
        binding_errors.append(f"plan_schedule_len_mismatch(plan_len={len(sched)} != authoritative_planned={auth_planned})")

    expected_run_id: str | None = None
    if intent is not None and isinstance(intent.get("run_id"), str) and intent["run_id"].strip():
        expected_run_id = intent["run_id"].strip()
        if plan.get("run_id") != expected_run_id:
            binding_errors.append(f"run_id_mismatch(host_intent={expected_run_id!r} != plan={plan.get('run_id')!r})")
    elif isinstance(plan.get("run_id"), str) and plan["run_id"].strip():
        expected_run_id = plan["run_id"].strip()
    elif is_stab25:
        binding_errors.append("missing_run_id")

    expected_candidate_id: str | None = None
    if intent is not None and isinstance(intent.get("candidate_id"), str) and intent["candidate_id"].strip():
        expected_candidate_id = intent["candidate_id"].strip()
        if plan.get("candidate_id") != expected_candidate_id:
            binding_errors.append(f"candidate_id_mismatch(host_intent={expected_candidate_id!r} != plan={plan.get('candidate_id')!r})")
    elif is_stab25:
        binding_errors.append("host_intent missing mandatory candidate_id for STAB-25")
        if isinstance(plan.get("candidate_id"), str) and plan["candidate_id"].strip():
            expected_candidate_id = plan["candidate_id"].strip()
    elif isinstance(plan.get("candidate_id"), str) and plan["candidate_id"].strip():
        expected_candidate_id = plan["candidate_id"].strip()

    # Step 3: Reconcile journal against schedule (and preserve authoritative denominator when plan schedule is short!)
    allowed_journal_events = ("started", "terminal")
    started_ids: set[str] = set()
    started_events_by_rid: dict[str, list[dict[str, Any]]] = {}
    terminals: dict[str, dict[str, Any]] = {}
    terminal_line_by_rid: dict[str, int] = {}
    duplicate_terminals: list[dict[str, Any]] = []
    unknown_journal_events: list[dict[str, Any]] = []
    malformed_journal_events: list[dict[str, Any]] = []
    journal_protocol_violations: list[dict[str, Any]] = []
    if journal_path.exists():
        for line_no, line in enumerate(journal_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                malformed_journal_events.append({"line_no": line_no, "error": f"json_decode:{exc}", "raw": line[:200]})
                continue
            if not isinstance(ev, dict):
                malformed_journal_events.append({"line_no": line_no, "error": f"non_dict:{type(ev).__name__}", "raw": line[:200]})
                continue
            ev_type = ev.get("event")
            if ev_type not in allowed_journal_events:
                unknown_journal_events.append({
                    "line_no": line_no,
                    "event_type": ev_type,
                    "req_id": ev.get("req_id"),
                    "raw_event": ev,
                })
                continue
            rid = ev.get("req_id")
            if not isinstance(rid, str) or not rid.strip():
                malformed_journal_events.append({"line_no": line_no, "error": "missing_or_invalid_req_id", "event": ev})
                continue
            if ev_type == "started":
                if rid in terminals:
                    journal_protocol_violations.append({
                        "kind": "late_started_after_terminal",
                        "line_no": line_no,
                        "req_id": rid,
                        "event": ev,
                    })
                elif rid in started_ids:
                    journal_protocol_violations.append({
                        "kind": "duplicate_started",
                        "line_no": line_no,
                        "req_id": rid,
                        "event": ev,
                    })
                started_ids.add(rid)
                started_events_by_rid.setdefault(rid, []).append({"line_no": line_no, "event": ev})
            elif ev_type == "terminal":
                if rid in terminals:
                    duplicate_terminals.append({"line_no": line_no, "req_id": rid, "record": ev})
                    journal_protocol_violations.append({
                        "kind": "duplicate_terminal",
                        "line_no": line_no,
                        "req_id": rid,
                        "event": ev,
                    })
                else:
                    if rid not in started_ids:
                        if ev.get("status") != "NOT_RUN":
                            journal_protocol_violations.append({
                                "kind": "terminal_without_prior_started",
                                "line_no": line_no,
                                "req_id": rid,
                                "event": ev,
                            })
                    elif ev.get("status") == "NOT_RUN":
                        journal_protocol_violations.append({
                            "kind": "started_followed_by_not_run",
                            "line_no": line_no,
                            "req_id": rid,
                            "event": ev,
                        })
                    terminals[rid] = ev
                    terminal_line_by_rid[rid] = line_no

    rank_err_by_rid: dict[str, list[dict[str, Any]]] = {}
    for re_item in rank_errors:
        rid = re_item.get("req_id")
        if isinstance(rid, str):
            rank_err_by_rid.setdefault(rid, []).append(re_item)

    final_records: list[dict[str, Any]] = []
    aborted = (run_rc != 0) or bool(rank_errors) or bool(binding_errors)
    abort_reasons: list[str] = []
    if run_rc != 0:
        abort_reasons.append(f"container_run_rc={run_rc}")
    abort_reasons.extend(binding_errors)

    authorized_sched = sched[:auth_planned] if len(sched) > auth_planned else sched
    excess_sched_items = sched[auth_planned:] if len(sched) > auth_planned else []
    excess_plan_slots: list[dict[str, Any]] = []
    if excess_sched_items:
        aborted = True
        msg_ex = f"excess_plan_slots_isolated(excess_count={len(excess_sched_items)}, authorized_planned={auth_planned}, raw_plan_len={len(sched)})"
        binding_errors.append(msg_ex)
        abort_reasons.append(msg_ex)
        for ex_item in excess_sched_items:
            ex_rid = ex_item["req_id"]
            if ex_rid in terminals:
                ex_status = terminals[ex_rid].get("status", "TERMINAL_UNKNOWN")
                ex_rec = terminals[ex_rid]
            elif ex_rid in rank_err_by_rid:
                ex_status = "FAILED_EXCEPTION"
                ex_rec = {"rank_errors": rank_err_by_rid[ex_rid]}
            elif ex_rid in started_ids:
                ex_status = "INCOMPLETE_CRASH_OR_TIMEOUT"
                ex_rec = None
            else:
                ex_status = "NOT_RUN"
                ex_rec = None
            excess_plan_slots.append({
                "req_idx": ex_item.get("req_idx"),
                "req_id": ex_rid,
                "resolution": ex_item.get("resolution"),
                "phase": ex_item.get("phase"),
                "seed": ex_item.get("seed"),
                "bucket": ex_item.get("bucket", ""),
                "observed_status": ex_status,
                "journal_record": ex_rec,
            })

    authorized_rids = {item["req_id"] for item in authorized_sched}
    excess_plan_rids = {item["req_id"] for item in excess_sched_items}
    extra_journal_rids = sorted((started_ids | set(terminals.keys()) | set(rank_err_by_rid.keys())) - authorized_rids - excess_plan_rids)
    off_plan_journal_requests: list[dict[str, Any]] = []
    for ej_rid in extra_journal_rids:
        t_rec = terminals.get(ej_rid)
        off_plan_journal_requests.append({
            "req_id": ej_rid,
            "started": ej_rid in started_ids,
            "started_events": started_events_by_rid.get(ej_rid, []),
            "observed_status": t_rec.get("status") if isinstance(t_rec, dict) else ("FAILED_EXCEPTION" if ej_rid in rank_err_by_rid else "STARTED_ONLY"),
            "terminal_record": t_rec,
            "rank_errors": rank_err_by_rid.get(ej_rid, []),
        })
    if off_plan_journal_requests:
        aborted = True
        msg_off = f"off_plan_journal_requests_isolated(count={len(off_plan_journal_requests)}, req_ids={extra_journal_rids[:5]})"
        binding_errors.append(msg_off)
        abort_reasons.append(msg_off)
    if unknown_journal_events:
        aborted = True
        msg_unk = f"unknown_journal_events_detected(count={len(unknown_journal_events)})"
        binding_errors.append(msg_unk)
        abort_reasons.append(msg_unk)
    if duplicate_terminals:
        aborted = True
        msg_dup = f"duplicate_terminal_records_detected(count={len(duplicate_terminals)})"
        binding_errors.append(msg_dup)
        abort_reasons.append(msg_dup)
    if journal_protocol_violations:
        aborted = True
        kinds = sorted({v["kind"] for v in journal_protocol_violations})
        msg_proto = f"journal_protocol_violations_detected(count={len(journal_protocol_violations)}, kinds={kinds})"
        binding_errors.append(msg_proto)
        abort_reasons.append(msg_proto)
    if malformed_journal_events:
        aborted = True
        msg_mal = f"malformed_journal_events_detected(count={len(malformed_journal_events)})"
        binding_errors.append(msg_mal)
        abort_reasons.append(msg_mal)

    for item in authorized_sched:
        rid = item["req_id"]
        if rid in terminals:
            rec = terminals[rid]
            if "req_idx" in rec and rec["req_idx"] != item["req_idx"]:
                aborted = True
                msg_idx = f"journal_req_idx_mismatch({rid}: got {rec['req_idx']!r} != planned {item['req_idx']!r})"
                binding_errors.append(msg_idx)
                abort_reasons.append(msg_idx)
            if not (rec.get("status") == "QUALIFIED" and type(rec.get("qualified")) is bool and rec["qualified"] is True):
                aborted = True
                abort_reasons.append(f"{rid}:{rec.get('status')}")
            final_records.append(rec)
        elif rid in rank_err_by_rid:
            aborted = True
            rerrs = rank_err_by_rid[rid]
            abort_reasons.append(f"{rid}:FAILED_EXCEPTION")
            final_records.append({
                "event": "terminal",
                "req_idx": item["req_idx"],
                "req_id": rid,
                "resolution": item["resolution"],
                "phase": item["phase"],
                "seed": item.get("seed"),
                "bucket": item.get("bucket", ""),
                "scheduled_cold_post_init": item.get("scheduled_cold_post_init", False),
                "status": "FAILED_EXCEPTION",
                "qualified": False,
                "reasons": [
                    f"rank={e.get('rank')} stage={e.get('stage')} {e.get('exception_type')}: {e.get('exception_msg')}"
                    for e in rerrs
                ],
            })
        elif rid in started_ids:
            aborted = True
            abort_reasons.append(f"{rid}:INCOMPLETE_CRASH_OR_TIMEOUT")
            final_records.append({
                "event": "terminal",
                "req_idx": item["req_idx"],
                "req_id": rid,
                "resolution": item["resolution"],
                "phase": item["phase"],
                "seed": item.get("seed"),
                "bucket": item.get("bucket", ""),
                "scheduled_cold_post_init": item.get("scheduled_cold_post_init", False),
                "status": "INCOMPLETE_CRASH_OR_TIMEOUT",
                "qualified": False,
                "reasons": [f"started without terminal record before container exit rc={run_rc}"],
            })
        else:
            aborted = True
            final_records.append({
                "event": "terminal",
                "req_idx": item["req_idx"],
                "req_id": rid,
                "resolution": item["resolution"],
                "phase": item["phase"],
                "seed": item.get("seed"),
                "bucket": item.get("bucket", ""),
                "scheduled_cold_post_init": item.get("scheduled_cold_post_init", False),
                "status": "NOT_RUN",
                "qualified": False,
                "reasons": [f"never started before container exit rc={run_rc}"],
            })

    # Pad short valid-JSON schedule up to authoritative denominator (e.g., 25) so denominator NEVER silently drops!
    if len(final_records) < auth_planned:
        aborted = True
        for pad_idx in range(len(final_records), auth_planned):
            final_records.append({
                "event": "terminal",
                "req_idx": pad_idx,
                "req_id": f"missing_planned_slot_{pad_idx}",
                "resolution": "540p",
                "phase": "warm",
                "status": "NOT_RUN",
                "qualified": False,
                "reasons": [f"missing_from_short_plan(plan_len={len(sched)} < authoritative_planned={auth_planned})"],
            })

    summary = spec.summarize_m1_results(
        final_records,
        aborted=aborted,
        abort_reason="; ".join(abort_reasons) if abort_reasons else None,
        require_seed_and_bucket=is_stab25,
    )
    if summary.get("aborted") or not summary.get("stats_valid", True):
        aborted = True

    # Step 4: Per-executed-record strict validation (NO sum-200 loophole!) + m1_summary.json post-loop gate check
    stab25_record_errors: list[str] = []
    if is_stab25:
        seen_rids: set[str] = set()
        for idx, r in enumerate(final_records):
            rid = r.get("req_id")
            if not isinstance(rid, str) or not rid or rid in seen_rids:
                stab25_record_errors.append(f"record[{idx}]: missing or duplicate req_id={rid!r}")
            else:
                seen_rids.add(rid)
            if r.get("status") != "NOT_RUN":
                fc = r.get("forward_count")
                if type(fc) is not int or fc != spec.FROZEN_EXPECTED_FORWARD_COUNT:
                    stab25_record_errors.append(f"{rid}: forward_count={fc!r} (type={type(fc).__name__}) != strict int 8")
                pi = r.get("profile_invocations")
                if type(pi) is not int or pi != 0:
                    stab25_record_errors.append(f"{rid}: profile_invocations={pi!r} (type={type(pi).__name__}) != strict int 0")
                ti = r.get("text_enc_invocations")
                if type(ti) is not int or ti != 1:
                    stab25_record_errors.append(f"{rid}: text_enc_invocations={ti!r} (type={type(ti).__name__}) != strict int 1")
                sd = r.get("seed")
                if type(sd) is not int:
                    stab25_record_errors.append(f"{rid}: missing or invalid seed={sd!r} (type={type(sd).__name__})")
                if r.get("phase") == "warm":
                    bk = r.get("bucket")
                    if not isinstance(bk, str) or not bk.strip():
                        stab25_record_errors.append(f"{rid}: missing or empty warm bucket={bk!r}")
                if "total_wall_s_raw" not in r:
                    stab25_record_errors.append(f"{rid}: missing total_wall_s_raw")
                else:
                    rw, rw_err = spec._parse_finite_float(r.get("total_wall_s_raw"), f"{rid}.total_wall_s_raw")
                    if rw_err or rw is None or rw < 0.0:
                        stab25_record_errors.append(f"{rid}: invalid total_wall_s_raw ({rw_err or rw})")
        if stab25_record_errors:
            aborted = True
            abort_reasons.extend(stab25_record_errors[:5])

    run_summary, run_sum_err = _load_json_safe(run_summary_path)
    post_gate_check = _verify_run_summary_post_gates(
        run_summary,
        run_sum_err,
        is_stab25=is_stab25,
        expected_run_id=expected_run_id,
        expected_run_kind=auth_run_kind,
        expected_candidate_id=expected_candidate_id,
        intent=intent,
        plan=plan,
        final_records=final_records,
    )
    if not post_gate_check["passed"]:
        aborted = True
        abort_reasons.extend(post_gate_check["errors"][:5])

    # Step 5: Compute final ok verdict BEFORE assigning finalized_status and writing m1_finalized_summary.json!
    rk = auth_run_kind
    planned_n = len(sched)
    if rk == "dev_smoke_2req_non_target_hardware":
        ok = (
            (run_rc == 0)
            and (not aborted)
            and (not binding_errors)
            and bool(summary.get("stats_valid", True))
            and (summary["denominators"]["qualified"] == planned_n == 2)
        )
    elif rk == "dev_diag_540p_4req_non_target_hardware":
        ok = (
            (run_rc == 0)
            and (not aborted)
            and (not binding_errors)
            and bool(summary.get("stats_valid", True))
            and (summary["denominators"]["qualified"] == planned_n == 4)
        )
    elif rk == "dev_profile_540p_4req_non_target_hardware":
        tot_fwds = sum(r["forward_count"] for r in final_records if r.get("status") != "NOT_RUN" and type(r.get("forward_count")) is int)
        tot_profs = sum(r["profile_invocations"] for r in final_records if r.get("status") != "NOT_RUN" and type(r.get("profile_invocations")) is int)
        ok = (
            (run_rc == 0)
            and (not aborted)
            and (not binding_errors)
            and bool(summary.get("stats_valid", True))
            and (summary["denominators"]["qualified"] == planned_n == 4)
            and (tot_fwds == 32)
            and (tot_profs == 1)
        )
    elif rk == STAB25_KIND:
        buckets_ok = (
            len(summary["by_bucket"]) == 6
            and all(
                st["planned"] == 4 and st["qualified"] == 4 and st["failed"] == 0 and st["not_run"] == 0 and st.get("raw_wall_valid") is True
                for st in summary["by_bucket"].values()
            )
        )
        seeds_ok = (
            len(summary["by_seed"]) == 2
            and all(
                st["planned"] == 12 and st["qualified"] == 12 and st["failed"] == 0 and st["not_run"] == 0 and st.get("raw_wall_valid") is True
                for st in summary["by_seed"].values()
            )
        )
        valid_ordered_pairs = sum(
            1
            for item in authorized_sched
            if (
                len(started_events_by_rid.get(item["req_id"], [])) == 1
                and item["req_id"] in terminal_line_by_rid
                and started_events_by_rid[item["req_id"]][0]["line_no"] < terminal_line_by_rid[item["req_id"]]
            )
        )
        journal_pairs_ok = (
            valid_ordered_pairs == STAB25_PLANNED
            and not unknown_journal_events
            and not malformed_journal_events
            and not journal_protocol_violations
            and not off_plan_journal_requests
            and not duplicate_terminals
        )
        ok = (
            (run_rc == 0)
            and (not aborted)
            and (not binding_errors)
            and (not stab25_record_errors)
            and journal_pairs_ok
            and bool(post_gate_check["passed"])
            and bool(summary.get("stats_valid", False))
            and (planned_n == STAB25_PLANNED)
            and (summary["denominators"]["planned"] == STAB25_PLANNED)
            and (summary["denominators"]["executed"] == STAB25_PLANNED)
            and (summary["denominators"]["qualified"] == STAB25_PLANNED)
            and (summary["denominators"]["failed"] == 0)
            and (summary["denominators"]["not_run"] == 0)
            and buckets_ok
            and seeds_ok
            and (summary["by_resolution"]["540p"]["cold"]["planned"] == 1)
            and (summary["by_resolution"]["540p"]["cold"]["qualified"] == 1)
            and (summary["by_resolution"]["540p"]["warm"]["planned"] == 24)
            and (summary["by_resolution"]["540p"]["warm"]["qualified"] == 24)
            and (summary["by_resolution"]["540p"]["warm"].get("raw_wall_valid") is True)
        )
    else:
        ok = (run_rc == 0) and (not aborted) and (not binding_errors) and bool(summary["m1_all_pass"])

    if not ok:
        summary["aborted"] = True
        if not abort_reasons:
            abort_reasons.append(f"final_mode_gate_failed(run_kind={rk})")
        summary["abort_reason"] = "; ".join(abort_reasons)

    summary["schema"] = "m1_finalized_summary_v2_9_4"
    summary["finalized_status"] = "OK" if ok else "FAILED_OR_ABORTED"
    summary["run_id"] = expected_run_id or plan.get("run_id")
    summary["candidate_id"] = (intent or {}).get("candidate_id") or plan.get("candidate_id")
    summary["run_kind"] = auth_run_kind
    summary["container_run_rc"] = run_rc
    summary["rank_errors"] = rank_errors
    summary["host_intent_loaded"] = intent is not None
    summary["binding_validation_errors"] = binding_errors
    valid_ordered_pairs_all = sum(
        1
        for item in authorized_sched
        if (
            len(started_events_by_rid.get(item["req_id"], [])) == 1
            and item["req_id"] in terminal_line_by_rid
            and started_events_by_rid[item["req_id"]][0]["line_no"] < terminal_line_by_rid[item["req_id"]]
        )
    )
    summary["excess_plan_slots"] = excess_plan_slots
    summary["off_plan_journal_requests"] = off_plan_journal_requests
    summary["unknown_journal_events"] = unknown_journal_events
    summary["journal_protocol_violations"] = journal_protocol_violations
    summary["duplicate_terminal_records"] = duplicate_terminals
    summary["malformed_journal_events"] = malformed_journal_events
    summary["journal_protocol_check"] = {
        "allowed_events": list(allowed_journal_events),
        "valid_started_terminal_pairs": valid_ordered_pairs_all,
        "expected_pairs_if_complete": auth_planned,
        "unknown_events_count": len(unknown_journal_events),
        "malformed_events_count": len(malformed_journal_events),
        "protocol_violations_count": len(journal_protocol_violations),
        "passed": (
            not unknown_journal_events
            and not malformed_journal_events
            and not journal_protocol_violations
            and not duplicate_terminals
            and (valid_ordered_pairs_all == auth_planned if ok else True)
        ),
        "scope_note": "bounded_journal_parse_and_order_check_only_not_full_runtime_lifecycle_proof",
    }
    summary["stab25_record_validation_errors"] = stab25_record_errors
    summary["post_loop_gates_check"] = post_gate_check

    spec.atomic_write_json(out_path, summary)
    return summary, (0 if ok else 2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resilient host-side CPU ledger finalizer for Milestone-1 (v2.9.1)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--run-rc", type=int, required=True)
    ap.add_argument("--host-intent", default=None, help="Optional host pre-launch intent JSON path")
    args = ap.parse_args()
    intent_p = Path(args.host_intent) if args.host_intent else None
    summary, rc = finalize_run_dir(Path(args.run_dir), args.run_rc, host_intent_path=intent_p)
    print(
        f"[M1_FINALIZER] run_dir={args.run_dir} container_rc={args.run_rc} "
        f"status={summary.get('finalized_status')} denom={summary['denominators']} "
        f"m1_all_pass={summary['m1_all_pass']} finalizer_rc={rc}",
        flush=True,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
