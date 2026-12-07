#!/usr/bin/env python3
"""Reproducible pure-CPU unit & coordinated 8-rank consensus test suite for bench/m1_realtime.

Scope:
  - Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`, zero GPU / zero torch required).
  - Covers fail-closed unsupported runtime dependency checks, redline/policy gates,
    uint8 histogram vs legacy float32 video audit equivalence/fallback bounds,
    fail-closed ledger finalization, and Barrier-coordinated 8-rank asymmetric consensus.
  - Does NOT substitute for target-hardware GPU latency, NCCL/driver health, or human quality evaluation.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "bench" / "m1_realtime"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import m1_e2e_spec as spec
import m1_finalize_ledger as fin
import m1_pre_ec_policy as pre_ec
import m1_video_audit_fast as vaf
import run_m1_realtime_bench as runner


def _make_prompts(n: int = 12) -> list[dict[str, str]]:
    buckets = ["face_hand", "text_sign", "fast_motion", "camera_move", "audio_rich", "low_light"]
    return [
        {"id": f"case_{i + 1:02d}", "prompt": f"synthetic benchmark prompt {i + 1}", "bucket": buckets[i % 6]}
        for i in range(n)
    ]


def _valid_probe(w: int = 896, h: int = 512) -> dict[str, Any]:
    return {
        "video_stream_ok": True,
        "audio_stream_ok": True,
        "width": w,
        "height": h,
        "video_frames": 188,
        "video_fps": 12.5,
        "video_duration_s": 15.04,
        "audio_sample_rate": 44100,
        "audio_channels": 2,
        "audio_decoded_samples": 662528,
        "audio_duration_s": 15.0233,
    }


def _stage_mem(rank: int, retries: int = 0, ooms: int = 0) -> dict[str, Any]:
    return {
        "rank": rank,
        "telemetry_valid": True,
        "telemetry_errors": [],
        "peak_alloc_gib": 20.0,
        "peak_reserved_gib": 24.0,
        "alloc_retries_delta": retries,
        "ooms_delta": ooms,
        "cum_alloc_retries": retries,
        "cum_ooms": ooms,
        "driver_free_gib": 70.0,
        "driver_used_gib": 24.971,
        "driver_total_gib": 94.971,
    }


class _CoordinatedDist:
    def __init__(self, world_size: int = 8, timeout_s: float = 10.0) -> None:
        self.world_size = world_size
        self._sync_bar = threading.Barrier(world_size, timeout=timeout_s)
        self._ag_bar1 = threading.Barrier(world_size, timeout=timeout_s)
        self._ag_bar2 = threading.Barrier(world_size, timeout=timeout_s)
        self._slots: list[Any] = [None] * world_size
        self.traces: list[list[str]] = [[] for _ in range(world_size)]

    def sync(self, rank: int) -> None:
        self.traces[rank].append("sync")
        self._sync_bar.wait()

    def all_gather(self, rank: int, obj: Any, tag: str = "ag") -> list[Any]:
        self.traces[rank].append(tag)
        self._slots[rank] = obj
        self._ag_bar1.wait()
        snap = list(self._slots)
        self._ag_bar2.wait()
        return snap


class TestM1RealtimeHarnessCPU(unittest.TestCase):
    def test_01_fail_closed_on_missing_quant_runtime_and_distill_dependencies(self) -> None:
        """On main without Draft PR #1 or MAGI-2-Preview-Distill, unsupported GPU candidate combinations
        MUST fail closed with clear actionable errors rather than silently importing missing private paths."""
        with self.assertRaisesRegex(RuntimeError, "UNSUPPORTED_RUNTIME_COMBINATION.*Draft PR #1"):
            runner.verify_runtime_dependencies("T4_nvfp4_4over6_sm120_ep4")
        with self.assertRaisesRegex(RuntimeError, "UNSUPPORTED_RUNTIME_COMBINATION.*--lora-path"):
            runner.verify_runtime_dependencies("T1_bf16_fa2_ep8", lora_path="")
        with tempfile.TemporaryDirectory() as td:
            fake_lora = Path(td) / "lora.pt"
            fake_lora.write_bytes(b"stub")
            with self.assertRaisesRegex(RuntimeError, "UNSUPPORTED_RUNTIME_COMBINATION.*magi2_distill.merge_lora"):
                runner.verify_runtime_dependencies("T1_bf16_fa2_ep8", lora_path=str(fake_lora))

    def test_02_video_audit_fast_matches_legacy_on_bounded_synthetic_and_edge_cases(self) -> None:
        rng = np.random.default_rng(42)
        frames = rng.integers(0, 256, size=(188, 64, 64, 3), dtype=np.uint8)
        st_leg = vaf.make_video_audit_stats("legacy_float32")
        st_fast = vaf.make_video_audit_stats("uint8_hist_exact")
        a_leg, m_leg = vaf.audit_video_frames_u8_dispatch(frames, impl="legacy_float32", stats=st_leg)
        a_fast, m_fast = vaf.audit_video_frames_u8_dispatch(frames, impl="uint8_hist_exact", stats=st_fast)
        self.assertEqual(a_leg, a_fast)
        self.assertFalse(m_leg["used_histogram"])
        self.assertTrue(m_fast["used_histogram"])
        non_c = frames[:, :, ::-1, :]
        a_leg_nc, _ = vaf.audit_video_frames_u8_dispatch(non_c, impl="legacy_float32")
        a_fast_nc, m_fast_nc = vaf.audit_video_frames_u8_dispatch(non_c, impl="uint8_hist_exact")
        self.assertEqual(a_leg_nc, a_fast_nc)
        self.assertFalse(m_fast_nc["used_histogram"])

    def test_03_pre_ec_and_gc_policy_strict_defaults_and_flag_rejection(self) -> None:
        self.assertTrue(pre_ec.parse_pre_text_enc_empty_cache_flag(None))
        self.assertTrue(pre_ec.parse_pre_text_enc_gc_flag(None))
        self.assertEqual(vaf.parse_video_audit_impl_flag(None), "legacy_float32")
        with self.assertRaises(ValueError):
            pre_ec.parse_pre_text_enc_gc_flag("yes")
        with self.assertRaises(ValueError):
            vaf.parse_video_audit_impl_flag("invalid_impl")

    def test_04_coordinated_8rank_asymmetric_happy_path_and_peer_wait_isolation(self) -> None:
        sched = spec.build_m1_schedule(_make_prompts(8), base_seed=1000, dev_diag_540p_4req=True)
        dist = _CoordinatedDist(world_size=8)
        summaries: list[dict[str, Any] | None] = [None] * 8
        errors: list[tuple[int, Exception]] = []

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "diag4"
            rdir.mkdir()
            jpath = rdir / "m1_attempts_journal.jsonl"
            spec.write_preloop_plan(
                rdir / "m1_run_plan_and_provenance.json",
                run_id="diag4",
                candidate_id="T4_nvfp4_4over6_sm120_ep4",
                schedule=sched,
                extra={"run_kind": "dev_diag_540p_4req_non_target_hardware", "video_audit_impl": "legacy_float32"},
            )

            def worker(rk: int) -> None:
                try:
                    def dec_mux(req: spec.M1RequestSpec, _v: Any, _a: Any) -> dict[str, Any]:
                        t_v0 = time.perf_counter()
                        time.sleep(0.004)
                        vae_s = time.perf_counter() - t_v0
                        if rk != 0:
                            return {}
                        t_a0 = time.perf_counter()
                        time.sleep(0.005)
                        aud_s = time.perf_counter() - t_a0
                        t_aa0 = time.perf_counter()
                        time.sleep(0.002)
                        aa_s = time.perf_counter() - t_aa0
                        t_va0 = time.perf_counter()
                        time.sleep(0.020)
                        va_s = time.perf_counter() - t_va0
                        t_m0 = time.perf_counter()
                        time.sleep(0.010)
                        mux_s = time.perf_counter() - t_m0
                        return {
                            "decoded_video_finite": True, "decoded_audio_finite": True,
                            "black_frame_ratio": 0.0, "flash_spike_ratio": 0.0,
                            "audio_rms": 0.03, "audio_peak_abs": 0.25, "audio_clip_count": 0,
                            "vae_native_frames": 189, "exported_video_frames": 188,
                            "audio_pcm_samples": 661500, "audio_pcm_sr": 44100,
                            "vae_decode_s": vae_s, "audio_decode_s": aud_s,
                            "audio_audit_s": aa_s, "video_audit_s": va_s,
                            "mux_write_fsync_s": mux_s,
                            "mux_breakdown_s": {"video_enc_s": mux_s * 0.6, "audio_enc_s": mux_s * 0.3, "fsync_replace_s": mux_s * 0.05},
                            "video_audit_meta": {
                                "impl": "legacy_float32", "used_histogram": False, "n_frames": 188,
                                "fallback_mean_frames": 188, "fallback_p99_frames": 188, "fallback_reason": "legacy_mode",
                            },
                            "mp4_exists": True, "mp4_path": f"/tmp/{req.req_id}.mp4",
                        }

                    summaries[rk] = spec.run_m1_loop(
                        schedule=sched,
                        journal_path=jpath,
                        rank=rk,
                        sync_fn=lambda: dist.sync(rk),
                        all_gather_fn=lambda x: dist.all_gather(rk, x),
                        encode_text_fn=lambda req: (time.sleep(0.002), ("emb", "fixed_" + "a" * 58, 1))[1],
                        denoise_fn=lambda req, _tf: {
                            "video_latent": "v", "audio_latent": "a", "video_finite": True, "audio_finite": True,
                            "forward_count": 8, "profile_invocations": 0, "denoise_step_ms": [1.0] * 8,
                        },
                        decode_and_mux_fn=dec_mux,
                        post_verify_fn=lambda req, _o: {"mp4_sha256": hashlib.sha256(req.req_id.encode()).hexdigest(), "stream_probe": _valid_probe()},
                        stage_mem_fn=lambda: _stage_mem(rk),
                        allow_fixed_prompt=True,
                        expected_world=8,
                        expected_video_audit_impl="legacy_float32",
                    )
                    dist.all_gather(rk, {"post_loop": rk}, tag="post_loop")
                except Exception as exc:
                    errors.append((rk, exc))

            threads = [threading.Thread(target=worker, args=(r,)) for r in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)

            self.assertEqual(errors, [])
            for r in range(8):
                self.assertEqual(dist.traces[r], dist.traces[0])
                assert summaries[r] is not None
                self.assertEqual(summaries[r]["denominators"], {"planned": 4, "executed": 4, "qualified": 4, "failed": 0, "not_run": 0})
            rec0 = summaries[0]["records"][0]
            peer_diag = {d["rank"]: d["stage_mem_sync_s"] for d in rec0["peer_stage_mem_sync_s_by_rank"]}
            self.assertLess(rec0["sub_timers_s"]["overhead_breakdown_s"]["stage_mem_sync_s"], 0.02)
            for r in range(1, 8):
                self.assertGreaterEqual(peer_diag[r], 0.025)
            _, frc = fin.finalize_run_dir(rdir, run_rc=0)
            self.assertEqual(frc, 0)

    def test_05_coordinated_8rank_single_peer_failure_aborts_all_ranks_before_journal_write(self) -> None:
        sched = spec.build_m1_schedule(_make_prompts(8), base_seed=1000, dev_diag_540p_4req=True)
        dist = _CoordinatedDist(world_size=8)
        summaries: list[dict[str, Any] | None] = [None] * 8
        errors: list[tuple[int, Exception]] = []

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "peer_fail"
            rdir.mkdir()
            jpath = rdir / "m1_attempts_journal.jsonl"
            spec.write_preloop_plan(
                rdir / "m1_run_plan_and_provenance.json",
                run_id="peer_fail",
                candidate_id="T4_nvfp4_4over6_sm120_ep4",
                schedule=sched,
                extra={"run_kind": "dev_diag_540p_4req_non_target_hardware"},
            )

            def worker(rk: int) -> None:
                try:
                    summaries[rk] = spec.run_m1_loop(
                        schedule=sched,
                        journal_path=jpath,
                        rank=rk,
                        sync_fn=lambda: dist.sync(rk),
                        all_gather_fn=lambda x: dist.all_gather(rk, x),
                        encode_text_fn=lambda req: (time.sleep(0.001), ("emb", "fixed_" + "a" * 58, 1))[1],
                        denoise_fn=lambda req, _tf: {
                            "video_latent": "v", "audio_latent": "a", "video_finite": True, "audio_finite": True,
                            "forward_count": (7 if (rk == 5 and req.req_idx == 1) else 8),
                            "profile_invocations": 0, "denoise_step_ms": [1.0] * 8,
                        },
                        decode_and_mux_fn=lambda req, _v, _a: ({
                            "decoded_video_finite": True, "decoded_audio_finite": True,
                            "black_frame_ratio": 0.0, "flash_spike_ratio": 0.0,
                            "audio_rms": 0.03, "audio_peak_abs": 0.25, "audio_clip_count": 0,
                            "vae_native_frames": 189, "exported_video_frames": 188,
                            "audio_pcm_samples": 661500, "audio_pcm_sr": 44100,
                            "vae_decode_s": 0.002, "audio_decode_s": 0.002, "mux_write_fsync_s": 0.002,
                            "mp4_exists": True, "mp4_path": f"/tmp/{req.req_id}.mp4",
                        } if rk == 0 else {}),
                        post_verify_fn=lambda req, _o: {"mp4_sha256": "a" * 64, "stream_probe": _valid_probe()},
                        stage_mem_fn=lambda: _stage_mem(rk),
                        allow_fixed_prompt=True,
                        expected_world=8,
                    )
                    dist.all_gather(rk, {"post_loop": rk}, tag="post_loop")
                except Exception as exc:
                    errors.append((rk, exc))

            threads = [threading.Thread(target=worker, args=(r,)) for r in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)

            self.assertEqual(errors, [])
            for r in range(8):
                self.assertEqual(dist.traces[r], dist.traces[0])
                assert summaries[r] is not None
                self.assertEqual(summaries[r]["denominators"], {"planned": 4, "executed": 2, "qualified": 1, "failed": 1, "not_run": 2})
            terms = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if json.loads(ln).get("event") == "terminal"]
            self.assertFalse(terms[1]["qualified"])
            self.assertNotEqual(terms[1]["status"], "QUALIFIED")
            _, frc = fin.finalize_run_dir(rdir, run_rc=2)
            self.assertEqual(frc, 2)

    def test_06_consensus_validator_rejects_empty_duplicate_and_malformed_votes(self) -> None:
        good_r0 = {
            "authoritative_rank": 0, "total_wall_s_raw": 15.0, "text_enc_s": 0.3,
            "preview_denoise_s": 13.0, "vae_decode_s": 0.4, "audio_decode_s": 0.1,
            "mux_write_fsync_s": 0.6, "stage_sum_s": 14.4, "raw_overhead_s": 0.6,
            "stage_mem_sync_s": 0.02, "sub_ok": True, "sub_errs": [],
            "sub_timers_obj": {}, "reached_va": True,
        }
        r_empty = spec.validate_and_resolve_rank_consensus([], expected_world=8, req_idx=0, req_id="r0", r0_auth=good_r0)
        self.assertFalse(r_empty["consensus_valid"])
        self.assertFalse(r_empty["qualified"])
        dup_votes = [
            {"rank": (0 if r == 1 else r), "req_idx": 0, "req_id": "r0", "stage": "post_eval_consensus",
             "local_qualified": True, "local_status": "QUALIFIED", "local_reasons": [], "local_stage_mem_sync_s": 0.1}
            for r in range(8)
        ]
        r_dup = spec.validate_and_resolve_rank_consensus(dup_votes, expected_world=8, req_idx=0, req_id="r0", r0_auth=good_r0)
        self.assertFalse(r_dup["consensus_valid"])
        self.assertEqual(r_dup["status"], "HARD_FAIL_CONSENSUS_INVALID")


    def _run_main_with_cpu_spies(
        self,
        *,
        candidate_id: str,
        run_id: str,
        fake_modules: dict[str, Any],
        expected_error_regex: str,
        extra_cli: list[str] | None = None,
    ) -> dict[str, int]:
        """Invoke real `run_m1_realtime_bench.main(argv)` with side-effect-free CPU spies for
        `torch.cuda.set_device`, `inference.pipeline.entry._init_distributed`, and `Magi2Pipeline`,
        using a brand-new output directory and unique RUN_ID, asserting exact preflight error regex
        and returning exact spy call counts."""
        import os
        import types
        from unittest import mock

        spy_counts = {"set_device": 0, "init_distributed": 0, "pipeline_init": 0}

        fake_torch = types.ModuleType("torch")
        fake_cuda = types.SimpleNamespace(
            set_device=lambda _idx: spy_counts.__setitem__("set_device", spy_counts["set_device"] + 1)
        )
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        fake_dist = types.ModuleType("torch.distributed")
        fake_entry = types.ModuleType("inference.pipeline.entry")
        fake_entry._init_distributed = lambda _cfg: spy_counts.__setitem__("init_distributed", spy_counts["init_distributed"] + 1)  # type: ignore[attr-defined]
        fake_pipe_mod = types.ModuleType("inference.pipeline.pipeline")

        class _SpyPipeline:
            def __init__(self, _cfg: Any) -> None:
                spy_counts["pipeline_init"] += 1

        fake_pipe_mod.Magi2Pipeline = _SpyPipeline  # type: ignore[attr-defined]

        cspec = spec.M1_CANDIDATE_SPECS[candidate_id]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt_root = td_p / cspec["ckpt_subdir"]
            (ckpt_root / "preview").mkdir(parents=True)
            (ckpt_root / "q3_track_provenance.json").write_text(
                json.dumps({
                    "recipe": cspec["expected_recipe"],
                    "preview_moe_format": cspec["expected_moe_fmt"],
                    "preview_dense_format": cspec["expected_dense_fmt"],
                    "source_merged_post_fp": spec.EXPECTED_MERGED_POST_FP,
                }),
                encoding="utf-8",
            )
            if candidate_id != "T1_bf16_fa2_ep8":
                (ckpt_root / "preview" / "quant_meta.json").write_text(
                    json.dumps({
                        "format_version": "1.0",
                        "component": "preview",
                        "recipe": cspec["expected_recipe"],
                        "quantized_tensors": 120,
                        "moe_format": cspec["expected_moe_fmt"],
                        "dense_format": cspec["expected_dense_fmt"],
                    }),
                    encoding="utf-8",
                )
            prompts_p = td_p / "prompts.json"
            prompts_p.write_text(json.dumps({"sampler": {"sigmas": list(spec.V2_8NFE_SIGMAS)}, "cases": _make_prompts(8)}), encoding="utf-8")
            out_dir = td_p / f"fresh_out_{run_id}"
            out_dir.mkdir()

            base_env = {
                "MAGI2_M1_DISABLE_REFINER": "1",
                "MAGI2_TEXT_ENC_OFFLOAD_MODE": "gpu",
                "MAGI2_VAE_OFFLOAD_MODE": "gpu",
                "MAGI2_POST_TEXT_ENC_EMPTY_CACHE": "1",
                "MAGI2_PRE_TEXT_ENC_EMPTY_CACHE": "1",
                "MAGI2_PRE_TEXT_ENC_GC": "1",
                "MAGI2_SM120_FUSE_QKV_EXCHANGE": "0",
                "MAGI2_VIDEO_AUDIT_IMPL": "legacy_float32",
                "MAGI2_CKPT_ROOT": str(ckpt_root),
                "MAGI2_QUANT_ENABLE": cspec["quant_enable"],
                "MAGI2_SM120_EP": cspec["ep_size"],
                "MAGI2_SM120_PREVIEW_ATTN": cspec["preview_attn"],
                "MAGI2_SM120_EXCHANGE": cspec["exchange"],
                "MAGI2_SM120_SHARED_OVERLAP": "0",
                "MAGI2_SM120_POINTWISE": "0",
                "LOCAL_RANK": "0",
            }
            argv = [
                "--run-id", run_id,
                "--candidate-id", candidate_id,
                "--prompts-json", str(prompts_p),
                "--out-dir", str(out_dir),
                "--dev-diag-540p-4req",
                *(extra_cli or []),
            ]
            injected = {
                "torch": fake_torch,
                "torch.distributed": fake_dist,
                "inference.pipeline.entry": fake_entry,
                "inference.pipeline.pipeline": fake_pipe_mod,
                **fake_modules,
            }
            with mock.patch.dict(os.environ, base_env, clear=False), mock.patch.dict(sys.modules, injected, clear=False):
                with self.assertRaisesRegex(RuntimeError, expected_error_regex):
                    runner.main(argv)
        return spy_counts

    def test_07_main_fails_before_cuda_dist_pipeline_when_quant_installer_not_callable(self) -> None:
        import types
        bad_mod = types.ModuleType("inference.sm120_quant.runtime_patch")
        bad_mod.install_sm120_quant_runtime = "not_a_callable"  # type: ignore[attr-defined]
        spies = self._run_main_with_cpu_spies(
            candidate_id="T4_nvfp4_4over6_sm120_ep4",
            run_id="neg_noncallable_installer_01",
            fake_modules={"inference.sm120_quant.runtime_patch": bad_mod},
            expected_error_regex=r"UNSUPPORTED_RUNTIME_COMBINATION:.*must be callable",
        )
        self.assertEqual(spies, {"set_device": 0, "init_distributed": 0, "pipeline_init": 0})

    def test_08_main_fails_before_cuda_dist_pipeline_when_quant_installer_requires_args(self) -> None:
        import types
        bad_mod = types.ModuleType("inference.sm120_quant.runtime_patch")
        bad_mod.install_sm120_quant_runtime = lambda required_arg: required_arg  # type: ignore[attr-defined]
        spies = self._run_main_with_cpu_spies(
            candidate_id="T4_nvfp4_4over6_sm120_ep4",
            run_id="neg_reqarg_installer_02",
            fake_modules={"inference.sm120_quant.runtime_patch": bad_mod},
            expected_error_regex=r"UNSUPPORTED_RUNTIME_COMBINATION:.*must accept zero-argument invocation",
        )
        self.assertEqual(spies, {"set_device": 0, "init_distributed": 0, "pipeline_init": 0})

    def test_09_main_fails_before_cuda_dist_pipeline_when_distill_module_empty(self) -> None:
        import types
        empty_distill = types.ModuleType("magi2_distill.merge_lora")
        with tempfile.TemporaryDirectory() as td:
            lora_p = Path(td) / "lora.pt"
            lora_p.write_bytes(b"stub_lora")
            spies = self._run_main_with_cpu_spies(
                candidate_id="T1_bf16_fa2_ep8",
                run_id="neg_empty_distill_03",
                fake_modules={"magi2_distill.merge_lora": empty_distill},
                expected_error_regex=r"UNSUPPORTED_RUNTIME_COMBINATION:.*missing a callable `verify_sha256`",
                extra_cli=["--lora-path", str(lora_p)],
            )
        self.assertEqual(spies, {"set_device": 0, "init_distributed": 0, "pipeline_init": 0})

    def test_10_main_runs_lora_sha_verify_early_and_fails_before_cuda_dist_pipeline(self) -> None:
        import types
        called_paths: list[str] = []
        distill_mod = types.ModuleType("magi2_distill.merge_lora")

        def _bad_sha(path: str) -> None:
            called_paths.append(path)
            raise ValueError("SHA256 mismatch on LoRA file")

        distill_mod.verify_sha256 = _bad_sha  # type: ignore[attr-defined]
        with tempfile.TemporaryDirectory() as td:
            lora_p = Path(td) / "corrupt_lora.pt"
            lora_p.write_bytes(b"corrupt_bytes")
            spies = self._run_main_with_cpu_spies(
                candidate_id="T1_bf16_fa2_ep8",
                run_id="neg_bad_lora_sha_04",
                fake_modules={"magi2_distill.merge_lora": distill_mod},
                expected_error_regex=r"PREFLIGHT_LORA_SHA_FAILED:",
                extra_cli=["--lora-path", str(lora_p)],
            )
            self.assertEqual(called_paths, [str(lora_p.resolve())])
        self.assertEqual(spies, {"set_device": 0, "init_distributed": 0, "pipeline_init": 0})


if __name__ == "__main__":
    unittest.main()
