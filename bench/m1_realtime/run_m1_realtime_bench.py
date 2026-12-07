#!/usr/bin/env python3
"""Executable Milestone-1 272p / 540p 15s hot E2E & 540p 540p 4-request warm diagnostic runner (v2.3.1).

v2.3.1 surgical delta over v2.3:
  - Continuous monotonic allocator counter cursor (NEVER reset between stages!):
    * Records explicit pre-loop init baseline (init_num_alloc_retries, init_num_ooms) across all 8 ranks
      in m1_run_plan_and_provenance.json and m1_summary.json.
    * Every stage checkpoint computes delta = current_cumulative - last_seen_cumulative and immediately
      advances last_seen = current_cumulative, covering 100% of allocations across stages, inter-stage
      collectives, empty_cache(), and post_verify_tail with zero blind window!
    * Records final post-loop cumulative totals (final_num_alloc_retries, final_num_ooms) across all 8 ranks
      before destroy_process_group() and explicitly states coverage boundaries.
  - Passes expected_world=world to run_m1_loop() so stage_mem_fn telemetry enforces exact 0..7 unique rank coverage
    and triggers immediate early-stop on any stage breach!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from m1_video_audit_fast import (
    audit_video_frames_u8_dispatch,
    make_video_audit_stats,
    parse_video_audit_impl_flag,
    validate_video_audit_policy_gate,
)
from m1_pre_ec_policy import (
    make_pre_ec_stats,
    parse_pre_text_enc_empty_cache_flag,
    parse_pre_text_enc_gc_flag,
    run_pre_text_enc_gc_and_optional_empty_cache,
    snapshot_pre_ec_stats,
    validate_pre_text_enc_ec_gate,
)
from m1_qkv_exchange_probe import (
    install_qkv_exchange_branch_probe,
    parse_fuse_qkv_exchange_flag,
    validate_qkv_exchange_branch_gate,
)
from m1_profile_utils import (
    MAX_PROFILE_ARTIFACT_BYTES,
    enforce_profile_artifact_budget,
    extract_and_summarize_torch_profiler,
    gzip_file_and_remove_src,
)
from m1_e2e_spec import (
    EXPECTED_HELPER_SHA,
    EXPECTED_MERGED_POST_FP,
    FROZEN_AUDIO_SAMPLE_RATE,
    FROZEN_EXPORTED_VIDEO_FRAMES,
    FROZEN_VIDEO_FPS,
    M1_CANDIDATE_SPECS,
    M1RequestSpec,
    V2_8NFE_SIGMAS,
    apply_final_allocator_gate,
    atomic_write_json,
    audit_video_frames_u8,
    build_final_alloc_entry,
    build_init_alloc_entry,
    build_m1_schedule,
    build_stage_mem_snapshot,
    normalize_and_audit_audio_pcm,
    parse_post_text_enc_empty_cache_flag,
    run_m1_loop,
    run_post_text_enc_empty_cache_if_enabled,
    sha256_file,
    verify_candidate_provenance,
    verify_preview_load_binding,
    verify_sigmas_exact,
    write_preloop_plan,
)


def make_single_branch_input(ModelInputCls: Any, dev: Any, latent: Any, audio: Any, txt_feat: Any, t_val: float) -> Any:
    import torch

    _, _, vt, vh, vw = latent.shape
    al = audio.shape[1]
    t_norm = torch.tensor([t_val], device=dev, dtype=torch.float32)
    return ModelInputCls(
        x_t=latent,
        audio_x_t=audio,
        audio_feat_len=torch.tensor([al], device=dev),
        txt_feat=txt_feat,
        txt_feat_len=torch.tensor([txt_feat.shape[1]], device=dev),
        t=t_norm,
        per_token_video_t=t_norm.view(1, 1, 1, 1, 1).expand(1, 1, vt, vh, vw).clone(),
        per_token_audio_t=t_norm.view(1, 1, 1).expand(1, al, 1).clone(),
        ref_audio_feat=audio[:, :0],
        ref_audio_feat_len=torch.tensor([0], device=dev),
        ref_video_feat=torch.empty_like(latent),
        ref_video_feat_len=torch.tensor([0], device=dev),
        ref_image_feat=None,
        ref_image_feat_len=None,
        ref_image_special_token_embedding=None,
    )


def decode_vae_8gpu_parallel(turbo_vae: Any, z: Any, rank: int, world: int, dev: Any) -> tuple[Any, bool, int]:
    import numpy as np
    import torch
    import torch.distributed as dist

    vt = int(z.shape[2])
    chunk = (vt + world - 1) // world
    s_idx = rank * chunk
    e_idx = min(vt, s_idx + chunk)
    s_ov = max(0, s_idx - 1)

    if s_idx >= vt:
        local_vid = torch.empty((0,), device=dev, dtype=torch.uint8)
        local_t = 0
        local_finite = True
    else:
        z_local = z[:, :, s_ov:e_idx].contiguous()
        dec = turbo_vae.decode(z_local).float()
        if isinstance(dec, (list, tuple)):
            dec = dec[0]
        if hasattr(dec, "sample"):
            dec = dec.sample.float()
        if dec.ndim == 5:
            dec = dec[0]
        dropped = 1 if s_ov < s_idx else 0
        if dropped > 0:
            dec = dec[:, dropped:]
        local_finite = bool(torch.isfinite(dec).all().item())
        local_vid = (
            dec.nan_to_num(0.0).mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 3, 0).mul(255).to(torch.uint8).contiguous()
        )
        local_t = int(local_vid.shape[0])

    meta = {"kept_frames": local_t, "finite": local_finite}
    all_meta: list[Any] = [None] * world
    dist.all_gather_object(all_meta, meta)
    all_finite = all(bool(m["finite"]) for m in all_meta)
    t_list = [int(m["kept_frames"]) for m in all_meta]
    total_native = sum(t_list)
    max_t = max(t_list)

    h, w = (int(local_vid.shape[1]), int(local_vid.shape[2])) if local_t > 0 else (0, 0)
    hw = torch.tensor([h, w], device=dev, dtype=torch.int64)
    dist.all_reduce(hw, op=dist.ReduceOp.MAX)
    H, W = int(hw[0].item()), int(hw[1].item())

    padded = torch.zeros((max_t, H, W, 3), device=dev, dtype=torch.uint8)
    if local_t > 0:
        padded[:local_t] = local_vid
    gathered = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(gathered, padded)

    if rank == 0:
        parts = [gathered[r][: t_list[r]].cpu().numpy() for r in range(world) if t_list[r] > 0]
        return np.concatenate(parts, axis=0), all_finite, total_native
    return None, all_finite, total_native


def probe_mp4_streams_pyav(mp4_path: Path) -> dict[str, Any]:
    import av

    out: dict[str, Any] = {"video_stream_ok": False, "audio_stream_ok": False}
    with av.open(str(mp4_path)) as c:
        if c.streams.video:
            vs = c.streams.video[0]
            frames = sum(1 for _ in c.decode(vs))
            fps = float(vs.average_rate) if vs.average_rate else 0.0
            vdur = float(vs.duration * vs.time_base) if (vs.duration and vs.time_base) else (frames / fps if fps > 0 else 0.0)
            out.update({
                "video_stream_ok": True,
                "width": int(vs.width),
                "height": int(vs.height),
                "video_frames": int(frames),
                "video_fps": round(fps, 6),
                "video_duration_s": round(vdur, 4),
            })
    with av.open(str(mp4_path)) as c:
        if c.streams.audio:
            aus = c.streams.audio[0]
            nsamp = 0
            for fr in c.decode(aus):
                nsamp += fr.samples
            sr = int(aus.rate)
            ch = int(getattr(aus, "channels", 0) or (aus.layout.nb_channels if getattr(aus, "layout", None) else 0))
            adur = nsamp / float(sr) if sr > 0 else 0.0
            out.update({
                "audio_stream_ok": True,
                "audio_sample_rate": sr,
                "audio_channels": ch,
                "audio_decoded_samples": int(nsamp),
                "audio_duration_s": round(adur, 4),
            })
    return out


def write_mp4_with_audio_fsync(
    frames_u8: Any,
    audio_n2_f32: Any,
    fps: float,
    sample_rate: int,
    out_path: Path,
) -> dict[str, float]:
    import av
    from fractions import Fraction
    import numpy as np

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    fps_frac = Fraction(fps).limit_denominator(1000)

    with av.open(str(tmp_path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps_frac)
        vstream.width = int(frames_u8.shape[2])
        vstream.height = int(frames_u8.shape[1])
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"preset": "veryfast", "crf": "18"}

        astream = container.add_stream("aac", rate=sample_rate)
        astream.layout = "stereo"

        t_ve0 = time.perf_counter()
        for i in range(frames_u8.shape[0]):
            vframe = av.VideoFrame.from_ndarray(frames_u8[i], format="rgb24")
            for pkt in vstream.encode(vframe):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        video_enc_s = time.perf_counter() - t_ve0

        t_ae0 = time.perf_counter()
        aud_s16 = (np.clip(audio_n2_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        chunk = 1024
        for start in range(0, aud_s16.shape[0], chunk):
            seg = np.ascontiguousarray(aud_s16[start : start + chunk])
            aframe = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="s16", layout="stereo")
            aframe.sample_rate = sample_rate
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
        audio_enc_s = time.perf_counter() - t_ae0

    t_fs0 = time.perf_counter()
    with tmp_path.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    dir_fd = os.open(str(out_path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    fsync_replace_s = time.perf_counter() - t_fs0
    return {
        "video_enc_s": video_enc_s,
        "audio_enc_s": audio_enc_s,
        "fsync_replace_s": fsync_replace_s,
    }


def _tensor_raw_meta(t: Any) -> dict[str, Any]:
    raw = t.detach().cpu().contiguous().numpy().tobytes()
    return {
        "dtype": str(t.dtype),
        "shape": list(t.shape),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
    }



def verify_runtime_dependencies(
    candidate_id: str,
    *,
    lora_path: str = "",
    import_fn: Any = None,
) -> dict[str, Any]:
    """Fail-closed early CPU dependency & artifact preflight (runs BEFORE CUDA/distributed/pipeline!).

    - Quantized candidates (quant_enable == "1") require `inference.sm120_quant.runtime_patch`
      (staged in feifeibear/MAGI-2-Preview-SM120 Draft PR #1 @ 121418807709939d3224ee7e8cc4d4df11e98cd9),
      AND verify that the chosen installer entry (`install_sm120_quant_runtime` or `install_magi2_quant_runtime`)
      is callable and accepts zero-argument invocation (`inspect.signature(installer).bind()`).
    - Merged BF16 8-NFE candidate (`T1_bf16_fa2_ep8`) requires an existing user-provided `--lora-path`
      file AND `magi2_distill.merge_lora.verify_sha256` (callable, accepts 1 path argument), and executes
      CPU SHA verification on the specified LoRA file right here before any CUDA/distributed/pipeline setup.
    """
    import importlib
    import inspect

    imp = import_fn if import_fn is not None else importlib.import_module
    if candidate_id not in M1_CANDIDATE_SPECS:
        raise RuntimeError(f"Unsupported candidate_id={candidate_id!r}")
    cspec = M1_CANDIDATE_SPECS[candidate_id]
    info: dict[str, Any] = {
        "candidate_id": candidate_id,
        "quant_runtime_mod": None,
        "quant_installer": None,
        "distill_mod": None,
        "lora_path_verified": None,
    }
    if cspec["quant_enable"] == "1":
        try:
            mod = imp("inference.sm120_quant.runtime_patch")
        except Exception as exc:
            raise RuntimeError(
                "UNSUPPORTED_RUNTIME_COMBINATION: Online quantized checkpoint loading requires "
                "`inference.sm120_quant.runtime_patch` (staged in feifeibear/MAGI-2-Preview-SM120 "
                "Draft PR #1 branch `feat/sm120-nvfp4-and-p2p-opt` @ 121418807709939d3224ee7e8cc4d4df11e98cd9), "
                f"which is not present on `main` (import error: {type(exc).__name__}: {exc})."
            ) from exc
        installer_name = None
        installer = None
        for cand_name in ("install_sm120_quant_runtime", "install_magi2_quant_runtime"):
            if hasattr(mod, cand_name):
                installer_name = cand_name
                installer = getattr(mod, cand_name)
                break
        if installer_name is None:
            raise RuntimeError(
                "UNSUPPORTED_RUNTIME_COMBINATION: `inference.sm120_quant.runtime_patch` is missing an expected "
                "runtime install entry point (`install_sm120_quant_runtime` or `install_magi2_quant_runtime`)."
            )
        if not callable(installer):
            raise RuntimeError(
                f"UNSUPPORTED_RUNTIME_COMBINATION: `inference.sm120_quant.runtime_patch.{installer_name}` "
                f"must be callable, got {type(installer).__name__}."
            )
        try:
            inspect.signature(installer).bind()
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"UNSUPPORTED_RUNTIME_COMBINATION: `inference.sm120_quant.runtime_patch.{installer_name}` "
                f"must accept zero-argument invocation, bind failed: {type(exc).__name__}: {exc}."
            ) from exc
        info["quant_runtime_mod"] = mod
        info["quant_installer"] = installer

    if candidate_id == "T1_bf16_fa2_ep8":
        if not lora_path or not Path(lora_path).is_file():
            raise RuntimeError(
                "UNSUPPORTED_RUNTIME_COMBINATION: `T1_bf16_fa2_ep8` requires an explicit existing `--lora-path` "
                "(or `MAGI2_LORA_PATH`) pointing to the user-downloaded 8-NFE LoRA weights."
            )
        lora_resolved = Path(lora_path).resolve()
        try:
            dmod = imp("magi2_distill.merge_lora")
        except Exception as exc:
            raise RuntimeError(
                "UNSUPPORTED_RUNTIME_COMBINATION: `T1_bf16_fa2_ep8` LoRA verification requires "
                "`magi2_distill.merge_lora` from feifeibear/MAGI-2-Preview-Distill "
                f"(import error: {type(exc).__name__}: {exc})."
            ) from exc
        verify_fn = getattr(dmod, "verify_sha256", None)
        if not callable(verify_fn):
            raise RuntimeError(
                "UNSUPPORTED_RUNTIME_COMBINATION: `magi2_distill.merge_lora` is missing a callable `verify_sha256`."
            )
        try:
            inspect.signature(verify_fn).bind(str(lora_resolved))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"UNSUPPORTED_RUNTIME_COMBINATION: `magi2_distill.merge_lora.verify_sha256` cannot bind "
                f"single path argument: {type(exc).__name__}: {exc}."
            ) from exc
        try:
            vres = verify_fn(str(lora_resolved))
        except Exception as exc:
            raise RuntimeError(
                f"PREFLIGHT_LORA_SHA_FAILED: `magi2_distill.merge_lora.verify_sha256({str(lora_resolved)!r})` "
                f"failed during early CPU preflight: {type(exc).__name__}: {exc}."
            ) from exc
        if vres is False:
            raise RuntimeError(
                f"PREFLIGHT_LORA_SHA_FAILED: `magi2_distill.merge_lora.verify_sha256({str(lora_resolved)!r})` returned False."
            )
        info["distill_mod"] = dmod
        info["lora_path_verified"] = str(lora_resolved)
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M1 272p/540p 15s hot E2E & 540p 540p 4-req diagnostic runner (v2.3.1)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--candidate-id", required=True, choices=sorted(M1_CANDIDATE_SPECS))
    ap.add_argument("--prompts-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default="configs/magi2_preview.json")
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--lora-path", default=os.environ.get("MAGI2_LORA_PATH", ""), help="Path to user-downloaded 8-NFE LoRA weights (required for T1_bf16_fa2_ep8)")
    ap.add_argument("--dev-smoke-2req", action="store_true", help="Minimal 2-request non-target dev smoke (272p x1, 540p x1)")
    ap.add_argument("--dev-diag-540p-4req", action="store_true", help="540p fixed prompt/seed 540p/15s diagnostic (1 cold + 3 warm)")
    ap.add_argument("--dev-profile-540p-4req", action="store_true", help="540p profile fixed prompt/seed 540p/15s (1 cold + 2 warm + req4 Preview 8-NFE profile once)")
    ap.add_argument("--m1-stab-540p-25req", action="store_true", help="540p 25-request multi-prompt stability batch (1 cold + 12 prompts x 2 frozen seeds = 25 reqs)")
    args = ap.parse_args(argv)

    assert os.environ.get("MAGI2_M1_DISABLE_REFINER", "1") == "1", "M1 must disable Refiner"

    expected_text_enc_mode = os.environ.get("MAGI2_TEXT_ENC_OFFLOAD_MODE", "").strip().lower()
    if expected_text_enc_mode not in ("gpu", "roundtrip"):
        raise RuntimeError(
            f"MAGI2_TEXT_ENC_OFFLOAD_MODE must be explicitly set to 'gpu' or 'roundtrip', got {expected_text_enc_mode!r}"
        )
    post_text_enc_empty_cache = parse_post_text_enc_empty_cache_flag(os.environ.get("MAGI2_POST_TEXT_ENC_EMPTY_CACHE"))
    fuse_qkv_exchange = parse_fuse_qkv_exchange_flag(os.environ.get("MAGI2_SM120_FUSE_QKV_EXCHANGE"))
    pre_text_enc_empty_cache = parse_pre_text_enc_empty_cache_flag(os.environ.get("MAGI2_PRE_TEXT_ENC_EMPTY_CACHE"))
    pre_text_enc_gc = parse_pre_text_enc_gc_flag(os.environ.get("MAGI2_PRE_TEXT_ENC_GC"))
    video_audit_impl = parse_video_audit_impl_flag(os.environ.get("MAGI2_VIDEO_AUDIT_IMPL"))

    ckpt_root = Path(os.environ["MAGI2_CKPT_ROOT"])
    prov_audit = verify_candidate_provenance(args.candidate_id, ckpt_root, dict(os.environ))
    cspec = M1_CANDIDATE_SPECS[args.candidate_id]

    # Early pure-CPU dependency & LoRA SHA preflight MUST execute BEFORE torch.cuda.set_device,
    # distributed initialization, or pipeline construction!
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    for _extra_env in ("MAGI2_QUANT_REPO", "MAGI2_DISTILL_REPO"):
        _extra_p = os.environ.get(_extra_env, "").strip()
        if _extra_p and _extra_p not in sys.path:
            sys.path.insert(0, _extra_p)

    dep_info = verify_runtime_dependencies(args.candidate_id, lora_path=args.lora_path)
    if dep_info["lora_path_verified"] is not None:
        prov_audit["lora_path_verified"] = dep_info["lora_path_verified"]

    import torch
    import torch.distributed as dist

    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    quant_mod_sha = None
    if dep_info["quant_runtime_mod"] is not None:
        mq_rp = dep_info["quant_runtime_mod"]
        quant_mod_sha = sha256_file(Path(mq_rp.__file__).resolve())
        dep_info["quant_installer"]()

    from inference.common.magi2_config import load_config
    from inference.common.offload_utils import OffloadMode, OffloadUtils
    from inference.infra.distributed import psm
    from inference.pipeline import entry
    import inference.pipeline.inference_engine as ie_mod
    from inference.pipeline.pipeline import Magi2Pipeline
    import inference.pipeline.preview_data_proxy as pdp_mod
    from inference.pipeline.preview_data_proxy import ModelInput

    prompts_path = Path(args.prompts_json)
    prompts_raw = json.loads(prompts_path.read_text(encoding="utf-8"))
    verify_sigmas_exact(prompts_raw["sampler"]["sigmas"])
    prompts_list = [{"id": c["id"], "prompt": c["prompt"], "bucket": c.get("bucket", "")} for c in prompts_raw["cases"]]
    schedule = build_m1_schedule(
        prompts_list,
        base_seed=args.base_seed,
        dev_smoke_2req=args.dev_smoke_2req,
        dev_diag_540p_4req=args.dev_diag_540p_4req,
        dev_profile_540p_4req=args.dev_profile_540p_4req,
        m1_stab_540p_25req=args.m1_stab_540p_25req,
    )

    cfg = load_config(args.config)
    cfg.evaluation_config.use_magi2_refiner = False
    cfg.engine_config.ep_size = int(cspec["ep_size"])
    resolved_load_dir = verify_preview_load_binding(cfg.engine_config.load, ckpt_root)
    cfg.engine_config.load = resolved_load_dir

    entry._init_distributed(cfg)

    rank = dist.get_rank()
    world = dist.get_world_size()
    actual_cp = int(psm.get_world_size("cp"))
    actual_ep = int(psm.get_world_size("ep"))
    assert world == 8, f"Expected world_size=8, got {world}"
    assert actual_cp == world, f"Expected cp_size={world}, got {actual_cp}"
    assert actual_ep == int(cspec["ep_size"]), f"Actual EP mismatch: {actual_ep} != {cspec['ep_size']}"

    dev = torch.device("cuda", torch.cuda.current_device())
    out_dir = Path(args.out_dir) / args.run_id
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    pipeline = Magi2Pipeline(cfg)
    engine = pipeline.evaluator.inference_engine
    assert getattr(engine, "magi2_refiner", None) is None, "Refiner MUST NOT be loaded in Milestone-1"

    actual_text_enc_mode = str(engine._text_enc_mode.value)
    assert actual_text_enc_mode == expected_text_enc_mode, (
        f"Text encoder offload mode mismatch: engine._text_enc_mode={actual_text_enc_mode!r} != {expected_text_enc_mode!r}"
    )

    # Instrument real Qwen35TextEncoder.encode() on Rank 0 to prove live forward execution even on fixed prompt!
    live_text_encode_counter = {"count": 0}
    if rank == 0 and ie_mod._text_encoder_cache is not None:
        _orig_te_encode = ie_mod._text_encoder_cache.encode

        def _counted_te_encode(*enc_args: Any, **enc_kwargs: Any) -> Any:
            live_text_encode_counter["count"] += 1
            return _orig_te_encode(*enc_args, **enc_kwargs)

        ie_mod._text_encoder_cache.encode = _counted_te_encode

    # T1_bf16_fa2_ep8 LoRA SHA already verified during early CPU preflight above.

    if not hasattr(engine, "turbo_vae"):
        from inference.model.turbo_vaed import get_turbo_vaed
        engine.turbo_vae = get_turbo_vaed(
            engine.config.student_config, engine.config.student_ckpt, engine.device, weight_dtype=engine.dtype
        )
        OffloadUtils.setup(engine.turbo_vae, engine._vae_mode, engine.device)

    def all_gather_obj(obj: Any) -> list[Any]:
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, obj)
        return gathered

    # Capture strict pre-loop init baseline across all 8 ranks (NO fabricated 0s; fail closed if stats invalid!)
    torch.cuda.synchronize()
    dist.barrier()
    _init_st = torch.cuda.memory_stats(dev)
    _init_free, _init_tot = torch.cuda.mem_get_info(dev)
    _init_entry = build_init_alloc_entry(rank, _init_st, _init_free, _init_tot)
    init_baseline_all_ranks = all_gather_obj(_init_entry)
    bad_init = [e for e in init_baseline_all_ranks if not isinstance(e, dict) or e.get("telemetry_valid") is not True]
    if bad_init:
        if rank == 0:
            atomic_write_json(out_dir / "m1_init_telemetry_error.json", {"status": "HARD_FAIL_INIT_TELEMETRY_INVALID", "bad_entries": bad_init})
        raise RuntimeError(f"HARD_FAIL_INIT_TELEMETRY_INVALID: {bad_init}")
    init_cursor = {
        "retries": _init_entry["init_num_alloc_retries"],
        "ooms": _init_entry["init_num_ooms"],
    }

    # Continuous monotonic cursor: ONLY advances inside build_stage_mem_snapshot() after strict raw stats check!
    alloc_cursor = {"retries": init_cursor["retries"], "ooms": init_cursor["ooms"]}

    qkv_probe = install_qkv_exchange_branch_probe()
    core_module_shas = {
        "runner_py_sha256": sha256_file(Path(__file__).resolve()),
        "spec_py_sha256": sha256_file(Path(__file__).resolve().parent / "m1_e2e_spec.py"),
        "profile_utils_py_sha256": sha256_file(Path(__file__).resolve().parent / "m1_profile_utils.py"),
        "qkv_probe_py_sha256": sha256_file(Path(__file__).resolve().parent / "m1_qkv_exchange_probe.py"),
        "pre_ec_policy_py_sha256": sha256_file(Path(__file__).resolve().parent / "m1_pre_ec_policy.py"),
        "preview_data_proxy_sha256": sha256_file(Path(pdp_mod.__file__).resolve()),
        "inference_engine_sha256": sha256_file(Path(ie_mod.__file__).resolve()),
        "all_to_all_primitive_sha256": qkv_probe.modules["all_to_all_primitive"]["sha256"],
        "sm120_exchange_sha256": qkv_probe.modules["sm120_exchange"]["sha256"],
        "prompts_json_sha256": sha256_file(prompts_path),
        "config_json_sha256": sha256_file(Path(args.config)),
        "magi2_quant_runtime_patch_sha256": quant_mod_sha,
    }
    if args.m1_stab_540p_25req:
        run_kind = "m1_stab_540p_25req"
    elif args.dev_profile_540p_4req:
        run_kind = "dev_profile_540p_4req_non_target_hardware"
    elif args.dev_diag_540p_4req:
        run_kind = "dev_diag_540p_4req_non_target_hardware"
    elif args.dev_smoke_2req:
        run_kind = "dev_smoke_2req_non_target_hardware"
    else:
        run_kind = "m1_target_realtime"

    if rank == 0:
        write_preloop_plan(
            out_dir / "m1_run_plan_and_provenance.json",
            run_id=args.run_id,
            candidate_id=args.candidate_id,
            schedule=schedule,
            extra={
                "run_kind": run_kind,
                "gpu_rank0": torch.cuda.get_device_name(dev),
                "compute_capability": list(torch.cuda.get_device_capability(dev)),
                "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
                "allocator_coverage_scope": "continuous_request_loop_plus_collectives_init_baseline_and_final_reported_separately",
                "init_allocator_baseline_by_rank": init_baseline_all_ranks,
                "resolved_preview_load_dir": resolved_load_dir,
                "actual_topology": {"world_size": world, "cp_size": actual_cp, "ep_size": actual_ep},
                "offload_modes": {
                    "text_enc": actual_text_enc_mode,
                    "preview": str(engine._preview_mode.value),
                    "vae": str(engine._vae_mode.value),
                },
                "pre_text_enc_gc": pre_text_enc_gc,
            "video_audit_impl": video_audit_impl,
                "pre_text_enc_empty_cache": pre_text_enc_empty_cache,
                "post_text_enc_empty_cache": post_text_enc_empty_cache,
                "fuse_qkv_exchange": fuse_qkv_exchange,
                "qkv_exchange_modules": qkv_probe.modules,
                "candidate_spec": cspec,
                "provenance_audit": prov_audit,
                "core_module_shas": core_module_shas,
            },
        )
    dist.barrier()

    sig_t = torch.tensor(V2_8NFE_SIGMAS, device=dev, dtype=torch.float32)

    def sync_all() -> None:
        torch.cuda.synchronize()
        dist.barrier()

    def stage_mem_snapshot() -> dict[str, Any]:
        # Continuous delta from last checkpoint using strict raw stats validator (NO fabricated 0s!)
        st = torch.cuda.memory_stats(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        snap = build_stage_mem_snapshot(
            rank=rank,
            raw_stats=st,
            alloc_cursor=alloc_cursor,
            peak_alloc_bytes=torch.cuda.max_memory_allocated(dev),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(dev),
            driver_free_bytes=free_b,
            driver_total_bytes=total_b,
        )
        torch.cuda.reset_peak_memory_stats(dev)
        return snap

    post_ec_calls = {"count": 0}
    pre_ec_stats = make_pre_ec_stats()
    video_audit_stats = make_video_audit_stats(video_audit_impl)

    def encode_text_live(req: M1RequestSpec) -> tuple[torch.Tensor, str, int]:
        run_pre_text_enc_gc_and_optional_empty_cache(
            pre_text_enc_empty_cache,
            gc.collect,
            torch.cuda.empty_cache,
            pre_ec_stats,
            enabled_gc=pre_text_enc_gc,
        )
        before_cnt = live_text_encode_counter["count"]
        with torch.inference_mode():
            tf = engine.get_text_embedding(req.prompt_text)
            raw = tf.detach().float().cpu().contiguous().numpy().tobytes()
            sha = hashlib.sha256(raw).hexdigest()
        post_ec_calls["count"] += run_post_text_enc_empty_cache_if_enabled(
            engine._text_enc_mode == OffloadMode.ROUNDTRIP,
            post_text_enc_empty_cache,
            torch.cuda.empty_cache,
        )
        local_delta = live_text_encode_counter["count"] - before_cnt
        r0_deltas = all_gather_obj(local_delta if rank == 0 else None)
        live_calls = int(next(x for x in r0_deltas if x is not None))
        return tf, sha, live_calls

    def denoise_8nfe(req: M1RequestSpec, txt_feat: torch.Tensor) -> dict[str, Any]:
        gen = torch.Generator(device="cpu").manual_seed(req.seed)
        lat_init = torch.randn((1, engine.z_dim, req.t_prev_latent, req.latent_h, req.latent_w), generator=gen, dtype=torch.float32)
        aud_init = torch.randn((1, req.audio_latent_length, engine.audio_latent_dim), generator=gen, dtype=torch.float32)
        noise_meta = {
            "video_noise": _tensor_raw_meta(lat_init),
            "audio_noise": _tensor_raw_meta(aud_init),
        }
        lat = lat_init.to(dev)
        aud = aud_init.to(dev)
        fwd_cnt = 0
        step_ms: list[float] = []
        do_profile = bool(args.dev_profile_540p_4req and req.req_idx == 3)
        prof_invocations = 0
        prof_scope: str | None = None
        prof_budget_ok: bool | None = None
        prof_budget_errors: list[str] = []
        prof_artifact_report: dict[str, Any] | None = None

        if do_profile:
            from torch.profiler import ProfilerActivity, profile as torch_profile, record_function
            prof_dir = out_dir / "profile_req4"
            if rank == 0:
                prof_dir.mkdir(parents=True, exist_ok=True)
            dist.barrier()
            ev_starts = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
            ev_ends = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
            torch.cuda.synchronize()
            dist.barrier()
            t_prof_wall0 = time.perf_counter()
            prof_invocations = 1
            prof_scope = "preview_8nfe_only"
            with torch.inference_mode():
                with torch_profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                ) as prof:
                    for s in range(8):
                        with record_function(f"m1_step_{s}"):
                            ev_starts[s].record()
                            dt = sig_t[s + 1] - sig_t[s]
                            mi = make_single_branch_input(ModelInput, dev, lat, aud, txt_feat, float(sig_t[s].item()))
                            vv, va = engine.sampler.forward(mi)
                            fwd_cnt += 1
                            lat = lat + dt * vv.float()
                            aud = aud + dt * va.float()
                            ev_ends[s].record()
            torch.cuda.synchronize()
            wall_span_ms = (time.perf_counter() - t_prof_wall0) * 1000.0
            step_ms = [round(float(ev_starts[s].elapsed_time(ev_ends[s])), 2) for s in range(8)]

            # Export compact per-rank summary (ranks 0..7) & gzipped Chrome traces (rank 0 & rank 1 ONLY)
            summary_obj = extract_and_summarize_torch_profiler(
                prof, rank=rank, wall_span_ms=wall_span_ms, step_cuda_event_ms=step_ms
            )
            atomic_write_json(prof_dir / f"profile_summary_rank{rank}.json", summary_obj)
            if rank in (0, 1):
                raw_trace = prof_dir / f"trace_rank{rank}.json"
                prof.export_chrome_trace(str(raw_trace))
                gzip_file_and_remove_src(raw_trace, prof_dir / f"trace_rank{rank}.json.gz")
            dist.barrier()
            if rank == 0:
                b_ok, b_errs, b_rep = enforce_profile_artifact_budget(
                    prof_dir, expected_world=world, trace_ranks=(0, 1), max_bytes=MAX_PROFILE_ARTIFACT_BYTES
                )
            else:
                b_ok, b_errs, b_rep = None, None, None
            g_b = all_gather_obj((b_ok, b_errs, b_rep) if rank == 0 else None)
            prof_budget_ok, prof_budget_errors, prof_artifact_report = next(x for x in g_b if x is not None)
        else:
            with torch.inference_mode():
                for s in range(8):
                    if args.dev_diag_540p_4req:
                        torch.cuda.synchronize()
                        t_s0 = time.perf_counter()
                    dt = sig_t[s + 1] - sig_t[s]
                    mi = make_single_branch_input(ModelInput, dev, lat, aud, txt_feat, float(sig_t[s].item()))
                    vv, va = engine.sampler.forward(mi)
                    fwd_cnt += 1
                    lat = lat + dt * vv.float()
                    aud = aud + dt * va.float()
                    if args.dev_diag_540p_4req:
                        torch.cuda.synchronize()
                        step_ms.append(round((time.perf_counter() - t_s0) * 1000.0, 2))
        return {
            "video_latent": lat,
            "audio_latent": aud,
            "video_finite": bool(torch.isfinite(lat).all().item()),
            "audio_finite": bool(torch.isfinite(aud).all().item()),
            "forward_count": fwd_cnt,
            "profile_invocations": prof_invocations,
            "profile_scope": prof_scope,
            "profile_budget_ok": prof_budget_ok,
            "profile_budget_errors": prof_budget_errors,
            "profile_artifact_report": prof_artifact_report,
            "denoise_step_ms": step_ms if step_ms else None,
            "actual_sigmas": [float(x) for x in V2_8NFE_SIGMAS],
            "initial_noise_meta": noise_meta,
        }

    def decode_mux_all_ranks(req: M1RequestSpec, v_lat: torch.Tensor, a_lat: torch.Tensor) -> dict[str, Any]:
        with torch.inference_mode():
            t_v0 = time.perf_counter()
            OffloadUtils.maybe_load(engine.turbo_vae, engine._vae_mode, dev)
            try:
                frames_all, dec_v_fin, vae_native_frames = decode_vae_8gpu_parallel(
                    engine.turbo_vae, v_lat.to(torch.bfloat16), rank, world, dev
                )
            finally:
                OffloadUtils.maybe_offload(engine.turbo_vae, engine._vae_mode)
            torch.cuda.synchronize()
            dist.barrier()
            vae_decode_s = time.perf_counter() - t_v0

            if rank != 0:
                return {}

            t_a0 = time.perf_counter()
            aud_raw = engine.decode_audio(a_lat[0])
            torch.cuda.synchronize()
            audio_decode_s = time.perf_counter() - t_a0

            t_aa0 = time.perf_counter()
            aud_n2, aud_audit = normalize_and_audit_audio_pcm(aud_raw, FROZEN_AUDIO_SAMPLE_RATE)
            audio_audit_s = time.perf_counter() - t_aa0
            if not (dec_v_fin and aud_audit["audio_finite"]):
                return {
                    "decoded_video_finite": bool(dec_v_fin),
                    "decoded_audio_finite": bool(aud_audit["audio_finite"]),
                    "vae_native_frames": int(vae_native_frames),
                    "vae_decode_s": vae_decode_s,
                    "audio_decode_s": audio_decode_s,
                    "audio_audit_s": audio_audit_s,
                    "video_audit_s": 0.0,
                    "mux_write_fsync_s": 0.0,
                    "mux_breakdown_s": None,
                    "video_audit_meta": None,
                    "mp4_exists": False,
                    **aud_audit,
                }

            frames_exp = frames_all[:FROZEN_EXPORTED_VIDEO_FRAMES]
            t_va0 = time.perf_counter()
            vid_audit, vid_audit_meta = audit_video_frames_u8_dispatch(
                frames_exp, impl=video_audit_impl, stats=video_audit_stats
            )
            video_audit_s = time.perf_counter() - t_va0

            t_m0 = time.perf_counter()
            mp4_path = out_dir / f"{req.req_id}.mp4"
            mux_breakdown_s = write_mp4_with_audio_fsync(
                frames_exp, aud_n2, FROZEN_VIDEO_FPS, FROZEN_AUDIO_SAMPLE_RATE, mp4_path
            )
            mux_write_fsync_s = time.perf_counter() - t_m0

            return {
                "decoded_video_finite": True,
                "decoded_audio_finite": True,
                "vae_native_frames": int(vae_native_frames),
                "exported_video_frames": int(frames_exp.shape[0]),
                "vae_decode_s": vae_decode_s,
                "audio_decode_s": audio_decode_s,
                "audio_audit_s": audio_audit_s,
                "video_audit_s": video_audit_s,
                "mux_write_fsync_s": mux_write_fsync_s,
                "mux_breakdown_s": mux_breakdown_s,
                "video_audit_meta": vid_audit_meta,
                "mp4_exists": mp4_path.exists(),
                "mp4_path": str(mp4_path),
                **vid_audit,
                **aud_audit,
            }

    def post_verify_rank0(req: M1RequestSpec, local_out: dict[str, Any]) -> dict[str, Any]:
        mp4_path = Path(local_out["mp4_path"])
        return {
            "mp4_sha256": sha256_file(mp4_path),
            "stream_probe": probe_mp4_streams_pyav(mp4_path),
        }

    torch.cuda.reset_peak_memory_stats(dev)
    summary = run_m1_loop(
        schedule=schedule,
        journal_path=out_dir / "m1_attempts_journal.jsonl",
        rank=rank,
        sync_fn=sync_all,
        all_gather_fn=all_gather_obj,
        encode_text_fn=encode_text_live,
        denoise_fn=denoise_8nfe,
        decode_and_mux_fn=decode_mux_all_ranks,
        post_verify_fn=post_verify_rank0,
        stage_mem_fn=stage_mem_snapshot,
        allow_fixed_prompt=bool(args.dev_diag_540p_4req or args.dev_profile_540p_4req),
        multi_seed_prompt_reuse=bool(args.m1_stab_540p_25req),
        expected_world=world,
        expect_profile_req_idx=(3 if args.dev_profile_540p_4req else None),
        expected_video_audit_impl=video_audit_impl,
    )

    # Final post-loop cumulative allocator boundary snapshot across all 8 ranks (STRICT gate on batch exit!)
    # Coverage boundary ends at each rank's final snapshot below; post-snapshot gather/report/barrier/destroy are excluded.
    torch.cuda.synchronize()
    dist.barrier()
    _fin_st = torch.cuda.memory_stats(dev)
    _fin_free, _fin_tot = torch.cuda.mem_get_info(dev)
    final_alloc_all_ranks = all_gather_obj(
        build_final_alloc_entry(rank, _fin_st, init_cursor, _fin_free, _fin_tot)
    )

    summary["run_id"] = args.run_id
    summary["candidate_id"] = args.candidate_id
    summary["run_kind"] = run_kind
    summary["init_allocator_baseline_by_rank"] = init_baseline_all_ranks
    summary["final_allocator_totals_by_rank"] = final_alloc_all_ranks
    summary["resolved_preview_load_dir"] = resolved_load_dir
    post_ec_calls_by_rank = all_gather_obj(post_ec_calls["count"])
    exec_n = int(summary["denominators"]["executed"])
    want_post_ec = exec_n if (actual_text_enc_mode == "roundtrip" and post_text_enc_empty_cache) else 0
    if any(c != want_post_ec for c in post_ec_calls_by_rank):
        summary["aborted"] = True
        summary["abort_reason"] = f"post_text_enc_empty_cache_calls_mismatch:{post_ec_calls_by_rank}!=expected({want_post_ec})"
        summary["m1_all_pass"] = False
    qkv_branch_by_rank = all_gather_obj(qkv_probe.snapshot(rank))
    qkv_branch_gate = validate_qkv_exchange_branch_gate(
        fuse_qkv_exchange,
        qkv_branch_by_rank,
        expected_world=world,
        executed_requests=exec_n,
    )
    if not qkv_branch_gate["passed"]:
        summary["aborted"] = True
        if not summary.get("abort_reason"):
            summary["abort_reason"] = "qkv_exchange_branch_gate_failed:" + ";".join(qkv_branch_gate["reasons"])
        summary["m1_all_pass"] = False
    summary["fuse_qkv_exchange"] = fuse_qkv_exchange
    summary["qkv_exchange_branch_gate"] = qkv_branch_gate
    pre_ec_by_rank = all_gather_obj(snapshot_pre_ec_stats(rank, pre_ec_stats))
    pre_ec_gate = validate_pre_text_enc_ec_gate(
        pre_text_enc_empty_cache,
        pre_ec_by_rank,
        enabled_gc=pre_text_enc_gc,
        expected_world=world,
        executed_requests=exec_n,
    )
    if not pre_ec_gate["passed"]:
        summary["aborted"] = True
        if not summary.get("abort_reason"):
            summary["abort_reason"] = "pre_text_enc_empty_cache_gate_failed:" + ";".join(pre_ec_gate["reasons"])
        summary["m1_all_pass"] = False
    va_by_rank = all_gather_obj(video_audit_stats if rank == 0 else None)
    va_r0_stats = next((x for x in va_by_rank if x is not None), None)
    video_audit_gate = validate_video_audit_policy_gate(
        video_audit_impl,
        va_r0_stats,
        expected_executed=exec_n,
    )
    if not video_audit_gate["passed"]:
        summary["aborted"] = True
        if not summary.get("abort_reason"):
            summary["abort_reason"] = "video_audit_policy_gate_failed:" + ";".join(video_audit_gate["reasons"])
        summary["m1_all_pass"] = False
    summary["video_audit_impl"] = video_audit_impl
    summary["video_audit_policy_gate"] = video_audit_gate
    summary["pre_text_enc_gc"] = pre_text_enc_gc
    summary["pre_text_enc_empty_cache"] = pre_text_enc_empty_cache
    summary["pre_text_enc_empty_cache_gate"] = pre_ec_gate
    summary["post_text_enc_empty_cache"] = post_text_enc_empty_cache
    summary["post_text_enc_empty_cache_calls_by_rank"] = post_ec_calls_by_rank
    summary["offload_modes"] = {
        "text_enc": actual_text_enc_mode,
        "preview": str(engine._preview_mode.value),
        "vae": str(engine._vae_mode.value),
    }
    summary["actual_topology"] = {"world_size": world, "cp_size": actual_cp, "ep_size": actual_ep}
    summary["candidate_spec"] = cspec
    summary["provenance_audit"] = prov_audit
    summary["core_module_shas"] = core_module_shas

    ok = apply_final_allocator_gate(
        summary,
        final_alloc_all_ranks,
        expected_world=world,
        expected_planned=len(schedule),
        dev_mode=bool(args.dev_smoke_2req or args.dev_diag_540p_4req or args.dev_profile_540p_4req or args.m1_stab_540p_25req),
    )
    if not qkv_branch_gate["passed"] or not pre_ec_gate["passed"]:
        ok = False
    if not video_audit_gate["passed"]:
        ok = False
    if isinstance(summary.get("allocator_coverage_boundary"), dict):
        excl = list(summary["allocator_coverage_boundary"].get("excluded_post_final_snapshot", []))
        for _ex_item in ("qkv_branch_counts_all_gather_object", "pre_text_enc_ec_stats_all_gather_object", "video_audit_stats_all_gather_object"):
            if _ex_item not in excl:
                excl.append(_ex_item)
        summary["allocator_coverage_boundary"]["excluded_post_final_snapshot"] = excl

    if rank == 0:
        atomic_write_json(out_dir / "m1_summary.json", summary)
        print(
            f"[M1] run_id={args.run_id} kind={run_kind} ok={ok} aborted={summary['aborted']} final_gate={summary['final_allocator_gate']['status']}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
