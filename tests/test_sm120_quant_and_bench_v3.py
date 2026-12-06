"""CPU regression tests for SM120 online runtime additions:
1. bench_15s_waterfall_v4 fail-closed accounting, all-rank finite, audio NaN, and independent
   frozen-spec media gate (including 104-frame and 20s-both-stream counterexamples).
2. CPU FP64 torch.linalg.solve parity & latency regression vs FP32 for 2x2 and 3x3 DPM-Solver systems.
3. QUANT_FORMAT_VERSION contract matching MAGI-2-Preview-Quant.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import bench_15s_waterfall_v4 as v4
from inference.sm120_quant.format import QUANT_FORMAT_VERSION


def test_quant_format_version():
    assert QUANT_FORMAT_VERSION == "1.0"


def test_cpu_fp64_linalg_solve_parity_and_latency():
    torch.manual_seed(42)
    t0 = time.perf_counter()
    for n in (2, 3):
        for _ in range(50):
            A = torch.eye(n, dtype=torch.float32) * 2.0 + 0.1 * torch.randn(n, n)
            b = torch.randn(n, dtype=torch.float32)
            ref_fp32 = torch.linalg.solve(A, b)
            cpu_fp64 = torch.linalg.solve(A.cpu().double(), b.cpu().double()).to(dtype=torch.bfloat16)
            assert torch.isfinite(cpu_fp64).all()
            assert (cpu_fp64.float() - ref_fp32).abs().max().item() < 1e-2
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, f"100 tiny CPU solves too slow: {elapsed_ms:.2f}ms"


def test_bench_v4_fail_closed_and_counterexamples():
    # T1: exception preserves denominator
    warm = [
        {"iter": 1, "is_cold": False, "status": "completed", "e2e_wall_clock_ms": 16200.0, "redlines": {"qualified": True}},
        {"iter": 2, "is_cold": False, "status": "program_error", "error": "OOM", "e2e_wall_clock_ms": None, "redlines": {"qualified": False}},
    ]
    s = v4.summarize_attempts_v4(None, warm)
    assert s["counts"]["warm_attempts_executed"] == 2
    assert s["counts"]["warm_program_failures"] == 1
    assert s["counts"]["warm_qualified"] == 1

    # T2: rank 3 non-finite fails globally
    rstats = [v4.tensor_finite_stat(torch.ones(8)) for _ in range(8)]
    bad = torch.ones(8); bad[0] = float("nan")
    rstats[3] = v4.tensor_finite_stat(bad)
    agg = v4.aggregate_all_rank_finite(rstats)
    assert agg["finite"] is False and agg["bad_ranks"] == [3]

    # T3: Counterexample 1 (104 frames / 8.32s + 10.0s audio) MUST FAIL!
    sp_104 = {"video_frames": 104, "width": 448, "height": 256, "video_fps": 12.5,
              "video_stream_dur_s": 8.32, "audio_stream_dur_s": 10.00, "audio_sr": 44100, "audio_channels": 2}
    assert v4.evaluate_stream_spec_v4(104, sp_104, v4.SPEC_Q3_448x256_10S)["spec_pass"] is False

    # T4: Counterexample 2 (both streams 20.0s) MUST FAIL!
    sp_20s = {"video_frames": 250, "width": 448, "height": 256, "video_fps": 12.5,
              "video_stream_dur_s": 20.00, "audio_stream_dur_s": 20.00, "audio_sr": 44100, "audio_channels": 2}
    assert v4.evaluate_stream_spec_v4(250, sp_20s, v4.SPEC_Q3_448x256_10S)["spec_pass"] is False

    # T5: audio NaN fails closed
    frames = np.full((125, 8, 8, 3), 128, dtype=np.uint8)
    aud_nan = np.full((1000, 2), np.nan, dtype=np.float32)
    sp_ok = {"video_frames": 125, "width": 448, "height": 256, "video_fps": 12.5,
             "video_stream_dur_s": 10.00, "audio_stream_dur_s": 10.00, "audio_sr": 44100, "audio_channels": 2}
    red = v4.evaluate_redlines_v4(frames, aud_nan, {"video_latent": agg}, True, sp_ok, v4.SPEC_Q3_448x256_10S)
    assert red["qualified"] is False and red["hard_fail"] is True and red["audio_silent"] is True
