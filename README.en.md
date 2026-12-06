# MAGI-2 Preview · RTX PRO 6000 Blackwell (SM120)

[简体中文](README.md) · **English**

End-to-end inference optimizations for MAGI-2 Preview on **8× NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (SM120)**, covering DiT kernels, quantization, 2D sequence/expert parallelism, fused communication, refiner scheduling, text encoding, and tiled VAE decoding.

On the fixed public prompt (`assets/sample_000.txt`), seed 42, **10-second 1080p video with audio** (1920×1088, 249 frames at 25 fps, 44.1 kHz audio, 100 preview + 5 refiner steps):
- Compared with the same-machine BF16 baseline (**1,158.25 s**), the recommended **`balanced`** preset (FP8 MoE + Sage2 + full parallelism and system optimizations) completes a ready-to-MP4 request in **329.87 s**, a **3.51× speedup** (warm preview step **4.283 → 1.986 s/step**).
- Keeping attention and dense projections in BF16, **`usp-ep4-bf16`** (FA2 BF16 + FP8 MoE) finishes in **397.19 s** (**2.92× speedup**), achieves the highest audio PCM cosine (**0.8032**), and reaches **46.57%–46.82%** precision-weighted warm preview MFU against an 80% target.

---

## 1. Summary: Near-Lossless & Bit-Exact Tiers on 8× RTX PRO 6000

| Fidelity tier | Configuration | Ready request | Speedup vs BF16 | Warm preview | Output vs BF16 | Best for |
|---|---|---:|---:|---:|---|---|
| **Practical near-lossless (Fastest)** | **`balanced`** (FP8 MoE + Sage2 + FP8 proj/wire + U4×R2 CFG + 2×EP4 + overlap + tiled VAE + GPU Qwen) | **329.87 s** | **3.51×** | **1.986 s/step** | Video SSIM **0.8400** / PSNR 20.99 dB<br>Audio cosine **0.7909** | **Default recommendation** — lowest latency with top-tier visual & audio quality |
| **Conservative high-fidelity (BF16 Attn/Proj)** | **`usp-ep4-bf16`** (BF16 FA2 + BF16 proj + FP32 mHC + FP8 experts/wire only + fixed reduction + 2D parallel) | **397.19 s** | **2.92×** | **2.590 s/step** | Video SSIM **0.8335** / PSNR 19.99 dB<br>Audio cosine **0.8032** (best) | No attention/projection quantization; highest weighted MFU (46.6%–46.8%) |
| **Strict bit-exact (Pure BF16 DiT)** | BF16 wire + tuned BF16 MoE + fixed reduction + `exact-tree` + shared overlap (CP8/EP8 on primary) | *Full 100+5 unmeasured* | *1.23× warm step* | **3.489 s/step**<br>(vs 4.299) | **Bit-identical 2.75M video + 16K audio latents after 3 steps** | Exact numerical verification (refiner scheduling and BF16 U4×R2 / 2×EP4 are also bit-exact) |

---

## 2. Rendered Output Comparison vs BF16 Baseline

### 1. Keyframe Comparison & Full Rendered Clips

Four representative frames extracted directly from the measured 1080p MP4 outputs (same prompt, seed 42):

![Keyframe comparison across configurations vs BF16 baseline](assets/output-comparison.jpg)

- **Synchronized 2×2 comparison video (with audio)**: [Watch / download `magi2-sm120-2x2-comparison.mp4`](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-sm120-2x2-comparison.mp4) (`baseline` / `usp-ep4-bf16` / `balanced` / `mixed4`)
- **Full 1080p MP4 outputs (with 44.1 kHz audio)**:
  [baseline (BF16)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-bf16.mp4) ·
  [usp-ep4-bf16 (FA2+FP8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-highparallel.mp4) ·
  [balanced (Sage2+FP8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-balanced.mp4) ·
  [balanced + W8A8](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-balanced8.mp4) ·
  [mixed4 (NVFP4)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-mixed4.mp4) ·
  [strict4 (NVFP4+INT8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-strict4.mp4)

> **Interpreting clip metrics**: Over 100+5 diffusion steps, tiny rounding or default MoE atomic-reduction order differences accumulate into subtle pose/timing shifts even when 87.25% of matrix FLOPs remain BF16 (`usp-ep4-bf16` SSIM `0.8335`), while visual fidelity remains tightly matched. Replaying the exact same latent through the time-tiled VAE alone gives **SSIM 0.9942 / PSNR 50.56 dB**. In contrast, NVFP4 routed experts (`mixed4`) noticeably degrade audio PCM cosine to `0.6727`, whereas FP8 schemes (`balanced` `0.7909`, `usp-ep4-bf16` `0.8032`) preserve audio fidelity much better.

### 2. Full-Request Stage Timings, MFU & Quality

All rows were measured on the primary **8× RTX PRO 6000 Blackwell Server Edition** server (ready-to-MP4 request wall time; cold start includes model loading and varies with storage cache; warm s/step averages the last 99 steps).

| Configuration | Ready request | Speedup | Cold start | Pre-preview | Preview 100 steps | Warm s/step | Refiner 5 steps | VAE / post | Preview MFU | Video SSIM / PSNR | Audio cosine / L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official SandAI release (8× Hopper) | Unreported | — | — | — | — | — | — | — | — | — | — |
| `baseline` · BF16 (CP8/EP8) | 1,158.25 s | 1.00× | 1,298.00 s | 104.11 s | 434.34 s | 4.283 | 89.59 s | 523.70 s | 30.03%–30.18% | Reference | Reference |
| Quantized DiT + original decoder | 957.63 s | 1.21× | 1,057.54 s | 90.15 s | 249.75 s | 2.427 | 89.72 s | 523.42 s | 29.06%–29.33% | 0.8438 / 21.02 dB | 0.700 / 0.787 |
| `latency` · CPU Qwen | 429.33 s | 2.70× | 496.32 s | 68.02 s | 242.44 s | 2.351 | 89.59 s | 24.72 s | 29.95%–30.11% | 0.8382 / 20.99 dB | 0.6285 / 0.878 |
| `latency --text-encoder roundtrip` | 380.08 s | 3.05× | 490.20 s | 19.13 s | 242.60 s | 2.352 | 89.25 s | 24.72 s | 29.94%–30.11% | 0.8324 / 20.79 dB | 0.7195 / 0.825 |
| **`balanced` · FP8 MoE** | **329.87 s** | **3.51×** | **490.53 s** | **8.08 s** | **206.15 s** | **1.986** | **85.70 s** | **25.00 s** | **35.45%–35.65%** | **0.8400 / 20.99 dB** | **0.7909 / 0.626** |
| `balanced` · W8A8 + fixed reduction* | 378.91 s* | 3.06×* | 550.38 s | 57.71 s* | **205.82 s** | **1.978** | 85.49 s | 24.72 s | 34.99%–35.19% | 0.8443 / 21.19 dB | 0.7685 / 0.685 |
| `mixed4` · NVFP4 MoE / W8A8 | 341.85 s | 3.39× | 484.94 s | 8.09 s | 218.95 s | 2.118 | 85.62 s | 24.61 s | 30.79%–30.98% | 0.8391 / 20.62 dB | 0.6727 / 0.799 |
| `mixed4` · INT8 QK and PV | 424.18 s | 2.73× | 563.90 s | 7.71 s | 301.93 s | 2.939 | 85.45 s | 24.42 s | 22.18%–22.32% | 0.8451 / 20.72 dB | 0.7719 / 0.709 |
| `mfu` · BF16 attention (CP8/EP8) | 480.19 s | 2.41× | 549.76 s | 63.43 s | 298.21 s | 2.909 | 89.62 s | 24.47 s | 41.46%–41.69% | 0.8283 / 20.50 dB | 0.777 / 0.723 |
| **`usp-ep4-bf16` · FA2 / FP8 MoE** | **397.19 s** | **2.92×** | **532.45 s** | **15.57 s** | **266.24 s** | **2.590** | **85.67 s** | **24.60 s** | **46.57%–46.82%** | **0.8335 / 19.99 dB** | **0.8032 / 0.642** |

> *Note: `balanced + W8A8 + fixed reduction` was slightly faster in the 100-step preview stage (205.82 s vs 206.15 s). The extra ~49 s occurred before preview (57.71 s vs 8.08 s) and cannot be attributed to expert or projection kernels.

![Measured latency by pipeline stage, in seconds](assets/latency-stages.svg)

SandAI's repository, model card and research report specify Hopper and do not report a time for this request. Upstream FA3 and the default MoE tile cannot run directly on SM120. The same-machine BF16 control keeps the upstream weights, sampler and CP8/EP8 layout, using FA2 with learned sinks, an SM120-compatible BF16 MoE tile, and the shared BF16 sparse refiner. [SandAI GitHub](https://github.com/SandAI-org/MAGI-2-preview) · [Hugging Face](https://huggingface.co/sand-ai/MAGI-2-preview) · [SandAI Research](https://sand.ai/blog/magi-2-preview)

Precision-weighted MFU divides useful FLOPs at each precision by its dense peak, sums ideal GPU-seconds, and divides by measured GPU-seconds across the eight GPUs (range reflects TF32 vs FP32 peak assumptions for FP32-input ops). [MFU notes](docs/benchmark.md) · For `usp-ep4-bf16`, weighting all preview + refiner forwards gives **41.91%–42.10%**; over the full ready-to-MP4 wall time it is **36.58%–36.75%**; reaching 80% preview MFU on that precision mix requires ~1.51 s/warm step. [DiT FLOPs](measurements/primary/highparallel_efficiency.json) · [Raw runs](measurements/primary) · [Stage timings](docs/results.md)

---

## 3. Breakdown of Each Optimization

### 1. End-to-End Pipeline Breakdown (`baseline` 1,158.25 s → `balanced` 329.87 s, saving 828.38 s)

| Stage / Optimization | Before → After | Saved | Share of total gain | Fidelity |
|---|---|---:|---:|---|
| **1. Time-tiled VAE decode** (`MAGI2_SM120_VAE=chunked`) | 523.70 → 25.00 s | **498.70 s** | **60.2%** | **Near-lossless** (SSIM 0.9942 / PSNR 50.56 dB on matched latent replay; 0.196% Conv3d rel L2). Avoids cuDNN fallback above 32-bit element indexing. |
| **2. Preview 100-step DiT** (kernels + quant + comm + parallelism) | 434.34 → 206.15 s | **228.19 s** | **27.5%** | Configurable (`usp-ep4-bf16` keeps BF16 attn/proj and saves 168.10 s). |
| **3. GPU text encoder + staged weight loading** (`roundtrip` + `stage-weights`) | 104.11 → 8.08 s | **96.03 s** | **11.6%** | **Lossless**. Isolating CPU→GPU Qwen alone saved **49.25 s** (429.33 → 380.08 s). |
| **4. Refiner sparse attention longest-first schedule** (`longest-first`) | 89.59 → 85.70 s | **3.89 s** | **0.5%** | **Bit-exact** (changes tile launch order only; identical output and LSE). |

### 2. Preview DiT Ablation Round 1: Kernels & Base Communication (Primary 8× RTX PRO 6000)

Full 40-layer preview, real weights, fixed synthetic text embeddings, mean of steps 2–3; each row adds onto the preceding row:

| Change added | Warm s/step | Saved/step | Cumulative | Mechanism & fidelity |
|---|---:|---:|---:|---|
| Compatible BF16 baseline (CP8/EP8) | 4.299 | — | 1.00× | FA2 + compatible BF16 MoE tile + BF16 comm |
| **Sage2 attention + FP8 routed MoE** | 3.467 | **-0.832 s** | 1.24× | Main compute speedup (primary ops: attn 31.11→19.27 ms, L2 MoE 21.54→10.01 ms); mild quant error |
| **Skip empty expert heads (`EP=active`) + FP8 wire (`EXCHANGE=fp8`)** | 3.026 | **-0.442 s** | 1.42× | Drops 12→16 padded dummy-head traffic (**bit-exact**); E4M3 + per-head scale halves Ulysses/EP bytes |
| **FP8 video QKV / MoE split proj + fused pointwise ops** | 2.429 | **-0.597 s** | 1.77× | FP8 on large video GEMMs (QKV 2.118→1.317 ms), BF16 on small modalities; fused SwiGLU7 / RMSNorm / RoPE |
| **Two-term BF16 mHC projections (`MHC=bf16x2`)** | 2.350 | **-0.079 s** | 1.83× | Dual-BF16 decomposition of narrow FP32 mHC; modest gain with small perturbation (disabled in `usp-ep4-bf16`) |

[Raw step timings](measurements/primary/preview_ablation.json)

### 3. Preview DiT Ablation Round 2: 8-GPU Parallelism, Fused Exchange & Overlap (Primary 8× RTX PRO 6000)

Fixed real checkpoint, Sage2, FP8 experts, 8 GPUs, and fixed expert reduction order; one switch added per row (total **-369.9 ms/step**):

| Added option | Warm s/step | Saved/step | 3-step video / audio vs previous | Mechanism |
|---|---:|---:|---|---|
| Anchor: U8, single EP8 group | 2.3455 | — | Reference | — |
| **Fuse QKV layout, FP8 packing & unpacking** | 2.2990 | **-46.5 ms** | **Bit-identical** | Removes intermediate copies & kernel launches around Ulysses exchange |
| **U4×R2 2D sequence parallel, CFG-aligned** | 2.1938 | **-105.3 ms** | Rel L2 23.52% / 47.99% under Sage2 (*bit-identical under BF16*) | Moves 784 boundary tokens so each 4-GPU group runs a full CFG branch; Sage2 quant blocks change with layout |
| **Two EP4 expert replicas (`EP=replica4`)** | 2.0245 | **-169.3 ms** | **Bit-identical** | Eliminates cross-group expert all-to-all & dummy-rank imbalance (~45 GiB/GPU in FP8) |
| **Overlap shared experts with routed comm/compute** | 1.9756 | **-48.9 ms** | **Bit-identical** | Runs shared experts on a secondary CUDA stream concurrently with routed MoE |

[Per-rank times and error](measurements/primary/transport_ablation.json) · Keeping this parallel layout with BF16 FA2 and BF16 projections measured **2.5893 s/step** and **46.57%–46.82%** weighted MFU ([MFU breakdown](measurements/primary/high_mfu_parallel.json)).

### 4. Precision Trade-offs & Takeaways (Primary 8× RTX PRO 6000)

- **FP8 vs NVFP4 routed experts**: With identical row-wise W8A8 projections, Sage2, parallelism and fixed reduction, FP8 ran at **1.978 s/step** vs NVFP4 at **2.118 s/step** (**7.1% slower**; 100 steps 205.82 vs 218.95 s). On primary layer-2 MoE: BF16 **17.280 ms** → FP8 **9.739 ms** / NVFP4 **14.850 ms** (NVFP4 is 1.16× faster than BF16 with 3.56× smaller weights+scales, but dynamic packing overhead makes it slower than FP8 while lowering audio cosine 0.7685 → 0.6727). [NVFP4 experts](measurements/primary/nvfp4_experts.json) · [Paired clip metrics](measurements/primary/paired_mixed_precision_media.json)
- **Sage2 vs INT8 QK/PV vs BF16 FA2**: Under NVFP4 experts + W8A8 projections, switching Sage2 to INT8 QK/PV slowed warm preview from **2.118 → 2.939 s/step** (341.85 → 424.18 s). Although audio cosine improved from 0.6727 to 0.7719, `usp-ep4-bf16` (BF16 FA2 + FP8 MoE) is both faster (2.590 s/step) and higher audio fidelity (0.8032). [INT8 QK/PV](measurements/primary/strict4_quality.json)
- **CPU vs GPU Qwen (isolated)**: Switching only `--text-encoder roundtrip` on identical CP8/EP8 kernels reduced ready request latency **429.33 → 380.08 s** (**-49.25 s**; cold start 496.32 → 490.20 s).

### 5. Isolated Controls & Expert Offload on Secondary Server (8× RTX 6000D)

Controlled single-factor checks on a separate **8× RTX 6000D (SM120)** server (not directly comparable to primary wall times):

| 6000D matched comparison | Before → After | Fidelity & takeaway |
|---|---:|---|
| BF16, U8 → U4×R2 CFG-aligned | 6.156 → 5.560 s/warm step (-9.7%) | **Bit-identical** 3-step video & audio latents |
| BF16, EP8 → 2×EP4 replicas / EP8 2-chunk pipeline | 6.158 → 5.619 / 5.929 s/warm step | Both **bit-identical**; EP4×TP2 slowed to 6.280 s on PCIe |
| Low-latency preview, EP8 → EP4 → +shared overlap | 3.626 → 3.391 → 3.282 s/warm step | EP4 saved 0.236 s; overlap saved 0.109 s |
| BF16 sparse refiner attention, longest tiles first | 143.671 → 129.071 ms/call | **Bit-identical** outputs and LSE |
| Fused FP8 QKV layout + pack/unpack | 12.650 → 11.348 ms/exchange | **Bit-identical** received tensors |
| 2×2 factorial (FP8/NVFP4 × preset/W8A8, U4×R2+2×EP4) | FP8: 2.967 → **2.932**; NVFP4: 3.121 → 3.085 s/step | W8A8 saves 35–37 ms/step; NVFP4 adds 153–155 ms/step |

**Expert memory & offload (8× RTX 6000D, FP8 experts, BF16 wire, U4×R2, EP8, fixed reduction)**:
- Resident experts: **48.795 GiB** peak, **5.187 s/step**
- `--expert-offload trim-padding` (drop dummy-head allocations): **32.084 GiB**, **5.185 s/step** (**zero latency cost, bit-identical**)
- `--expert-offload prefetch` (layerwise CPU prefetch): **16.146 GiB**, **6.325–6.589 s/step** (**bit-identical**, for memory-constrained setups)

[Attention & fidelity](docs/attention-parallel.md) · [Expert layouts, pipelining & memory](docs/expert-parallel.md) · [Expert offload](docs/expert-offload.md) · [QKV exchange](measurements/6000D/qkv_exchange.json) · [Refiner scheduling](measurements/6000D/refiner_schedule.json)

---

## 4. Installation

Verified on Linux, Python 3.12, CUDA 12.8 toolkit, PyTorch 2.8.0+cu128 and FlashAttention 2.8.3, with eight visible SM120 GPUs, FFmpeg, libsndfile, and a read-only mount of the MAGI-2 Preview checkpoint.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt soundfile ninja wheel
python -m pip install --no-build-isolation flash-attn==2.8.3
```

`latency`, `balanced`, and `mixed4` use Sage2 CUDA kernels by default:

```bash
TORCH_CUDA_ARCH_LIST=12.0 python -m pip install --no-build-isolation \
  'git+https://github.com/thu-ml/SageAttention.git@eed55afe8c3213a2e32a7d6aec150fd79d6e49f5'
```

Optional Sage3 NVFP4 experiments require an additional learned-sink extension; see [benchmark notes (Chinese)](docs/benchmark.md). The upstream Hopper container recipe is in `Dockerfile.hopper`.

## 5. Run

Point `MAGI2_CKPT_ROOT` to the checkpoint directory. Each preset uses the standard inference entry point and writes `output/<preset>/sample_000.mp4`.

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh balanced      # Recommended: fastest (329.87 s, 3.51×)
bash scripts/run_sm120.sh usp-ep4-bf16  # Conservative: BF16 Attn + FP8 MoE (397.19 s, 2.92×)
bash scripts/run_sm120.sh baseline      # BF16 compatible baseline (1,158.25 s)
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh mfu
```

To download a local copy (~307 GB): `hf download sand-ai/MAGI-2-preview --local-dir ckpt` and `export MAGI2_CKPT_ROOT="$PWD/ckpt"`. Use `--prompt`, `--prompt-file`, and `--output` to customize inputs/outputs. Summarize recorded runs with:

```bash
python bench/summarize.py measurements/primary/highparallel_metrics.json
```

## 6. Selecting Quantization and Parallelism

- **`balanced`**: 8-GPU Ulysses×Ring 2D sequence parallelism (U=4, R=2, CFG-aligned when lengths permit), two EP4 expert replicas, shared-expert overlap, fused FP8 QKV dispatch/unpack, longest-first refiner scheduling, and GPU roundtrip text encoding.
- **`usp-ep4-bf16`**: Same 8-GPU parallel layout and overlap with BF16 preview attention/projections, FP32 mHC operands, FP8 routed experts/wire, and fixed expert reduction order.
- **`mixed4`**: Uses `balanced` parallelism with native NVFP4 **W4A4** routed gate/up/down projections (16-element E4M3 block scales + per-expert FP32 global scales; FP32 routing), INT8 W8A8 attention projections, and Sage2 (or `--attention int8-qk-pv`). Quantization applies to preview only; refiner stays BF16. Build with CUDA 12.8 and CUTLASS v4.1.0:

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/NVIDIA/cutlass.git
mkdir -p build
bash inference/flash_mh_moe/build_nvfp4.sh cutlass build/libmagi_nvfp4.so
export MAGI2_NVFP4_LIBRARY="$PWD/build/libmagi_nvfp4.so"
bash scripts/run_sm120.sh mixed4
```

All flags can be overridden independently (see `bash scripts/run_sm120.sh --help`):

```bash
bash scripts/run_sm120.sh balanced --attn-proj int8-row --fixed-combine 1 --output output/fp8-w8a8
bash scripts/run_sm120.sh mixed4 --attention int8-qk-pv --output output/nvfp4-int8-core
bash scripts/run_sm120.sh balanced --moe fp8 --attn-proj int8-row --attention fa2 --output output/fp8-fa2
bash scripts/run_sm120.sh balanced --ep ep4-tp2 --output output/ep4-tp2
```

### 6.1 Integration Overview: Distill LoRA and Offline Quantization Repositories

When combining this runtime with **8-NFE step-distilled LoRA** and **offline low-precision quantization (NVFP4 / FP8)**, note the three-repository responsibilities and current boundaries below (this is an integration overview rather than a published drop-in 8-NFE CLI preset):

1. **Download and merge the 8-NFE LoRA (Python API)**: Fetch [`feifeibear/MAGI-2-Preview-Distill-LoRA`](https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA) from Hugging Face and merge via the single official Python helper `magi2_distill.merge_lora` (`merge_lora_into_base_model` / `merge_lora_into_state_dict`; no standalone CLI entry point) in [`MAGI-2-Preview-Distill`](https://github.com/feifeibear/MAGI-2-Preview-Distill). Do not duplicate merge logic here. Exporting merged weights to a full sharded BF16 checkpoint directory for offline quantization is an explicit step.
2. **Offline quantization & packing (optional)**: Run [`MAGI-2-Preview-Quant`](https://github.com/feifeibear/MAGI-2-Preview-Quant) on a base or exported merged BF16 directory (`QUANT_FORMAT_VERSION = "1.0"`).
3. **Online runtime boundaries (important)**:
   - **Merging LoRA does NOT automatically switch the presets above to single-branch 8-NFE**: the `main` presets (`balanced`, `usp-ep4-bf16`, `mixed4`, etc.) remain standard 100+5 step CFG runs; 8-NFE inference additionally requires an explicit single-branch (no-CFG) Euler sampler using the frozen 9-knot `get_8nfe_sigmas(shift=7.0)` schedule.
   - **Loading offline-packed `MAGI-2-Preview-Quant` checkpoints**: Experimental online loader support is staged in [Draft PR #1](https://github.com/feifeibear/MAGI-2-Preview-SM120/pull/1) and remains unmerged pending full quality and regression validation.

## 7. Source and License

Based on SandAI's MAGI-2 Preview commit `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61` with SM120 kernels and PyTorch 2.8 eager compatibility updates. Licensed under Apache-2.0; model weights are distributed separately. [Upstream source](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [Upstream README](README.upstream.md) · [Model weights](https://huggingface.co/sand-ai/MAGI-2-preview) · [License](LICENSE)
