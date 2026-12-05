# MAGI-2 Preview · RTX PRO 6000 Blackwell

[简体中文](README.md) · **English**

MAGI-2 Preview on **8× NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (SM120)**. The fastest full 100+5-step run took **329.87 s** from model ready to saving a 10-second video with audio (`balanced` · FP8 MoE), down from **1158.25 s** for BF16, a **3.51× speedup**. Across full requests the highest precision-weighted warm preview MFU was **46.57%–46.82%** against an 80% target.

## Full requests and the official release

One request per configuration with the same public prompt, seed 42, 100 preview and 5 refiner steps. Output was 1920×1088, 249 frames at 25 fps with 44.1 kHz audio. Request timing starts after initialization and ends when the MP4 has been saved. Cold time includes checkpoint loading and can vary with the storage cache. Warm time is the last 99 steps averaged.

| Configuration | Ready request | Speedup vs BF16 | Cold start to exit | Warm s/step | Preview MFU |
|---|---:|---:|---:|---:|---:|
| Official SandAI release, 8× Hopper | Unreported | — | — | — | — |
| `baseline` · BF16 | 1,158.25 s | 1.00× | 1,298.00 s | 4.283 | 30.03%–30.18% |
| Quantized DiT + original decoder | 957.63 s | 1.21× | 1,057.54 s | 2.427 | 29.06%–29.33% |
| `latency` · CPU Qwen | 429.33 s | 2.70× | 496.32 s | 2.351 | 29.95%–30.11% |
| `latency --text-encoder roundtrip` | 380.08 s | 3.05× | 490.20 s | 2.352 | 29.94%–30.11% |
| `balanced` · FP8 MoE | 329.87 s | 3.51× | 490.53 s | 1.986 | 35.45%–35.65% |
| `balanced` · W8A8 projections + fixed reduction | 378.91 s | 3.06× | 550.38 s | 1.978 | 34.99%–35.19% |
| `mixed4` · NVFP4 MoE / W8A8 | 341.85 s | 3.39× | 484.94 s | 2.118 | 30.79%–30.98% |
| `mixed4` · INT8 QK and PV | 424.18 s | 2.73× | 563.90 s | 2.939 | 22.18%–22.32% |
| `mfu` · BF16 attention | 480.19 s | 2.41× | 549.76 s | 2.909 | 41.46%–41.69% |
| `mfu-parallel` · FA2 / FP8 MoE | 397.19 s | 2.92× | 532.45 s | 2.590 | 46.57%–46.82% |

SandAI’s repository, model card and research report provide the Hopper requirements and architecture details without a time for this request. The original FA3 and default MoE tile cannot run on SM120. The same-machine BF16 control keeps the upstream weights, sampler and CP8/EP8 layout, using FA2 with learned sinks, a BF16 MoE tile that fits SM120 shared memory, and the BF16 sparse refiner used in all runs. [SandAI GitHub](https://github.com/SandAI-org/MAGI-2-preview) · [Hugging Face](https://huggingface.co/sand-ai/MAGI-2-preview) · [SandAI Research](https://sand.ai/blog/magi-2-preview)

![Measured latency by pipeline stage, in seconds](assets/latency-stages.svg)

For weighted MFU, divide useful FLOPs at each precision by its dense peak, sum the ideal GPU-seconds and divide by measured GPU-seconds across the eight GPUs. The range reflects the TF32 and FP32 peak assumptions for operations with FP32 inputs. The 80% target uses the same definition. [MFU](docs/benchmark.md)

For `mfu-parallel` · FA2 / FP8 MoE, the highest preview-MFU configuration, weighting all preview and refiner forwards gives 41.91%–42.10%. Counting the same two DiTs’ useful matrix FLOPs over the full ready-to-MP4 interval gives 36.58%–36.75%. With that workload and precision mix, 80% preview MFU would require about 1.51 s/warm step. [DiT FLOPs](measurements/primary/highparallel_efficiency.json)

### Output quality

Each row compares the full clip to the BF16 control for the same prompt and seed.

| Configuration | Video SSIM | Audio PCM cosine |
|---|---:|---:|
| `latency --text-encoder roundtrip` | 0.8324 | 0.7195 |
| `balanced` · FP8 MoE | 0.8400 | 0.7909 |
| `balanced` · W8A8 projections + fixed reduction | 0.8443 | 0.7685 |
| `mixed4` · NVFP4 MoE / W8A8 | 0.8391 | 0.6727 |
| `mixed4` · INT8 QK and PV | 0.8451 | 0.7719 |
| `mfu-parallel` · FA2 / FP8 MoE | 0.8335 | 0.8032 |

[Raw runs](measurements/primary) · [Full-request stage timings](docs/results.md)

## Contribution of each optimization

Each run on the target server used the full 40-layer preview model, real weights and fixed synthetic text embeddings for three steps. The table reports the mean of the last two. Each row adds the named changes to the preceding row.

| Change added | Warm seconds per step | Time saved per step | Cumulative speedup |
|---|---:|---:|---:|
| Compatible BF16 baseline | 4.299 | — | 1.00× |
| Sage2 attention and FP8 routed MoE | 3.467 | 0.832 s | 1.24× |
| Skip empty expert heads and use FP8 transport | 3.026 | 0.442 s | 1.42× |
| FP8 video QKV and MoE split projections, fused pointwise ops | 2.429 | 0.597 s | 1.77× |
| Two-term BF16 mHC projections | 2.350 | 0.079 s | 1.83× |

In complete requests, the quantized DiT and communication changes brought the 100-step preview stage from 434.34 to 249.75 seconds. Adding two-term BF16 mHC brought it to 242.44 seconds. The time-tiled VAE reduced audio/video postprocessing from 523.42 to 24.72 seconds, saving 498.70 seconds. Changes tested together have one combined contribution. The full-request and three-step trials use different timing boundaries. [Raw step timings](measurements/primary/preview_ablation.json) · [Full requests and quality](docs/results.md)

### Parallelism and fusion on the target GPUs

Each row adds one change. All five runs used the same checkpoint, synthetic text embeddings, Sage2, FP8 experts, eight GPUs and fixed expert reduction order. The table averages the last two of three steps, using the slowest rank per forward. Latent comparisons cover every video and audio element after step three and use the preceding row as the reference.

| Added option | Warm s/step | Saved ms/step | Final video / audio |
|---|---:|---:|---|
| U8, one EP8 group | 2.3455 | — | Reference |
| Fuse QKV layout, packing and unpacking | 2.2990 | 46.5 | Bit-identical |
| U4×R2, CFG-aligned partition | 2.1938 | 105.3 | Relative L2 23.52% / 47.99% |
| Two EP4 expert replicas | 2.0245 | 169.3 | Bit-identical |
| Overlap shared experts with routing and expert compute | 1.9756 | 48.9 | Bit-identical |

Together these changes saved 369.9 ms/step. The attention layout changes the quantization blocks used by Sage2. A separate three-step run kept this parallel layout and used FA2 with BF16 projections, reaching 2.5893 s/step and 46.57%–46.82% weighted MFU. [Per-rank times and error](measurements/primary/transport_ablation.json) · [MFU breakdown](measurements/primary/high_mfu_parallel.json)

**Switching only expert precision.** FP8 and NVFP4 used the same row-wise W8A8 projections, Sage2, parallelism and fixed reduction order. Warm preview took **1.978 s/step** with FP8 and **2.118 s/step** with NVFP4 (7.1% slower). The 100-step preview took 205.82 / 218.95 s. Full requests took 378.91 / 341.85 s, including 57.71 / 8.09 s before preview. This interval lacks finer timing, which limits attribution of the full-request difference. [Paired clip metrics](measurements/primary/paired_mixed_precision_media.json)

**Switching only the attention core.** With NVFP4 experts and W8A8 projections, Sage2 (INT8 QK / FP8 PV) took 341.85 s and the INT8 QK/PV core took 424.18 s. Warm preview changed from 2.118 to 2.939 s/step. Against the same BF16 clip, video SSIM changed 0.8391 → 0.8451 and audio PCM cosine changed 0.6727 → 0.7719. [INT8 QK/PV](measurements/primary/strict4_quality.json)

### Isolating quantization and parallelism

| Matched comparison | Before → after | Effect and fidelity |
|---|---:|---|
| RTX PRO 6000, layer-2 routed MoE, BF16 → FP8 / NVFP4 | 17.280 → 9.739 / 14.850 ms | NVFP4 was 1.16× faster than BF16 with 3.56× smaller routed weights including scales. FP8 was fastest. |
| RTX PRO 6000, CPU → GPU Qwen, same CP8/EP8 and DiT kernels | 429.33 → 380.08 s/request | Saved 49.25 s per ready request. Cold start to exit was 496.33 → 490.20 s. |
| RTX 6000D, BF16, U8 → U4×R2 with CFG-aligned partitions | 6.156 → 5.560 s/warm step | Bit-identical complete video and audio latents after three steps |
| RTX 6000D, BF16, EP8 → two EP4 replicas, or two-chunk pipelining on EP8 | 6.158 → 5.619 / 5.929 s/warm step | Both paths matched both final latents bit for bit |
| RTX 6000D, low-latency preview, EP8 → EP4 → add shared-expert overlap | 3.626 → 3.391 → 3.282 s/warm step | EP4 saved 0.236 s, overlap saved a further 0.109 s |
| RTX 6000D, BF16 sparse refiner attention, longest tiles first | 143.671 → 129.071 ms/call | Identical outputs and LSE. Only tile launch order changed. |
| RTX 6000D, fuse the layout transform and FP8 QKV packing/unpacking | 12.650 → 11.348 ms/exchange | Eight ranks at model dimensions, bit-identical received tensors |

A separate 6000D factorial held U4×R2, two EP4 replicas, shared-expert overlap, reduction order and the Sage2 attention core fixed. Each cell is the mean of the last two of three complete 40-layer preview steps. The preset uses FP8 where eligible in QKV and BF16 for the output projection. Row-wise W8A8 covers both QKV and the output projection.

| Routed experts | Preset projections | W8A8 INT8 projections |
|---|---:|---:|
| FP8 | 2.9666 s/step | **2.9318 s/step** |
| NVFP4 | 3.1213 s/step | 3.0846 s/step |

W8A8 alone saved 35–37 ms/step. NVFP4 alone added 153–155 ms/step. Changing both produced final video/audio latent relative L2 of 33.42% / 34.38% against the top-left cell. Expert TP2 reduced GPU residency and increased warm latency on this PCIe system. Compare times within the stated hardware and scope. [Target GPU NVFP4](measurements/primary/nvfp4_experts.json) · [Attention and fidelity](docs/attention-parallel.md) · [Expert layouts, pipelining and memory](docs/expert-parallel.md) · [QKV exchange times](measurements/6000D/qkv_exchange.json) · [Refiner scheduling](measurements/6000D/refiner_schedule.json)

### Expert memory and offload

On 8× RTX 6000D with FP8 experts, BF16 transport, U4×R2, EP8 and fixed reduction order, resident experts used **48.795 GiB** at peak during denoising and took **5.187 s/step**. Removing only dummy-head storage (`--expert-offload trim-padding`) gave **32.084 GiB and 5.185 s/step**. Layerwise CPU prefetch (`--expert-offload prefetch`) gave **16.146 GiB and 6.325–6.589 s/step**. Memory is the highest PyTorch allocation across eight ranks. Both alternatives matched all final audio/video latents bit for bit at three steps. The fastest full-request measurements use resident experts. [Reproduction and per-rank data](docs/expert-offload.md)

## Installation

The benchmarks used Linux, Python 3.12, the CUDA 12.8 development toolkit, PyTorch 2.8.0+cu128 and FlashAttention 2.8.3. Make all eight SM120 GPUs visible, install FFmpeg and libsndfile on the host, and mount the complete MAGI-2 Preview checkpoint read-only. Run the following commands from the repository root.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt soundfile ninja wheel
python -m pip install --no-build-isolation flash-attn==2.8.3
```

The `latency`, `balanced` and `mixed4` presets use Sage2 CUDA kernels by default. Build the benchmarked revision in the same Python and CUDA environment.

```bash
TORCH_CUDA_ARCH_LIST=12.0 python -m pip install --no-build-isolation \
  'git+https://github.com/thu-ml/SageAttention.git@eed55afe8c3213a2e32a7d6aec150fd79d6e49f5'
```

The optional Sage3 NVFP4 experiments require an additional extension with learned attention sink support. The upstream Hopper container recipe is available in `Dockerfile.hopper`. [Sage3 build notes (Chinese)](docs/benchmark.md)

## Run

Set `MAGI2_CKPT_ROOT` to the mounted checkpoint directory. All presets use the model's standard inference entry point and default to the public sample prompt included in this repository. Each writes its clip to `output/<preset>/sample_000.mp4`.

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh baseline
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh balanced
bash scripts/run_sm120.sh mfu
```

For a fresh local checkpoint (roughly 307 GB), run `hf download sand-ai/MAGI-2-preview --local-dir ckpt` and set `export MAGI2_CKPT_ROOT="$PWD/ckpt"`. A mounted copy works directly.

Use `--prompt` or `--prompt-file` to change the input and `--output` to select an output directory. To inspect steady-state compute throughput and MFU from a recorded run, use the benchmark summary script.

```bash
python bench/summarize.py measurements/primary/highfull_metrics.json
```

## Select quantization and parallelism

`balanced` uses Ulysses×Ring two-dimensional sequence parallelism (USP) on eight GPUs, with U=4, R=2 and two EP4 expert replicas. It aligns attention with the CFG branches when sequence lengths permit. The shared experts run concurrently with the routed branch. QKV dispatch fuses the layout transform with FP8 packing and writes contiguous outputs while unpacking. The refiner schedules the longest key traversals first. The text encoder runs on GPU and returns to CPU between stages.

`mfu-parallel` uses the same eight-GPU layout and shared-expert overlap with BF16 preview attention and projections, FP8 experts and FP32 mHC inputs. Run `bash scripts/run_sm120.sh mfu-parallel` to select it.

`mixed4` keeps the parallel layout of `balanced` and uses native NVFP4 **W4A4** for the routed gate, up and down projections. Each group of 16 elements shares an E4M3 scale. Each expert also has one global FP32 weight scale for the packed gate/up weights and one for down. Routing and top-k scores remain FP32. The attention QKV and output projections use INT8 W8A8. Sage2 uses INT8 for QK and FP8 for PV. Pass `--attention int8-qk-pv` for INT8 operands in both attention matrix products with FP32 softmax normalization and learned-sink correction. These quantization options apply to the preview model. Refiner attention runs in BF16. Build the native library with CUDA 12.8 and CUTLASS v4.1.0.

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/NVIDIA/cutlass.git
mkdir -p build
bash inference/flash_mh_moe/build_nvfp4.sh cutlass build/libmagi_nvfp4.so
export MAGI2_NVFP4_LIBRARY="$PWD/build/libmagi_nvfp4.so"
bash scripts/run_sm120.sh mixed4
```

Change the expert format, projection precision, attention core, Ulysses group size, expert layout, communication pipeline or text placement independently. For example, run FP8 experts with W8A8 projections and a BF16 attention core, or try EP4×TP2 to reduce expert weight residency. See `bash scripts/run_sm120.sh --help` for the supported options.

```bash
bash scripts/run_sm120.sh balanced --attn-proj int8-row --fixed-combine 1 --output output/fp8-w8a8
bash scripts/run_sm120.sh mixed4 --attention int8-qk-pv --output output/nvfp4-int8-core
bash scripts/run_sm120.sh balanced --moe fp8 --attn-proj int8-row --attention fa2 --output output/fp8-fa2
bash scripts/run_sm120.sh balanced --ep ep4-tp2 --output output/ep4-tp2
```

## Source and license

This implementation is based on SandAI's MAGI-2 Preview commit `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61` and includes the SM120 kernels and PyTorch 2.8 eager-mode compatibility changes. The code is licensed under Apache-2.0. Model weights are distributed separately. [Upstream source](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [Upstream README](README.upstream.md) · [Model weights](https://huggingface.co/sand-ai/MAGI-2-preview) · [License](LICENSE)
