# MAGI-2 Preview · RTX PRO 6000 Blackwell

[简体中文](README.md) · **English**

MAGI-2 Preview on **8× NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (SM120)**. The fastest full 100+5-step run generated a 10-second video with audio in **329.87 s** (`balanced` · FP8 MoE), **down from a 1158.25 s BF16 baseline** for a **3.51× speedup**. The highest precision-weighted warm preview MFU was **41.46%–41.69%** against an 80% target.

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
| `mixed4` · NVFP4 MoE / W8A8 | 341.85 s | 3.39× | 484.94 s | 2.118 | 30.79%–30.98% |
| `mfu` · BF16 attention | 480.19 s | 2.41× | 549.76 s | 2.909 | 41.46%–41.69% |

SandAI’s repository, model card and research report provide the Hopper requirements and architecture details without a time for this request. The original FA3 and default MoE tile cannot run on SM120. The same-machine BF16 control keeps the upstream weights, sampler and CP8/EP8 layout, using FA2 with learned sinks, a BF16 MoE tile that fits SM120 shared memory, and the BF16 sparse refiner used in all runs. [SandAI GitHub](https://github.com/SandAI-org/MAGI-2-preview) · [Hugging Face](https://huggingface.co/sand-ai/MAGI-2-preview) · [SandAI Research](https://sand.ai/blog/magi-2-preview)

Full-clip quality against BF16 (one sample). `latency --text-encoder roundtrip` SSIM 0.8324, PCM cosine 0.7195. `balanced` · FP8 MoE SSIM 0.8400, PCM cosine 0.7909. `mixed4` · NVFP4 MoE / W8A8 SSIM 0.8391, PCM cosine 0.6727. [Raw runs](measurements/primary) · [Earlier video and fidelity results](docs/results.md)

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

The `latency` preset also uses SageAttention CUDA kernels. Build the benchmarked revision in the same Python and CUDA environment.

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

Use `--prompt` or `--prompt-file` to change the input and `--output` to select an output directory. To inspect steady-state compute throughput and MFU from a recorded run, use the benchmark summary script.

```bash
python bench/summarize.py measurements/primary/highfull_metrics.json
```

## Select quantization and parallelism

`balanced` uses eight GPUs, Ulysses 4 × 2 with CFG-aligned attention where sequence lengths permit, and two EP4 replicas. The shared experts run concurrently with the routed branch. QKV dispatch fuses the layout transform with FP8 packing and writes contiguous outputs while unpacking. The refiner schedules the longest key traversals first. The text encoder runs on GPU and returns to CPU between stages.

`mixed4` additionally uses native NVFP4 **W4A4** for the routed gate, up and down projections. A group of 16 elements shares an E4M3 scale. Routing and top-k scores remain FP32. The attention QKV and output projections use INT8 W8A8. Sage2 uses INT8 for QK and FP8 for PV. Pass `--attention int8-qk-pv` for INT8 operands in both attention matrix products. These quantization options apply to the preview model. Refiner attention runs in BF16. Build the native library with CUDA 12.8 and CUTLASS v4.1.0.

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/NVIDIA/cutlass.git
mkdir -p build
bash inference/flash_mh_moe/build_nvfp4.sh cutlass build/libmagi_nvfp4.so
export MAGI2_NVFP4_LIBRARY="$PWD/build/libmagi_nvfp4.so"
bash scripts/run_sm120.sh mixed4
```

Change the expert format, projection precision, attention core, Ulysses group size, expert layout, communication pipeline or text placement independently. For example, run FP8 experts with W8A8 projections and a BF16 attention core, or try EP4×TP2 to reduce expert weight residency. See `bash scripts/run_sm120.sh --help` for the supported options.

```bash
bash scripts/run_sm120.sh balanced --moe fp8 --attn-proj int8-row --attention fa2
bash scripts/run_sm120.sh balanced --ep ep4-tp2
```

## Source and license

This implementation is based on SandAI's MAGI-2 Preview commit `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61` and includes the SM120 kernels and PyTorch 2.8 eager-mode compatibility changes. The code is licensed under Apache-2.0. Model weights are distributed separately. [Upstream source](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [Upstream README](README.upstream.md) · [Model weights](https://huggingface.co/sand-ai/MAGI-2-preview) · [License](LICENSE)
