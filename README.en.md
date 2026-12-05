# MAGI-2 Preview · RTX PRO 6000 Blackwell

[简体中文](README.md) · **English**

This repository runs MAGI-2 Preview on **8× NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (SM120)**. With 8-way context and expert parallelism (CP8/EP8), the fastest preset generated a 10-second video with audio in **429.33 seconds**, a **2.70× speedup** over the compatible BF16 baseline. The highest steady-state preview model FLOPs utilization (MFU) was **41.46%–41.69%**, below the 80% target.

## Eight-GPU benchmarks

Each preset completed one request with the same prompt, seed 42, Qwen text encoding on CPU, 100 preview steps and 5 refiner steps. Request time starts after model initialization and ends when the MP4 has been saved. Steady-state preview time is the mean of the last 99 steps. MFU is weighted by the precision used for each operation.

| Preset | Request time | Steady-state preview time per step | Preview MFU |
|---|---:|---:|---:|
| `baseline` · Compatible BF16 | 1,158.25 s | 4.283 s | 30.03%–30.18% |
| `latency` · Lowest latency | **429.33 s** | **2.351 s** | 29.95%–30.11% |
| `mfu` · Highest preview MFU | 480.19 s | 2.909 s | **41.46%–41.69%** |

The latency preset uses Sage2 attention, FP8 experts and projections, FP8 communication, two-term BF16 mHC projections and a single-GPU VAE with time-tiled convolutions. Compared with the BF16 baseline, the output clip had a video SSIM of 0.8382 and an audio waveform cosine similarity of 0.6285. Changing only the VAE decoder for the same saved latent produced a video SSIM of 0.9942. For quality-sensitive workloads, a separate BF16 configuration matched the reference latents element for element in a three-step test. [Full results (Chinese)](docs/results.md) · [Reproduction and fidelity checks (Chinese)](docs/benchmark.md)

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

Set `MAGI2_CKPT_ROOT` to the mounted checkpoint directory. All three presets use the model's standard inference entry point and default to the public sample prompt included in this repository. Each writes its clip to `output/<preset>/sample_000.mp4`.

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh baseline
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh mfu
```

Use `--prompt` or `--prompt-file` to change the input and `--output` to select an output directory. To inspect steady-state compute throughput and MFU from a recorded run, use the benchmark summary script.

```bash
python bench/summarize.py measurements/primary/highfull_metrics.json
```

## Source and license

This implementation is based on SandAI's MAGI-2 Preview commit `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61` and includes the SM120 kernels and PyTorch 2.8 eager-mode compatibility changes. The code is licensed under Apache-2.0. Model weights are distributed separately. [Upstream source](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [Upstream README](README.upstream.md) · [Model weights](https://huggingface.co/sand-ai/MAGI-2-preview) · [License](LICENSE)
