# Routed-expert memory on SM120

On eight RTX 6000D GPUs, retaining the real FP8 expert weights on GPU and compacting padding lowered the maximum Preview denoising allocation from **48.795 GiB to 32.084 GiB**, with essentially the same warm time. CPU prefetch reduced the maximum to **16.146 GiB** at a cost of **1.14–1.40 s per warm forward** across two runs. The final full video and audio latent tensors were bitwise identical across all three modes in the measured three-step diagnostic.

| Expert placement | Warm forward s | Peak loading GiB, max rank | Peak denoising GiB, max rank | Peak denoising GiB, rank 0 | Peak denoising GiB, rank 7 |
|---|---:|---:|---:|---:|---:|
| Resident | 5.1870 | 45.166 | 48.795 | 32.084 | 48.795 |
| Trim padding | 5.1849 | 45.166 | 32.084 | 32.084 | 15.045 |
| Prefetch, two runs | 6.3245 and 6.5890 | 9.887 | 16.146 | 16.146 | 15.045 |

With active EP8, twelve real expert heads occupy ranks 0–5. Ranks 6 and 7 participate in the collectives and have padding-only BF16 expert banks in resident mode. `trim-padding` represents those zeros by an expanded CPU scalar and skips device transfers for their three unused matrices. It preserves all real owners, the GPU router, routing biases, shared experts and collective order.

`prefetch` additionally packs each real owner's gate, up and down matrices individually on the GPU after the rank-local safetensors read, then stores the immutable FP8 weights and FP32 per-expert scales in pageable CPU RAM. A worker stages one layer ahead using a private CUDA stream and two fixed GPU slots. Device events protect both consumers and slot reuse. Each real rank transfers about 16.875 GiB per Preview forward and keeps about 0.938 GiB of GPU staging buffers. The application allocates zero pinned host buffers. The original host-side BF16 checkpoint load still needs sufficient CPU RAM.

The banks stay registered on the model and stay on CPU when the pipeline moves the Preview stage between devices. Slots are released at the end of each block forward, including on exceptions. Concurrent or reentrant forwards on the same model fail explicitly, preserving the active owner's state. Separate model instances own separate slots.

## Run and measure

The corresponding launcher override is `--expert-offload resident|trim-padding|prefetch`. Prefetch currently requires `--moe fp8` on SM120. Direct model calls can set `MAGI2_SM120_EXPERT_OFFLOAD` and `MAGI2_SM120_MOE`.

For the matched measurement, start with the three-step diagnostic environment documented in the [attention benchmark](attention-parallel.md). For each placement use a fresh `/out` and launch the following command.

```bash
export MAGI2_SM120_MOE=fp8 MAGI2_SM120_FIXED_COMBINE=1
export MAGI2_SM120_ULYSSES=4 MAGI2_SM120_RING_LAYOUT=cfg
export MAGI2_DIAG_ROUNDTRIP=1 MAGI2_SM120_EXPERT_OFFLOAD=prefetch
torchrun --standalone --nproc_per_node=8 bench/preview_only.py
```

The diagnostic loads the released checkpoint, calls the production `OffloadUtils.setup` and `maybe_load`, runs three real diffusion steps, then calls `maybe_offload`. It uses BF16 FA2, exact-tree pointwise operations, active EP8, fixed-order FP8 experts, shared-expert overlap, and the same synthetic CFG embeddings and seed. The table uses the maximum PyTorch CUDA allocation over eight ranks. Loading and sampling have separate peak-statistics windows. The reported 0.150 GiB after stage offload includes diagnostic tensors. Driver and NCCL allocations lie outside the allocator measurement. Full workload duration and decoded media require a full-pipeline run. [All rank samples, UTC intervals and latent comparison](../measurements/6000D/expert_offload.json)

The CPU-only hook tests exercise rejected concurrent and nested calls, initialization and compute exceptions, and successful reuse.

```bash
PYTHONPATH=. python -m unittest bench.test_expert_prefetch
```
