# SM120 Preview attention and two-dimensional parallelism

On eight RTX 6000D GPUs, keeping each CFG branch together reduced the warm Preview forward from 6.156 s to 5.560 s. Both final latent tensors matched the CP8 BF16 reference bit for bit after three denoising steps. Each GPU owned six heads for approximately half of the packed sequence. Moving the 784 tokens crossing the CFG boundary let the original FA2 kernel normalize each branch in one pass.

## Real-checkpoint measurements

Seed 42, 40 layers, 24 heads, head dimension 128. Both branches contained 57,344 video tokens and 250 audio tokens. The positive and negative branches contained 2,014 and 429 text tokens. An independent padding sequence contained 17 tokens. All runs used fixed synthetic text embeddings, BF16 MoE and BF16 communication. Warm seconds are the mean of steps two and three. Relative L2 compares **all** final latent values against CP8 with BF16 attention and projections.

| U × R | Layout | QK / PV | QKV and output projections | Warm s | Video relative L2 | Audio relative L2 |
|---|---|---|---|---:|---:|---:|
| 8 × 1 | Ulysses | BF16 / BF16 | BF16 | 6.1560 | 0 | 0 |
| 4 × 2 | Ring | BF16 / BF16 | BF16 | 5.5418 | 24.30% | 11.26% |
| 2 × 4 | Ring | BF16 / BF16 | BF16 | 7.4265 | 23.56% | 11.42% |
| 4 × 2 | CFG-aligned | BF16 / BF16 | BF16 | 5.5596 | **0** | **0** |
| 8 × 1 | Ulysses | BF16 / BF16 | INT8 row | 6.0492 | 27.28% | 15.48% |
| 8 × 1 | Ulysses | BF16 / BF16 | INT8 group-128 | 6.1423 | 27.31% | 12.55% |
| 8 × 1 | Ulysses | BF16 / BF16 | INT8 SmoothQuant | 6.0443 | 24.99% | 14.77% |
| 8 × 1 | Ulysses | INT8 / INT8 | BF16 | 4.9278 | 29.50% | 15.61% |
| 4 × 2 | Ring | INT8 / INT8 | BF16 | 4.3168 | 27.74% | 13.04% |
| 4 × 2 | CFG-aligned | INT8 / INT8 | BF16 | 4.2967 | 29.50% | 15.61% |
| 4 × 2 | CFG-aligned | Smoothed INT8 / UINT8×INT8 | BF16 | 4.5881 | 28.07% | 13.44% |
| 4 × 2 | CFG-aligned | INT8 / INT8 | INT8 group-128 | 4.2761 | 25.89% | 13.32% |
| 8 × 1 | Ulysses | Sage INT8 / FP8 | BF16 | 4.6911 | 26.24% | 14.02% |
| 4 × 2 | CFG-aligned | Sage INT8 / FP8 | BF16 | 4.0740 | 28.28% | 13.34% |
| 4 × 2 | CFG-aligned | Sage INT8 / FP8 | INT8 row | 3.9604 | 30.60% | 13.92% |

Comparing the same kernel across layouts, U4 CFG-aligned INT8 QK/PV matched CP8 INT8 QK/PV bit for bit in both full latent tensors and reduced the warm forward from 4.928 s to 4.297 s. With Sage INT8/FP8, the U4 CFG-aligned and CP8 runs differed by 25.77% video and 12.28% audio relative L2.

Forty-layer CUDA event profiles of an additional forward on step three’s input are shown below. Each column is the maximum over eight rank-local sums. The columns overlap. The attention total includes QKV and output projections, Q/K normalization, rotary embeddings, gating, attention and communication.

| Configuration | Attention total | Attention including communication | QKV projection | Output projection |
|---|---:|---:|---:|---:|
| CP8 BF16 | 4,401 ms | 4,102 ms | 176 ms | 33 ms |
| U4 × 2, CFG-aligned BF16 | 3,801 ms | 3,502 ms | 176 ms | 33 ms |
| U4 × 2, CFG-aligned INT8 QK/PV and group-128 projections | 2,536 ms | 2,251 ms | 138 ms | 52 ms |

The checkpoint, conditioning and latent comparison cover one seed and three Preview steps. Decoded media and request latency require a complete pipeline run. The measurement files include per-step UTC intervals, rank-wise timing samples, per-kernel operator error, full-latent comparisons and CUDA profiles. [Measurements](../measurements/6000D/attention_parallel.json) · [Fused QKV exchange samples](../measurements/6000D/qkv_exchange.json)

## Projection accuracy on real checkpoint activations

The calibration run recorded per-input-channel activation maxima during the first BF16 denoising step, reducing over all eight ranks and keeping separate statistics for each layer and modality. On the third BF16 step, layers 0, 19 and 39 contributed up to 16 evenly spaced input rows per nonempty rank and modality. Each candidate evaluated the same 544 QKV rows and 544 output-projection rows. The reference was the corresponding BF16 module output. Each reported relative L2 combines the error energy and reference energy over the sampled rows.

| W8A8 projection | QKV relative L2 | Output relative L2 |
|---|---:|---:|
| Per-row activations and weights | 0.5321% | 1.2102% |
| Group-128 activations and weights | **0.3561%** | **0.4278%** |
| Per-channel SmoothQuant, α = 0.5 | 0.6126% | 1.0204% |

Group-128 had the lowest isolated projection error for both products. In the three-step samples, SmoothQuant had the lowest video latent error among the three projection choices, while group-128 had the lowest audio latent error. Calibration and evaluation used different timesteps of the same seeded diagnostic.

## Parallelism and precision controls

- `MAGI2_SM120_ULYSSES=4` splits each CP8 group into two rows of four GPUs. The four ranks in each row exchange head blocks using all-to-all. Ranks in the same column circulate KV fragments as needed by the packed CFG branches. With U=2 there are four ring positions. The outer CP and EP groups retain their original eight ranks.
- `MAGI2_SM120_RING_LAYOUT=ring` computes each nonempty query/key intersection independently. The merge uses natural-log partition functions in FP32. For partial normalized outputs `y0, y1` and log partitions `z0, z1`, the merged result is `exp(z0-z)*y0 + exp(z1-z)*y1`, with `z=logaddexp(z0,z1)`. A zero-value learned sink enters the denominator once, after all KV fragments. The partial kernels return BF16 output, allowing rounding differences from full-sequence FA2.
- `MAGI2_SM120_RING_LAYOUT=cfg` moves boundary QKV tokens so that an entire CFG branch uses the original packed attention implementation. It returns the output tokens to their original owners before undoing Ulysses. It uses ordinary ring attention when whole branches cannot keep each row within one eighth of its original token count.
- `MAGI2_SM120_ATTN_PROJ=int8-row` uses signed weights with one scale per output channel and dynamic signed activation quantization per token. `int8-group128` uses independent activation and weight scales for every 128 input channels. Both cover QKV and the output projection in every attention layer and every modality. INT8 matrix products accumulate in INT32. Group partial sums are rescaled in FP32 and the result is BF16. The attention gate retains BF16.
- `MAGI2_SM120_PREVIEW_ATTN=int8-qk-pv` independently selects integer tensor-core products for QK and PV. Q/K use per-token, per-head scales. V uses per-head, per-channel scales over each 64-key tile. Each query/tile quantizes probabilities against its local maximum. The denominator, tile rescaling, numerator merge and sink correction use FP32. `sage-int8-fp8` uses INT8 QK and FP8 PV.
- `MAGI2_SM120_PREVIEW_ATTN=int8-qk-pv-smooth` centers K and V, balances Q/K channel ranges, and quantizes probabilities to all 256 unsigned levels. It restores the K-mean logit contribution and the V mean before applying the sink. On the full synthetic CFG operator test, sampled FP32-reference relative L2 was 1.26%.
- `MAGI2_SM120_ATTN_PROJ=int8-smooth` uses the per-channel scale `sqrt(activation_amax / weight_amax)` to prepack the rescaled weights and divides the activation by the same scale during dynamic INT8 packing. Generate calibration with `MAGI2_CALIBRATE_PROJECTIONS=1` on the BF16 three-step diagnostic, retain `/out/projection-calibration.pt`, and point `MAGI2_SM120_ATTN_CALIBRATION` at that checkpoint-specific file for subsequent runs.
- `MAGI2_SM120_ATTN_PROJ=bf16` explicitly keeps both attention projections in BF16 when the dense FP8 mode quantizes the MoE split projection.

## Reproduction

Use the model runtime and release checkpoint described in the repository README. Start from the checkout. Mount a fresh writable directory at `/out` for each run. For the same three-step baseline, set the following variables before running the diagnostic.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export MAGI2_CKPT_ROOT=/weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 MAGI_COMPILE_COMPILE_MODE=NONE
export MAGI2_SM120_MOE=bf16 MAGI2_SM120_FIXED_COMBINE=1
export MAGI2_SM120_EP=active MAGI2_SM120_SHARED_OVERLAP=1
export MAGI2_SM120_POINTWISE=exact-tree MAGI2_SAVE_FULL_DIAGNOSTIC=1
export NCCL_ALGO='^NVLS' OMP_NUM_THREADS=6
torchrun --standalone --nproc_per_node=8 bench/preview_only.py
```

Set `MAGI2_SM120_ULYSSES=4 MAGI2_SM120_RING_LAYOUT=cfg` for the CFG-aligned comparison. Add `MAGI2_PROFILE_FOURTH=1` to replay the third input after sampling and capture inclusive CUDA event intervals. The standalone distributed attention benchmark uses synthetic BF16 Q/K/V, compares all output values with CP8 BF16 and recomputes selected rows against every key using distributed FP32 softmax. It exercises the shared sink on both CFG branches and the padding sequence.

```bash
torchrun --standalone --nproc_per_node=8 bench/attention_parallel.py --output /out/attention.json
```
