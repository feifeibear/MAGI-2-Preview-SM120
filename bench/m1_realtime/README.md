# Portable Realtime Benchmark & Audit Harness (`bench/m1_realtime`)

This directory provides a portable, fail-closed benchmark, media redline audit, and multi-rank consensus harness for 8-GPU SM120 `540p / 15s` non-Refiner 8-NFE inference experiments.

## 1. Dependency Matrix & Fail-Closed Boundaries

| Component | Works Standalone on `main` (`b2fcc871`)? | Additional Dependency for GPU Execution |
|---|---|---|
| Pure-CPU harness modules (`m1_e2e_spec`, `m1_finalize_ledger`, `m1_video_audit_fast`, `m1_pre_ec_policy`, `m1_qkv_exchange_probe`, `m1_profile_utils`) & `tests/test_m1_realtime_harness_cpu.py` | **Yes (CPU-only, `CUDA_VISIBLE_DEVICES=""`)** | None |
| GPU quantized candidates (`quant_enable="1"`, e.g. `T4_nvfp4_4over6_sm120_ep4`) in `run_m1_realtime_bench.py` | **No — fails closed cleanly** | Requires online `QUANT_FORMAT_VERSION="1.0"` loader (`inference/sm120_quant/runtime_patch.py`), staged in **OPEN Draft PR #1** (`feat/sm120-nvfp4-and-p2p-opt` @ `121418807709939d3224ee7e8cc4d4df11e98cd9`), plus offline-packed checkpoint from `feifeibear/MAGI-2-Preview-Quant` (`15ccf4f4...`) |
| GPU merged BF16 8-NFE candidate (`T1_bf16_fa2_ep8`) in `run_m1_realtime_bench.py` | **No — fails closed cleanly** | Requires `magi2_distill.merge_lora` (`feifeibear/MAGI-2-Preview-Distill`) and user-provided `--lora-path` (`feifeibear/MAGI-2-Preview-Distill-LoRA`) |

### Host-Side Responsibilities NOT Shipped in Public Release
Internal host container wrappers are deliberately excluded from this portable public release. Operators running GPU benchmarks remain responsible for:
- Host container lifecycle, outer hard timeouts (`SIGTERM`/`SIGKILL`), and verified container-ID cleanup;
- Pre-launch and post-exit host `nvidia-smi` idle verification (VRAM & SM utilization) and host `MemAvailable` checks;
- Supplying all model weights, prompt JSON files, and output paths via environment variables and CLI flags.

## 2. Verification Scope, Measurements, & Failure Disclosures

### A. Target-Hardware GPU Measurements (`8× NVIDIA RTX PRO 6000 Blackwell SM120`, `540p 896×512 / 15s / 8-NFE / non-Refiner`)
- **Historical multi-stage engineering overview (across harness versions; NOT one controlled continuous curve)**:
  `v2.5` baseline `19.13 s` → `v2.5` GPU text encoder `15.95 s` → `v2.5` GPU VAE `15.49 s`.
- **Same-version paired A/B comparisons (`n=3` warm P50, single prompt)**:
  - `v2.6.1` (`Text=gpu, VAE=gpu, PRE_EC=1, PRE_GC=1`): `FUSE_QKV=0` `15.538 s` vs `FUSE_QKV=1` `15.516 s` (`-22 ms`; not adopted, default kept `0`).
  - `v2.7.1` (`Text=gpu, VAE=gpu, FUSE_QKV=0, PRE_GC=1`): `PRE_EC=1` `15.631 s` vs `PRE_EC=0` `15.168 s` (`-463 ms`).
  - `v2.8` (`Text=gpu, VAE=gpu, FUSE_QKV=0, PRE_EC=0`): `PRE_GC=1` `15.169 s` vs `PRE_GC=0` `14.523 s` (`-646 ms`).
- **Multi-prompt stability sweep (`v2.9.4`, `12 prompts × 2 seeds = 24 post-cold`, `Text=gpu, VAE=gpu, PRE_EC=0, PRE_GC=0, FUSE_QKV=0`)**:
  `25/25` qualified, `0` allocator retries/OOMs, 8-rank peak reserved `75.25 GiB`; **P50 `14.80 s`**, **P95 `15.09 s`**, **Max `15.26 s`**, **`22/24 < 15.00 s`** (2 text-heavy runs exceeded `15.00 s`: `15.12 s`, `15.26 s`). Limited sample; no Refiner, no human blind eval, and no matched-spec BF16 quality baseline.

### B. Known Failures & CPU-Only / Experimental Status (`v2.9.7` → `v2.9.8`)
- **`v2.9.7` GPU timeout disclosure**: The initial `v2.9.7` Arm A (`legacy_float32`) GPU run timed out after 1 cold request (`rc=124`). Local CPU reproduction exposed a surviving-rank control-flow divergence where non-zero ranks mixed barrier wait time into rank-0's sub-timer check and set `aborted=True` while rank 0 advanced to request 2.
- **`v2.9.8` is CPU-only verified**: `m1_e2e_spec.py` (`v2.9.8`) moves sub-timer validation strictly to rank 0's consistent timing boundary and adds a strict all-rank consensus checkpoint before terminal journal writes and loop-abort decisions. **This fix and `m1_video_audit_fast.py` (`uint8_hist_exact`) have ONLY been verified via pure-CPU unit/multi-rank tests** — they have **NOT** been replayed on GPU, do **NOT** claim GPU hang recovery or NCCL/driver fault resilience, and do **NOT** constitute final real-time or quality sign-off. Conservative defaults remain unchanged (`MAGI2_VIDEO_AUDIT_IMPL=legacy_float32`, `MAGI2_PRE_TEXT_ENC_GC=1`, `MAGI2_PRE_TEXT_ENC_EMPTY_CACHE=1`, `MAGI2_SM120_FUSE_QKV_EXCHANGE=0`).

## 3. Running Reproducible Pure-CPU Tests

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest -v tests/test_m1_realtime_harness_cpu.py
```
