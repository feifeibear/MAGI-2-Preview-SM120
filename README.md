# MAGI-2 Preview · RTX PRO 6000 Blackwell (SM120)

**简体中文** · [English](README.en.md)

面向 **8× NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120）** 的 MAGI-2 Preview 全链路推理优化（覆盖 DiT 算子、量化、多维并行、通信融合、Refiner 调度、文本编码与 VAE 解码）。

在固定公开提示词（`assets/sample_000.txt`）、seed 42、**10 秒 1080p 有声视频**（1920×1088、249 帧、25 fps、44.1 kHz 音频，Preview 100 步 + Refiner 5 步）上：
- 相比同机兼容 BF16 基线（**1,158.25 s**），工程推荐配置 **`balanced`（FP8 MoE + Sage2 + 全套并行与系统优化）** 将模型就绪至写完 MP4 的耗时压至 **329.87 s**，整体加速 **3.51×**（Preview 热步从 **4.283 → 1.986 s/步**）。
- 若要求 Attention 与 Dense 投影保持全 BF16，保守配置 **`usp-ep4-bf16`（FA2 BF16 + FP8 MoE）** 耗时 **397.19 s**（加速 **2.92×**），音频 PCM 余弦全库最高（**0.8032**），热预览按精度加权 MFU 达 **46.57%–46.82%**（目标 80%）。

---

## 一、核心结论：三档“近似无损 / 逐位无损”配置速览

| 精度档位 | 推荐配置 | 完整请求（就绪→MP4） | 相对 BF16 | Preview 热步 | 成片质量 vs BF16 | 适用场景 |
|---|---|---:|---:|---:|---|---|
| **工程近似无损（最快）** | **`balanced`**（FP8 MoE + Sage2 + FP8 投影/通信 + U4×R2 CFG + 双 EP4 + 重叠 + 分块 VAE + GPU Qwen） | **329.87 s** | **3.51×** | **1.986 s/步** | 视频 SSIM **0.8400** / PSNR 20.99 dB<br>音频余弦 **0.7909** | **默认首选**，延迟最低且音画指标均处第一梯队 |
| **保守高保真（Attn/投影全 BF16）** | **`usp-ep4-bf16`**（BF16 FA2 + BF16 投影 + FP32 mHC + 仅 FP8 专家/通信 + 固定累加 + 新并行） | **397.19 s** | **2.92×** | **2.590 s/步** | 视频 SSIM **0.8335** / PSNR 19.99 dB<br>音频余弦 **0.8032**（最高） | 不接受 Attention/投影量化、追求最高 MFU（46.6%–46.8%） |
| **严格逐位无损（纯 BF16 DiT）** | BF16 传输 + 调优 BF16 MoE + 固定累加 + `exact-tree` + 共享重叠（原机实测 CP8/EP8） | *未测完整 100+5 步* | *Preview 热步 1.23×* | **3.489 s/步**<br>（vs 基线 4.299） | **3 步后 275 万视频 + 1.6 万音频 latent 逐位完全一致** | 严格数学复现与数值核验基准（Refiner 调度与 U4×R2/双 EP4 在 BF16 下亦逐位一致） |

---

## 二、不同方案成片与 BF16 基线对比

### 1. 视觉关键帧与完整有声成片对比

下图直接从同提示词、同 seed 42 的 1080p 实测 MP4 中抽取 4 个关键时刻，将各优化方案与 BF16 基线并排对照：

![不同方案成片关键帧与 BF16 基线对比](assets/output-comparison.jpg)

- **同步 2×2 对比视频（含音轨）**：[下载 / 查看 `magi2-sm120-2x2-comparison.mp4`](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-sm120-2x2-comparison.mp4)（`baseline` / `usp-ep4-bf16` / `balanced` / `mixed4` 四屏同步对比）
- **原始 1080p 完整成片（含 44.1 kHz 音轨）**：
  [baseline (BF16)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-bf16.mp4) ·
  [usp-ep4-bf16 (FA2+FP8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-highparallel.mp4) ·
  [balanced (Sage2+FP8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-balanced.mp4) ·
  [balanced + W8A8](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-balanced8.mp4) ·
  [mixed4 (NVFP4)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-mixed4.mp4) ·
  [strict4 (NVFP4+INT8)](https://github.com/feifeibear/MAGI-2-Preview-SM120/releases/download/samples/magi2-strict4.mp4)

> **关于指标解读**：100+5 步视频扩散采样对微小浮点舍入和默认 MoE 原子累加顺序极其敏感，即使是 87.25% 算力维持 BF16 的 `usp-ep4-bf16`，同 seed 逐帧像素 SSIM 也约为 `0.83–0.84`（画面主体、构图、光影与细节质量保持高度一致，主要为轻微时序/姿态偏移）。单独用完全相同的 latent 复核分块 VAE 时，视频 **SSIM 达 0.9942、PSNR 50.56 dB**。相比之下，4-bit 路由专家（`mixed4`）的音频 PCM 余弦明显回落至 `0.6727`，而 FP8 方案（`balanced` `0.7909`、`usp-ep4-bf16` `0.8032`）保持更佳。

### 2. 完整请求各阶段耗时、MFU 与成片指标总表

全部数据来自主力机 **8× RTX PRO 6000 Blackwell Server Edition** 单次完整请求（模型就绪至写完 MP4；冷启动含模型加载，受存储缓存影响；热步取后 99 步均值）。

| 配置 | 完整请求 | 相对 BF16 | 冷启动 | 进入 Preview 前 | Preview 100 步 | 热步 s/步 | Refiner 5 步 | VAE 后处理 | 预览加权 MFU | 视频 SSIM / PSNR | 音频 PCM 余弦 / L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SandAI 官方（8× Hopper） | 未公开 | — | — | — | — | — | — | — | — | — | — |
| `baseline` · BF16 (CP8/EP8) | 1,158.25 s | 1.00× | 1,298.00 s | 104.11 s | 434.34 s | 4.283 | 89.59 s | 523.70 s | 30.03%–30.18% | 参照 | 参照 |
| 量化 DiT + 原解码 (`fusedfull`) | 957.63 s | 1.21× | 1,057.54 s | 90.15 s | 249.75 s | 2.427 | 89.72 s | 523.42 s | 29.06%–29.33% | 0.8438 / 21.02 dB | 0.700 / 0.787 |
| `latency` · CPU Qwen | 429.33 s | 2.70× | 496.32 s | 68.02 s | 242.44 s | 2.351 | 89.59 s | 24.72 s | 29.95%–30.11% | 0.8382 / 20.99 dB | 0.6285 / 0.878 |
| `latency --text-encoder roundtrip` | 380.08 s | 3.05× | 490.20 s | 19.13 s | 242.60 s | 2.352 | 89.25 s | 24.72 s | 29.94%–30.11% | 0.8324 / 20.79 dB | 0.7195 / 0.825 |
| **`balanced` · FP8 MoE** | **329.87 s** | **3.51×** | **490.53 s** | **8.08 s** | **206.15 s** | **1.986** | **85.70 s** | **25.00 s** | **35.45%–35.65%** | **0.8400 / 20.99 dB** | **0.7909 / 0.626** |
| `balanced` · W8A8 + 固定累加* | 378.91 s* | 3.06×* | 550.38 s | 57.71 s* | **205.82 s** | **1.978** | 85.49 s | 24.72 s | 34.99%–35.19% | 0.8443 / 21.19 dB | 0.7685 / 0.685 |
| `mixed4` · NVFP4 MoE / W8A8 | 341.85 s | 3.39× | 484.94 s | 8.09 s | 218.95 s | 2.118 | 85.62 s | 24.61 s | 30.79%–30.98% | 0.8391 / 20.62 dB | 0.6727 / 0.799 |
| `mixed4` · QK/PV 均为 INT8 | 424.18 s | 2.73× | 563.90 s | 7.71 s | 301.93 s | 2.939 | 85.45 s | 24.42 s | 22.18%–22.32% | 0.8451 / 20.72 dB | 0.7719 / 0.709 |
| `mfu` · BF16 attention (CP8/EP8) | 480.19 s | 2.41× | 549.76 s | 63.43 s | 298.21 s | 2.909 | 89.62 s | 24.47 s | 41.46%–41.69% | 0.8283 / 20.50 dB | 0.777 / 0.723 |
| **`usp-ep4-bf16` · FA2 / FP8 MoE** | **397.19 s** | **2.92×** | **532.45 s** | **15.57 s** | **266.24 s** | **2.590** | **85.67 s** | **24.60 s** | **46.57%–46.82%** | **0.8335 / 19.99 dB** | **0.8032 / 0.642** |

> *注：`balanced + W8A8 + 固定累加` 的 Preview 100 步实际比 `balanced` 略快（205.82 s vs 206.15 s），完整请求多出的 ~49 s 出现在“进入 Preview 前”阶段（57.71 s vs 8.08 s），该段未进一步分项，不能归因于专家或投影算子。

![各阶段耗时，单位为秒](assets/latency-stages.svg)

官方仓库、模型卡和研究报告指定 Hopper 或介绍架构，均未给出该请求的官方耗时。上游 FA3 和默认 MoE tile 无法直接在 SM120 运行。同机 BF16 兼容基线保留上游权重、采样步数和 CP8/EP8，采用 FA2 + learned sink、适配共享内存的 BF16 MoE tile 以及各组共用的 BF16 稀疏精炼 attention。[SandAI GitHub](https://github.com/SandAI-org/MAGI-2-preview) · [Hugging Face](https://huggingface.co/sand-ai/MAGI-2-preview) · [SandAI Research](https://sand.ai/blog/magi-2-preview)

加权 MFU 用每种精度的有效 FLOPs 除以对应的稠密峰值，再将各项相加并除以八卡实测卡秒；区间两端分别按 TF32、FP32 峰值核算少量 FP32 输入算子。[MFU 口径](docs/benchmark.md) · 对 `usp-ep4-bf16`，计入 Preview 与 Refiner 全部前向后加权 MFU 为 **41.91%–42.10%**；以两模型有效矩阵 FLOPs 除以模型就绪至成片总时间为 **36.58%–36.75%**；同一工作量和精度构成下达到 80% 预览 MFU 需约 1.51 s/热步。[DiT FLOPs](measurements/primary/highparallel_efficiency.json) · [逐次测量](measurements/primary) · [完整请求各阶段耗时](docs/results.md)

---

## 三、各项优化贡献分解

### 1. 端到端四阶段拆解（Baseline 1,158.25 s → `balanced` 329.87 s，共省 828.38 s）

| 优化环节 | 耗时变化 | 节省时间 | 占总提速贡献 | 精度特性 |
|---|---|---:|---:|---|
| **① 分块 VAE 解码**（`MAGI2_SM120_VAE=chunked`） | 523.70 → 25.00 s | **498.70 s** | **60.2%** | **近似无损**（同 latent 重放 SSIM 0.9942 / PSNR 50.56 dB；单窗 Conv3d 相对 L2 0.196%）。规避单张量超 32-bit 索引导致的 cuDNN 严重退化。 |
| **② Preview 100 步 DiT 全套优化**（算子 + 量化 + 通信 + 并行） | 434.34 → 206.15 s | **228.19 s** | **27.5%** | 随精度档位可选（`usp-ep4-bf16` 保持 Attention/投影 BF16，省 168.10 s）。 |
| **③ 文本编码器 GPU 化 + 权重阶段调度**（`roundtrip` + `stage-weights`） | 104.11 → 8.08 s | **96.03 s** | **11.6%** | **无损**。同机可控对照（仅 CPU → GPU Qwen）单因素实测省 **49.25 s**（429.33 → 380.08 s）。 |
| **④ Refiner 稀疏 Attention 长任务优先调度**（`longest-first`） | 89.59 → 85.70 s | **3.89 s** | **0.5%** | **严格逐位无损**（仅调整 tile 启动顺序，输出和 LSE 逐位一致）。 |

### 2. Preview DiT 第一轮消融：算子与基础通信（原机 8× RTX PRO 6000）

完整 40 层 Preview、真实权重、固定合成文本 embedding，每组 3 步取后 2 步均值；每行仅在上一行基础上叠加新开关：

| 新增优化项 | 热预览 s/步 | 边际节省 | 相对初始加速 | 核心作用与精度说明 |
|---|---:|---:|---:|---|
| BF16 兼容基线（CP8/EP8） | 4.299 | — | 1.00× | FA2 + 兼容 BF16 MoE tile + BF16 通信 |
| **Sage2 attention + FP8 routed MoE** | 3.467 | **-0.832 s** | 1.24× | 主力算子计算提速（原机单算子：Attn 31.11→19.27 ms，层2 MoE 21.54→10.01 ms）；引入轻度量化误差 |
| **跳过空专家头（`EP=active`）+ FP8 传输（`EXCHANGE=fp8`）** | 3.026 | **-0.442 s** | 1.42× | 排除 12→16 头补齐的末两卡空头传输（**无损**）；Ulysses/EP 通信改 E4M3 + per-head scale 减半带宽 |
| **FP8 视频 QKV / MoE split 投影 + 逐元素算子融合** | 2.429 | **-0.597 s** | 1.77× | 大块投影 FP8（原机 QKV 2.118→1.317 ms），小模态块保留 BF16；融合 SwiGLU7 / RMSNorm / RoPE |
| **双 BF16 mHC 投影（`MHC=bf16x2`）** | 2.350 | **-0.079 s** | 1.83× | 窄 FP32 mHC 投影双 BF16 分解；收益较小且引入微扰，保守配置可关闭 |

[三步逐步数据](measurements/primary/preview_ablation.json)

### 3. Preview DiT 第二轮消融：八卡并行、通信融合与重叠（原机 8× RTX PRO 6000）

固定真实权重、Sage2、FP8 专家、8 卡与固定专家累加顺序，每行仅新增一个开关，合计再省 **369.9 ms/步**：

| 新增优化项 | 热预览 s/步 | 边际节省 | 三步后视频 / 音频（对上一行） | 核心作用 |
|---|---:|---:|---|---|
| 锚点：U8、单组 EP8 | 2.3455 | — | 参照 | — |
| **融合 QKV 排布、FP8 编码与解包** | 2.2990 | **-46.5 ms** | **逐位相同** | 消除 Ulysses 通信前后多余张量拷贝与 kernel 启动 |
| **U4×R2 2D 序列并行，按 CFG 切分** | 2.1938 | **-105.3 ms** | Sage2 下相对 L2 23.52% / 47.99%（*BF16 下逐位相同*） | 仅搬运跨 CFG 边界 784 token，通信域缩半；Sage2 量化分块随布局变化 |
| **两组 EP4 专家副本（`EP=replica4`）** | 2.0245 | **-169.3 ms** | **逐位相同** | 省去跨组专家 all-to-all 与空卡不均，以显存换通信（单卡约 45 GiB） |
| **共享专家与路由通信/计算重叠** | 1.9756 | **-48.9 ms** | **逐位相同** | 独立 CUDA 流并发执行共享专家，隐藏在路由分支耗时中 |

[逐卡计时与误差](measurements/primary/transport_ablation.json) · 相同并行改用 BF16 FA2 与 BF16 投影的三步诊断为 **2.5893 s/步**（加权 MFU 46.57%–46.82%，[MFU 分项](measurements/primary/high_mfu_parallel.json)）。

### 4. 关键精度对照与避坑结论（原机 8× RTX PRO 6000）

- **FP8 vs NVFP4 路由专家**：在相同逐行 W8A8 投影、Sage2、并行布局与固定累加下，FP8 热预览为 **1.978 s/步**，NVFP4 为 **2.118 s/步**（**慢 7.1%**；100 步 205.82 vs 218.95 s）。原机第 2 层 routed MoE 实测：BF16 **17.280 ms** → FP8 **9.739 ms** / NVFP4 **14.850 ms**（NVFP4 比 BF16 快 1.16×、权重与尺度省 3.56×，但动态打包开销使其慢于 FP8，且成片音频余弦 0.7685 → 0.6727）。[原机 NVFP4](measurements/primary/nvfp4_experts.json) · [成片逐对比较](measurements/primary/paired_mixed_precision_media.json)
- **Sage2 vs 双 INT8 vs BF16 FA2 Attention**：在 NVFP4 专家 + W8A8 投影下，把 Sage2 换为双 INT8 QK/PV 后，热预览从 **2.118 → 2.939 s/步**（完整请求 341.85 → 424.18 s），虽音频余弦从 0.6727 回升到 0.7719，但速度和音频均不如直接用 BF16 FA2 + FP8 专家的 `usp-ep4-bf16`（2.590 s/步，音频 0.8032）。[INT8 QK/PV](measurements/primary/strict4_quality.json)
- **CPU vs GPU Qwen（单因素）**：其余算子与 CP8/EP8 不变，仅启用 `--text-encoder roundtrip`，完整请求从 **429.33 → 380.08 s**（省 **49.25 s**），冷启动从 496.32 → 490.20 s。

### 5. 独立对照机（8× RTX 6000D）单因素验证与显存卸载

以下为独立测试机 **8× RTX 6000D（SM120）** 上的受控单因素实验（不可直接与原机 RTX PRO 6000 绝对耗时混比）：

| 6000D 单因素对照 | 之前 → 之后 | 精度与结论 |
|---|---:|---|
| 保持 BF16，U8 → U4×R2（CFG 边界对齐） | 6.156 → 5.560 s/热步（-9.7%） | 三步后完整视频、音频 latent **逐位相同** |
| 保持 BF16，EP8 → 双 EP4 副本 / EP8 两块流水 | 6.158 → 5.619 / 5.929 s/热步 | 两条路径三步 latent 均**逐位相同**；EP4×TP2 反而变慢至 6.280 s |
| 低延迟预览，EP8 → EP4 → 再重叠共享专家 | 3.626 → 3.391 → 3.282 s/热步 | EP4 省 0.236 s，共享专家重叠再省 0.109 s |
| Refiner BF16 稀疏 attention，长任务优先 | 143.671 → 129.071 ms/次 | 仅改 tile 顺序，输出和 LSE **逐位相同** |
| FP8 QKV 分发，融合排布和收发端转码 | 12.650 → 11.348 ms/次 | 八卡真实尺寸，传输后**逐位相同** |
| 固定 U4×R2+双 EP4+重叠，2×2 交叉（FP8/NVFP4 × 预设/W8A8） | FP8: 2.967 → **2.932**；NVFP4: 3.121 → 3.085 s/步 | W8A8 单省 35–37 ms/步，NVFP4 单增 153–155 ms/步 |

**专家显存与卸载（8× RTX 6000D，FP8 专家 + BF16 通信 + U4×R2 + EP8 + 固定累加）**：
- 常驻显存：**48.795 GiB** 峰值、**5.187 s/步**
- `--expert-offload trim-padding`（仅移除空专家头占位）：**32.084 GiB**、**5.185 s/步**（**零延迟代价、逐位一致**）
- `--expert-offload prefetch`（分层 CPU 预取）：**16.146 GiB**、**6.325–6.589 s/步**（**逐位一致**，显存紧张时选用）

[Attention 及精度](docs/attention-parallel.md) · [专家并行、流水与显存](docs/expert-parallel.md) · [专家卸载复现](docs/expert-offload.md) · [传输融合样本](measurements/6000D/qkv_exchange.json) · [Refiner 调度](measurements/6000D/refiner_schedule.json)

---

## 四、安装

验证环境使用 Linux、Python 3.12、CUDA 12.8 开发工具链、PyTorch 2.8.0+cu128 和 FlashAttention 2.8.3。需要八张可见的 SM120 GPU、主机上的 FFmpeg 和 libsndfile，以及只读挂载的完整 MAGI-2 Preview checkpoint。以下命令在仓库根目录运行。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt soundfile ninja wheel
python -m pip install --no-build-isolation flash-attn==2.8.3
```

`latency`、`balanced` 和 `mixed4` 默认使用 Sage2 的 CUDA 内核。用相同的 Python 与 CUDA 环境构建实测版本。

```bash
TORCH_CUDA_ARCH_LIST=12.0 python -m pip install --no-build-isolation \
  'git+https://github.com/thu-ml/SageAttention.git@eed55afe8c3213a2e32a7d6aec150fd79d6e49f5'
```

可选的 Sage3 NVFP4 实验需要额外构建支持 learned sink 的扩展，见[复现说明](docs/benchmark.md)。上游 Hopper 容器的构建配方保存在 `Dockerfile.hopper`。

## 五、运行

将 `MAGI2_CKPT_ROOT` 指向已挂载的模型根目录。各预设均调用模型的正式推理入口，默认使用仓库内的公开示例提示词，输出到 `output/<预设>/sample_000.mp4`。

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh balanced      # 推荐：最快（329.87 s，3.51×）
bash scripts/run_sm120.sh usp-ep4-bf16  # 保守：BF16 Attention + FP8 MoE（397.19 s，2.92×）
bash scripts/run_sm120.sh baseline      # BF16 兼容基线（1,158.25 s）
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh mfu
```

已有挂载可直接使用。要从公开模型库准备一份本地副本（约 307 GB），可运行 `hf download sand-ai/MAGI-2-preview --local-dir ckpt`，并设置 `export MAGI2_CKPT_ROOT="$PWD/ckpt"`。

可用 `--prompt` 或 `--prompt-file` 更换输入，用 `--output` 指定输出目录。查看某次原始测量的热态计算量和 MFU 可运行以下命令。

```bash
python bench/summarize.py measurements/primary/highparallel_metrics.json
```

## 六、选择量化和并行方式

- **`balanced`**：8 卡 Ulysses×Ring 二维序列并行（U=4、R=2，负载允许时对齐 CFG 分支），MoE 采用两组 EP4 副本；共享专家与路由专家重叠执行；QKV 排布、FP8 编解码融合；Refiner 长任务优先调度；GPU 文本编码使用阶段间 CPU 卸载。
- **`usp-ep4-bf16`**：沿用相同的八卡并行与共享专家重叠，预览 Attention 核心与投影保留 BF16，mHC 使用 FP32 输入，仅路由专家与通信采用 FP8，并开启固定累加顺序。
- **`mixed4`**：在 `balanced` 并行配置上将 routed MoE 的 gate/up/down 改为原生 NVFP4 **W4A4**（每 16 元素共享 E4M3 块尺度 + 每专家 FP32 全局尺度，router/top-k 保留 FP32），Attention QKV 和输出投影为 INT8 W8A8，Sage2 为 INT8 QK / FP8 PV；也可通过 `--attention int8-qk-pv` 将 QK 和 PV 均设为 INT8。量化仅影响预览模型，精炼模型保持 BF16。使用 CUDA 12.8 和 CUTLASS v4.1.0 编译原生库：

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/NVIDIA/cutlass.git
mkdir -p build
bash inference/flash_mh_moe/build_nvfp4.sh cutlass build/libmagi_nvfp4.so
export MAGI2_NVFP4_LIBRARY="$PWD/build/libmagi_nvfp4.so"
bash scripts/run_sm120.sh mixed4
```

可独立更换 MoE、投影、attention 内核、Ulysses 组大小、EP/TP、通信流水和文本编码位置，全部开关见 `bash scripts/run_sm120.sh --help`。

```bash
bash scripts/run_sm120.sh balanced --attn-proj int8-row --fixed-combine 1 --output output/fp8-w8a8
bash scripts/run_sm120.sh mixed4 --attention int8-qk-pv --output output/nvfp4-int8-core
bash scripts/run_sm120.sh balanced --moe fp8 --attn-proj int8-row --attention fa2 --output output/fp8-fa2
bash scripts/run_sm120.sh balanced --ep ep4-tp2 --output output/ep4-tp2
```

## 七、来源与许可证

模型代码基于 SandAI 的 MAGI-2 Preview 提交 `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`。本仓库已合入 SM120 算子和 PyTorch 2.8 eager 兼容修改。代码使用 Apache-2.0 许可证，模型权重另行获取。[上游源码](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [原版使用说明](README.upstream.md) · [模型权重](https://huggingface.co/sand-ai/MAGI-2-preview) · [许可证](LICENSE)

---

## 六、实验性离线量化联动（`MAGI-2-Preview-Quant`）

> **实验分支声明**：本节为 **实验性分支 / Draft PR** 文档，提供将 [`feifeibear/MAGI-2-Preview-Quant`](https://github.com/feifeibear/MAGI-2-Preview-Quant)（`QUANT_FORMAT_VERSION = "1.0"`）离线量化权重接入本仓库 `inference/sm120_quant/` 在线运行时的使用方式，**不代表以下快捷命令直接复现第二节 100+5 步或第七节 8-NFE 实测表**。

### 前置依赖检查

运行 NVFP4 在线路径前，需先确认当前环境满足：
- NVIDIA SM120 GPU + 匹配的 CUDA 12.8+ / PyTorch 2.8+
- 已安装支持 `flashinfer.mm_fp4` 与 `flashinfer.nvfp4_quantize` 的 FlashInfer（可用 `python3 -c "import flashinfer; assert hasattr(flashinfer, 'mm_fp4')"` 预检）
- 已通过 `MAGI-2-Preview-Quant` 生成的离线量化权重目录（含 `quant_manifest.json` 与 `quant_meta.json`）

### 两步实验用法

**第 1 步：在离线仓打包量化权重**

```bash
git clone https://github.com/feifeibear/MAGI-2-Preview-Quant.git
cd MAGI-2-Preview-Quant && pip install -e .

magi2-quant quantize \
  --src /path/to/MAGI-2-preview-bf16 \
  --dst /path/to/MAGI-2-preview-nvfp4-4over6 \
  --recipe nvfp4-4over6 \
  --num-gpus 8
```

**第 2 步：在本分支开启实验性 NVFP4 运行时**

```bash
MAGI2_QUANT_ENABLE=1 \
MAGI2_CKPT_ROOT=/path/to/MAGI-2-preview-nvfp4-4over6 \
MAGI2_SM120_SHARED_OVERLAP=0 \
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
  --resolution 1080p --prompt-file assets/sample_000.txt --output output/
```

> **稳定性约束**：`inference/sm120_quant/runtime_patch.py` 通过 `os.environ.setdefault("MAGI2_SM120_SHARED_OVERLAP", "0")` 将默认值设为 `0`（仅作默认回退，不阻止外部显式覆盖）。**当前明确不支持在 NVFP4 路径开启 `MAGI2_SM120_SHARED_OVERLAP=1`**——`flashinfer.gemm.gemm_base._get_cache_buf` 的工作区缓存键为 `(name, device)`（无 CUDA stream 隔离），双流并发调用 `mm_fp4` 曾复现非有限值与黑帧；保持 `SHARED_OVERLAP=0` 是当前唯一推荐回退基线。

---

## 七、本分支在线系统改动与历史 8-NFE 实测记录（独立新口径）

> **口径声明**：本节所有性能数字均来自**独立新增的 540p / 272p 单分支 8-NFE 历史直接墙钟测试（v2 测量脚本、base 未蒸馏权重、无 Refiner）**，**绝不替代、不混比**第二节 100+5 步 1080p 完整请求基准表，也不追溯宣称已在本分支 HEAD 上重跑全 rank 验收。

### 1. 本分支在线代码改动清单（按模块区分）

1. **分布式 P2P 初始化修复（`inference/pipeline/entry.py`）**：在 `dist.init_process_group(backend="nccl")` 前显式调用 `torch.cuda.set_device(local_rank)` 并传入 `device_id=torch.device(f"cuda:{local_rank}")`，减少多卡环境下 NCCL 回退 SHM 的概率（需宿主机驱动与容器 `libcuda` 版本匹配及允许 PCIe P2P 访问的运行时环境）。
2. **DPM-Solver 小矩阵 CPU FP64 求解（`inference/pipeline/sampler.py`）**：将 2×2 / 3×3 的 `torch.linalg.solve` 改在 CPU FP64 执行（**独立于 P2P 修复**）。仓内 `tests/test_sm120_quant_and_bench_v3.py` 仅验证纯 CPU FP64 数值精度与 CPU 端求解耗时，不代表含 GPU H2D/D2H 搬运后的端到端耗时收益。
3. **冻结规格校验与计数辅助模块（`bench/bench_15s_waterfall_v4.py`）**：仅包含 6 个 fail-closed 辅助函数（PyAV 探针 schema 适配、独立冻结规格门禁、全 rank 有限值聚合与异常分母保全汇总），**不是**可直接执行完整 8 卡推理的独立 runner。

### 2. 历史 8× SM120 直接单路径墙钟对照（v2 脚本、base 权重、`SHARED_OVERLAP=0`）

> **历史测量边界**：以下数据记录自先前 `v2` 单路径墙钟测量（rank0 媒体红线检查；`15s` 规格为 `189` 帧 @ `12.5 fps` = `15.12 s` 视频流 vs `15.00 s` 音轨，存在 `120 ms` 帧量化流尾差且未做感知声画同步验收）。

| 模型与配置 | 分辨率与原生帧数 | 样本数 | SHM (`PW=0`) P50 | P2P P50 | 差异说明 |
|---|---|---:|---:|---:|---|
| **原版未量化 BF16**（`EP=8, FA2, bf16 exchange`，含运行补丁） | `896×512` (`540p_15s`, 189f) | n=2 warm | **43.339 s** | **36.061 s** (`PW=0`) | 纯 P2P 变化 **-16.79%**（小样本观察，非 100+5 步成绩） |
| **`nvfp4-4over6` + SM120 NVFP4**（`U4×R2, EP4, SO=0, PW=0`） | `896×512` (`540p_15s`, 189f) | n=3 warm | **21.144 s** | **17.024 s** (`PW=0`) | 纯 P2P 省 **4.120 s (-19.49%)** |
| **`nvfp4-4over6` + SM120 NVFP4**（`U4×R2, EP4, SO=0, PW=1` *实验候选*） | `896×512` (`540p_15s`, 189f) | n=3 warm | — | **16.299 s** (`PW=1`) | 仅 `POINTWISE=1` 实验候选在 P2P 基础上再省 **0.725 s** |
| **`nvfp4-4over6` + SM120 NVFP4**（`U4×R2, EP4, SO=0`） | `896×512` (`540p_10s`, 125f) | n=3 warm | **12.904 s** | **9.676 s** (`PW=1`) | **联合优化（P2P + 实验性 `PW=1`）**合计 -25.02%（非纯 P2P 单因素） |
| **`nvfp4-4over6` + SM120 NVFP4**（`U4×R2, EP4, SO=0`） | `448×256` (`272p_15s`, 189f) | n=3 warm | **4.672 s** | **3.358 s** (`PW=1`) | **联合优化（P2P + 实验性 `PW=1`）**合计 -28.12%（非纯 P2P 单因素） |
