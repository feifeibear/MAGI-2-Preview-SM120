# MAGI-2 Preview · RTX PRO 6000 Blackwell

**简体中文** · [English](README.en.md)

面向 **8× NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120）**。10 秒有声视频，完整 100+5 步，模型就绪至写完 MP4 最快为 **329.87 秒**（`balanced` · FP8 MoE），相对同机兼容 BF16 的 1158.25 秒加速 **3.51×**。完整请求中，热态预览最高按精度加权 MFU 为 **46.57%–46.82%**，目标为 80%。

## 完整请求与官方实现对照

固定公开提示词、seed 42、预览 100 步、精炼 5 步，输出 1920×1088、249 帧、25 fps 和 44.1 kHz 音频。每行一次完整请求，时间从初始化完成算至 MP4 写毕。冷启动包含加载模型，NAS 缓存可影响结果。热步取后 99 步均值。

| 配置 | 完整请求 | 相对 BF16 | 冷启动至退出 | 热预览 s/步 | 预览 MFU |
|---|---:|---:|---:|---:|---:|
| SandAI 官方，8× Hopper | 未公开 | — | — | — | — |
| `baseline` · BF16 | 1,158.25 s | 1.00× | 1,298.00 s | 4.283 | 30.03%–30.18% |
| 量化 DiT + 原解码 | 957.63 s | 1.21× | 1,057.54 s | 2.427 | 29.06%–29.33% |
| `latency` · CPU Qwen | 429.33 s | 2.70× | 496.32 s | 2.351 | 29.95%–30.11% |
| `latency --text-encoder roundtrip` | 380.08 s | 3.05× | 490.20 s | 2.352 | 29.94%–30.11% |
| `balanced` · FP8 MoE | 329.87 s | 3.51× | 490.53 s | 1.986 | 35.45%–35.65% |
| `balanced` · W8A8 投影 + 固定累加 | 378.91 s | 3.06× | 550.38 s | 1.978 | 34.99%–35.19% |
| `mixed4` · NVFP4 MoE / W8A8 | 341.85 s | 3.39× | 484.94 s | 2.118 | 30.79%–30.98% |
| `mixed4` · QK/PV 均为 INT8 | 424.18 s | 2.73× | 563.90 s | 2.939 | 22.18%–22.32% |
| `mfu` · BF16 attention | 480.19 s | 2.41× | 549.76 s | 2.909 | 41.46%–41.69% |
| `mfu-parallel` · FA2 / FP8 MoE | 397.19 s | 2.92× | 532.45 s | 2.590 | 46.57%–46.82% |

官方仓库、模型卡和研究报告指定 Hopper 或介绍架构，均未给出该请求的官方耗时。上游 FA3 和默认 MoE tile 无法直接在 SM120 运行。同机 BF16 兼容基线保留上游权重、采样步数和 CP8/EP8，并采用 FA2 + learned sink、适配共享内存的 BF16 MoE tile，以及各组共用的 BF16 稀疏精炼 attention。 [SandAI GitHub](https://github.com/SandAI-org/MAGI-2-preview) · [Hugging Face](https://huggingface.co/sand-ai/MAGI-2-preview) · [SandAI Research](https://sand.ai/blog/magi-2-preview)

![各阶段耗时，单位为秒](assets/latency-stages.svg)

加权 MFU 用每种精度的有效 FLOPs 除以对应的稠密峰值，再将各项相加并除以八卡的实测卡秒。区间两端分别按 TF32、FP32 峰值核算少量 FP32 输入的算子。80% 目标沿用这一口径。 [MFU](docs/benchmark.md)

对表中预览 MFU 最高的 `mfu-parallel` · FA2 / FP8 MoE，计入预览与精炼的全部前向后，加权 MFU 为 41.91%–42.10%。以这两个 DiT 的有效矩阵 FLOPs 为分子、模型就绪至成片为分母时为 36.58%–36.75%。 在同一工作量和精度构成下，80% 的预览 MFU 需要约 1.51 s/热步。 [DiT FLOPs](measurements/primary/highparallel_efficiency.json)

### 成片质量

逐帧比较同一提示词和随机种子的完整成片，参照为兼容 BF16。

| 配置 | 视频 SSIM | 音频 PCM 余弦 |
|---|---:|---:|
| `latency --text-encoder roundtrip` | 0.8324 | 0.7195 |
| `balanced` · FP8 MoE | 0.8400 | 0.7909 |
| `balanced` · W8A8 投影 + 固定累加 | 0.8443 | 0.7685 |
| `mixed4` · NVFP4 MoE / W8A8 | 0.8391 | 0.6727 |
| `mixed4` · QK/PV 均为 INT8 | 0.8451 | 0.7719 |
| `mfu-parallel` · FA2 / FP8 MoE | 0.8335 | 0.8032 |

[逐次测量](measurements/primary) · [完整请求各阶段耗时](docs/results.md)

## 各项优化贡献

原机运行完整 40 层预览、固定合成文本和真实权重，每组三步，取后两步平均。每行只在上一行基础上开启列出的选项，节省量为相邻两行热步耗时之差。

| 新增选项 | 热预览秒/步 | 比上一行少 | 相对初始加速 |
|---|---:|---:|---:|
| BF16 兼容基线 | 4.299 | — | 1.00× |
| Sage2 attention + FP8 routed MoE | 3.467 | 0.832 s | 1.24× |
| 跳过空专家头 + FP8 传输 | 3.026 | 0.442 s | 1.42× |
| FP8 视频 QKV / MoE split 投影 + 逐元素算子融合 | 2.429 | 0.597 s | 1.77× |
| 双 BF16 mHC 投影 | 2.350 | 0.079 s | 1.83× |

完整请求另有阶段计时。第一组量化和通信优化使 100 步预览从 434.34 降至 249.75 秒；加入双 BF16 mHC 后为 242.44 秒。分块 VAE 使音视频后处理从 523.42 降至 24.72 秒，节省 498.70 秒。同一行内同时启用的开关只报告组合收益。两个实验的计时边界不同。[三步逐步数据](measurements/primary/preview_ablation.json) · [完整请求和质量](docs/results.md)

### 目标八卡上的并行与融合

以下每行只新增一个开关。固定真实权重、合成文本 embedding、Sage2、FP8 专家、八卡和专家累加顺序。每步取八卡最慢前向，报告三步中的后两步。误差比较相邻两行在第三步后的完整视频和音频 latent。

| 新增选项 | 热预览 s/步 | 节省 ms/步 | 三步后的视频 / 音频 |
|---|---:|---:|---|
| U8、单组 EP8 | 2.3455 | — | 参照 |
| 融合 QKV 排布、编码与解包 | 2.2990 | 46.5 | 逐位相同 |
| U4×R2，按 CFG 切分 | 2.1938 | 105.3 | 相对 L2 23.52% / 47.99% |
| 两组 EP4 专家副本 | 2.0245 | 169.3 | 逐位相同 |
| 共享专家与路由通信、计算重叠 | 1.9756 | 48.9 | 逐位相同 |

合计节省 369.9 ms/步。Sage2 的量化分块随 attention 布局变化。另一组保留相同并行、使用 FA2 和 BF16 投影的三步诊断为 2.5893 s/步，加权 MFU 46.57%–46.82%。[逐卡计时与误差](measurements/primary/transport_ablation.json) · [MFU 分项](measurements/primary/high_mfu_parallel.json)

**只切换专家精度。** FP8 和 NVFP4 两组均使用逐行 W8A8 投影、Sage2、相同并行和固定累加。FP8 的热预览为 **1.978 s/步**，NVFP4 为 **2.118 s/步**，后者慢 7.1%。100 步预览共 205.82 / 218.95 s。这两次完整请求分别为 378.91 / 341.85 s，进入预览前分别耗时 57.71 / 8.09 s。这段差异没有进一步分项，整片差值不能全部归因于专家算子。[成片逐对比较](measurements/primary/paired_mixed_precision_media.json)

**只换 attention 核心。** 在 NVFP4 专家与 W8A8 投影下，Sage2（INT8 QK / FP8 PV）为 341.85 s，双 INT8 核心为 424.18 s。热预览从 2.118 变为 2.939 s/步。对同一 BF16 成片，视频 SSIM 为 0.8391 → 0.8451，音频 PCM 余弦为 0.6727 → 0.7719。 [INT8 QK/PV](measurements/primary/strict4_quality.json)

### 量化和并行各自改变了什么

| 同机对照 | 之前 → 之后 | 差异与质量 |
|---|---:|---|
| RTX PRO 6000，第 2 层 routed MoE，BF16 → FP8 / NVFP4 | 17.280 → 9.739 / 14.850 ms | NVFP4 比 BF16 快 1.16×，权重和尺度占用缩小 3.56×；FP8 时延最低 |
| RTX PRO 6000，CPU → GPU Qwen，CP8/EP8 和其余算子相同 | 429.33 → 380.08 s/完整请求 | 请求节省 49.25 s；冷启动至退出 496.33 → 490.20 s |
| RTX 6000D，保持 BF16，U8 → U4×R2，按 CFG 边界分配 | 6.156 → 5.560 s/热步 | 三步后完整视频、音频 latent 逐位相同 |
| RTX 6000D，保持 BF16，EP8 → 两组 EP4；或保留 EP8 分两块流水 | 6.158 → 5.619 / 5.929 s/热步 | 两条路径的三步 latent 均逐位相同 |
| RTX 6000D，完整低延迟预览，EP8 → EP4 → 再重叠共享专家 | 3.626 → 3.391 → 3.282 s/热步 | EP4 节省 0.236 s，共享专家重叠再省 0.109 s |
| RTX 6000D，refiner BF16 稀疏 attention，长任务优先 | 143.671 → 129.071 ms/次 | 只改变 tile 启动顺序；输出和 LSE 逐位相同 |
| RTX 6000D，FP8 QKV 分发，融合排布和收发端转码 | 12.650 → 11.348 ms/次 | 八卡真实尺寸；传输后逐位相同 |

同一台 6000D 上还固定 U4×R2、双 EP4、共享专家重叠和合并次序，交叉测量了两个量化开关。下表为完整 40 层的三步诊断，后两步取均值。投影预设会对满足条件的 QKV 使用 FP8，输出投影保留 BF16。W8A8 对 QKV 和输出投影均逐行量化。Sage2 attention 核心保持相同。

| routed 专家 | 投影预设 | INT8 W8A8 投影 |
|---|---:|---:|
| FP8 | 2.9666 s/步 | **2.9318 s/步** |
| NVFP4 | 3.1213 s/步 | 3.0846 s/步 |

逐行 W8A8 单独节省约 35–37 ms/步，换 NVFP4 单独增加约 153–155 ms/步。两种改动同时打开时，相对左上角配置的三步视频/音频 latent 相对 L2 为 33.42% / 34.38%。专家 TP2 可减少 GPU 权重占用，在当前 PCIe 机器上完整热步反而更慢。计时来自各行所列硬件和边界。[原机 NVFP4](measurements/primary/nvfp4_experts.json) · [Attention 及精度](docs/attention-parallel.md) · [专家并行、流水与显存](docs/expert-parallel.md) · [传输融合原始样本](measurements/6000D/qkv_exchange.json) · [refiner 调度](measurements/6000D/refiner_schedule.json)

### 专家显存与卸载

8× RTX 6000D，固定 FP8 专家、BF16 通信、U4×R2、EP8 和合并顺序，记录八卡中最大的 PyTorch 去噪峰值。专家常驻显存为 **48.795 GiB、5.187 秒/步**；`--expert-offload trim-padding` 仅移除空专家头占位后为 **32.084 GiB、5.185 秒/步**；`--expert-offload prefetch` 分层从 CPU 预取真实专家为 **16.146 GiB、6.325–6.589 秒/步**。各路径三步后的完整音频与视频 latent 均逐位一致。预取适合显存紧张时选用，原机最低延迟结果使用常驻专家。[复现与逐卡数据](docs/expert-offload.md)

## 安装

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

## 运行

将 `MAGI2_CKPT_ROOT` 指向已挂载的模型根目录。各预设均调用模型的正式推理入口，默认使用仓库内的公开示例提示词，输出到 `output/<预设>/sample_000.mp4`。

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh baseline
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh balanced
bash scripts/run_sm120.sh mfu
```

已有挂载可直接使用。要从公开模型库准备一份本地副本（约 307 GB），可运行 `hf download sand-ai/MAGI-2-preview --local-dir ckpt`，并设置 `export MAGI2_CKPT_ROOT="$PWD/ckpt"`。

可用 `--prompt` 或 `--prompt-file` 更换输入，用 `--output` 指定输出目录。查看某次原始测量的热态计算量和 MFU 可运行以下命令。

```bash
python bench/summarize.py measurements/primary/highfull_metrics.json
```

## 选择量化和并行方式

`balanced` 使用 8 卡，attention 使用 Ulysses×Ring 二维序列并行（USP），U=4、R=2，并在负载允许时对齐 CFG 分支，MoE 采用两组 EP4 副本。共享专家与路由专家并行执行。QKV 的排布、FP8 编码及接收端解包分别融合，refiner 先调度遍历键最多的 query tile。GPU 文本编码使用阶段间 CPU 卸载。

`mfu-parallel` 使用相同的八卡并行和共享专家重叠，预览 attention 核心与投影采用 BF16，专家采用 FP8，mHC 使用 FP32 输入。运行 `bash scripts/run_sm120.sh mfu-parallel` 可复现这一精度配置。

`mixed4` 在 `balanced` 的并行配置上将 routed MoE 的 gate/up/down 改为原生 NVFP4 **W4A4**。每 16 个元素共享一个 E4M3 块尺度。每个专家的 gate/up 和 down 各有一个 FP32 全局权重尺度，router 和 top-k 保留 FP32。Attention 的 QKV 和输出投影为 INT8 W8A8；Sage2 的 QK 为 INT8、PV 为 FP8。也可通过 `--attention int8-qk-pv` 将 QK 和 PV 两次矩阵乘的操作数都设为 INT8，softmax 归一化与 learned sink 修正使用 FP32。量化仅影响预览模型，精炼模型继续使用 BF16。下列命令使用 CUDA 12.8 和 CUTLASS v4.1.0 编译原生库。

```bash
git clone --depth 1 --branch v4.1.0 https://github.com/NVIDIA/cutlass.git
mkdir -p build
bash inference/flash_mh_moe/build_nvfp4.sh cutlass build/libmagi_nvfp4.so
export MAGI2_NVFP4_LIBRARY="$PWD/build/libmagi_nvfp4.so"
bash scripts/run_sm120.sh mixed4
```

可独立更换 MoE、投影、attention 内核、Ulysses 组大小、EP/TP、通信流水和文本编码位置。例如使用 FP8 专家、W8A8 投影与 BF16 attention 核心，或比较 EP4×TP2 的显存取舍。全部开关见 `bash scripts/run_sm120.sh --help`。

```bash
bash scripts/run_sm120.sh balanced --attn-proj int8-row --fixed-combine 1 --output output/fp8-w8a8
bash scripts/run_sm120.sh mixed4 --attention int8-qk-pv --output output/nvfp4-int8-core
bash scripts/run_sm120.sh balanced --moe fp8 --attn-proj int8-row --attention fa2 --output output/fp8-fa2
bash scripts/run_sm120.sh balanced --ep ep4-tp2 --output output/ep4-tp2
```

## 来源

模型代码基于 SandAI 的 MAGI-2 Preview 提交 `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`。本仓库已合入 SM120 算子和 PyTorch 2.8 eager 兼容修改。代码使用 Apache-2.0 许可证，模型权重另行获取。[上游源码](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [原版使用说明](README.upstream.md) · [模型权重](https://huggingface.co/sand-ai/MAGI-2-preview) · [许可证](LICENSE)
