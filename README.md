# MAGI-2 Preview · RTX PRO 6000 Blackwell

**简体中文** · [English](README.en.md)

面向 **8× NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120）** 的 MAGI-2 Preview 推理实现。在相同 CP8/EP8 配置下，10 秒有声视频的最低完整请求耗时为 **429.33 秒，比兼容 BF16 基线快 2.70×**。最高热态预览 MFU 为 **41.46%–41.69%**，80% 目标仍未达到。

## 八卡实测

同一提示词、seed 42、CPU Qwen 文本编码、预览 100 步、精炼 5 步。表中完整请求从模型初始化结束计至 MP4 保存完成，预览每步耗时取后 99 步均值。每个配置测了一次完整请求。MFU 按实际计算精度加权。

| 运行预设 | 完整请求 | 热态预览每步 | 预览 MFU |
|---|---:|---:|---:|
| `baseline` · BF16 兼容基线 | 1,158.25 s | 4.283 s | 30.03%–30.18% |
| `latency` · 最低延迟 | **429.33 s** | **2.351 s** | 29.95%–30.11% |
| `mfu` · 最高预览 MFU | 480.19 s | 2.909 s | **41.46%–41.69%** |

最低延迟预设使用 Sage2 注意力、FP8 专家和投影、FP8 通信、双 BF16 mHC 投影，以及单卡分块 VAE。相对 BF16 基线，完整成片的视频 SSIM 为 0.8382，音频波形余弦为 0.6285。相同真实 latent 单独替换 VAE 时，画面 SSIM 为 0.9942。质量敏感的场景另有经过三步逐元素验证的 BF16 配置。[完整结果](docs/results.md) · [复现参数与保真对照](docs/benchmark.md)

## 与官方实现对照

| 实现与硬件 | 同一 10 秒有声视频的完整请求 | 相对同机 BF16 |
|---|---:|---:|
| SandAI 官方发布，8× Hopper | 官方未报告此负载的耗时 | — |
| 上游 BF16 兼容移植，8× RTX PRO 6000 | 1,158.25 s | 1.00× |
| 量化预览 DiT、保留原解码，8× RTX PRO 6000 | 957.63 s | 1.21× |
| 再加入双 BF16 mHC 和分块 VAE，8× RTX PRO 6000 | 429.33 s | 2.70× |

官方发布要求八张 Hopper。原版 FA3 和 MoE 默认 tile 在 SM120 上无法执行。同机对照沿用上游权重、并行方式和采样参数，使用 FA2 加 learned sink、兼容的 BF16 MoE tile，以及各组共同的 BF16 精炼 attention。官方技术报告、仓库和模型卡均未给出可用于此表的 Hopper 推理秒数。[官方仓库](https://github.com/SandAI-org/MAGI-2-preview) · [官方模型卡](https://huggingface.co/sand-ai/MAGI-2-preview) · [技术报告](https://sand.ai/blog/magi-2-preview)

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

## 安装

验证环境使用 Linux、Python 3.12、CUDA 12.8 开发工具链、PyTorch 2.8.0+cu128 和 FlashAttention 2.8.3。需要八张可见的 SM120 GPU、主机上的 FFmpeg 和 libsndfile，以及只读挂载的完整 MAGI-2 Preview checkpoint。以下命令在仓库根目录运行。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt soundfile ninja wheel
python -m pip install --no-build-isolation flash-attn==2.8.3
```

`latency` 预设还使用 SageAttention 的 CUDA 内核。用相同的 Python 与 CUDA 环境构建实测版本。

```bash
TORCH_CUDA_ARCH_LIST=12.0 python -m pip install --no-build-isolation \
  'git+https://github.com/thu-ml/SageAttention.git@eed55afe8c3213a2e32a7d6aec150fd79d6e49f5'
```

可选的 Sage3 NVFP4 实验需要额外构建支持 learned sink 的扩展，见[复现说明](docs/benchmark.md)。上游 Hopper 容器的构建配方保存在 `Dockerfile.hopper`。

## 运行

将 `MAGI2_CKPT_ROOT` 指向已挂载的模型根目录。三个预设均调用模型的正式推理入口，默认使用仓库内的公开示例提示词，输出到 `output/<预设>/sample_000.mp4`。

```bash
export MAGI2_CKPT_ROOT=/weights
bash scripts/run_sm120.sh baseline
bash scripts/run_sm120.sh latency
bash scripts/run_sm120.sh mfu
```

可用 `--prompt` 或 `--prompt-file` 更换输入，用 `--output` 指定输出目录。查看某次原始测量的热态计算量和 MFU 可运行以下命令。

```bash
python bench/summarize.py measurements/primary/highfull_metrics.json
```

## 来源

模型代码基于 SandAI 的 MAGI-2 Preview 提交 `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`。本仓库已合入 SM120 算子和 PyTorch 2.8 eager 兼容修改。代码使用 Apache-2.0 许可证，模型权重另行获取。[上游源码](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) · [原版使用说明](README.upstream.md) · [模型权重](https://huggingface.co/sand-ai/MAGI-2-preview) · [许可证](LICENSE)
