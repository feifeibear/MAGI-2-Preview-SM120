# MAGI-2 Preview 的 SM120 实验复现

公开推理代码固定到 `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`。测试使用 Python 3.12、PyTorch 2.8.0+cu128、FlashAttention 2.8.3，以及本机编译的 SageAttention。模型通过只读目录挂载。程序自带的示例 prompt 已完成扩写，发布版默认关闭联网 prompt enhancement。

## 准备代码

此仓库已合入 SM120 与 PyTorch 2.8 eager 的两项改动。模型的其他 Python 依赖见仓库根目录的 `requirements.txt`。固定上游将 FA3 与仅针对 SM90 构建的 MagiAttention 装在镜像中，本次 SM120 的预览和 refiner 路径改用兼容实现。[上游源码](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)

Sage2 的公开源码提交为 `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`，在相同 PyTorch/CUDA 环境下设置 `TORCH_CUDA_ARCH_LIST=12.0` 编译根目录的扩展。若要测试 Sage3 NVFP4，在该 SageAttention 提交上应用本仓库 `third_party/sageattention/sage3-sm120-lse.patch`，按 `sageattention3_blackwell` 的说明构建，使用 CUTLASS 4.2.1。该修改为 MAGI 的可学习 attention sink 返回自然对数 LSE。[SageAttention 源码](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)

## 固定工作负载

一个 T2V 请求，`assets/sample_000.txt`，seed 42，10 秒，官方 1080p preset。预览 896×512、100 步，refiner 5 步。预览固定 8 个进程、CP8/EP8。每个 CFG 分支有 57,344 个视频 token 和 250 个音频 token，正负文本分别为 2,014 和 429 个 token。两个分支总共对齐填充 17 个 token。空闲 GPU 上的隔离容器可用静态回环 rendezvous。

```bash
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1
export MAGI2_CKPT_ROOT=/weights
export MAGI2_SM120_REFINER_ATTN=triton-ranges
export TORCH_COMPILE_DISABLE=1
export MAGI_COMPILE_COMPILE_MODE=NONE
export NCCL_ALGO='^NVLS'
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MAGI2_SM120_MOE=compat
export MAGI2_SM120_PREVIEW_ATTN=fa2

torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=29654 \
  inference/pipeline/entry.py --resolution 1080p --seconds 10 --seed 42 \
  --num-inference-steps 100 --refiner-num-inference-steps 5 \
  --prompt-file assets/sample_000.txt --output output/bf16
```

同机基础量化组将 `MAGI2_SM120_PREVIEW_ATTN` 设为 `sage-int8-fp8`、`MAGI2_SM120_MOE` 设为 `fp8`，另选输出目录。预览 attention 使用 INT8 QK 和 FP8 PV，路由专家的 gate/up/down 使用 E4M3，路由分数仍从 FP32 操作数计算。仅选用 BF16 调优 tile 时将 `MAGI2_SM120_MOE` 设为 `bf16`。保持完整 A/B 两组的默认 CPU 文本编码和 BF16 refiner。

## 计时与 MFU

`preview_mfu.py capture --trace 新文件 --` 后可接相同的推理参数，放在上面 torchrun 命令的训练脚本位置。每步先同步全部 rank，再计完整 40 层 preview 前向，以最慢 rank 为准。采样器和解码开销另计。完整命令的冷启动时间从启动隔离任务至退出，包括上游模型初始化、NAS 读取、文本编码、去噪、refiner、音视频保存。输入为固定合成文本 embedding 的三步诊断，和正常文本编码并生成完整视频的请求分别报告。

FMA 计 2 FLOPs。按实际两支长度分别平方计算 QK 与 PV，MoE 只计 top-6 路由，不计补齐的空头。BF16 等效 MFU 统一用全部有效矩阵 FLOPs 除以 BF16 峰值、八卡数和秒数。按精度加权 MFU 使用各类 FLOPs 分别除以对应的非结构稀疏峰值，所得理想卡秒之和除以实测卡秒数。RTX PRO 6000 Blackwell Server Edition 采用每卡 467.8 TFLOP/s BF16、935.6 TFLOP/s FP8/INT8；这些值依据官方工作站规格和服务器频率推导，服务器现场读取的最大 SM 时钟为 2430 MHz。对少量 FP32 操作数分别采用 TF32 和 FP32 峰值给出范围。[NVIDIA 服务器产品简报](https://dam-cdn.nvd.orangelogic.com/AssetLink/3km2720jiy76r06ctf8mxg21743p1058.pdf#page=8) · [NVIDIA 架构白皮书](https://www.nvidia.cn/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf#page=45)

## 通信与新增算子开关

- `MAGI2_SM120_EP=active` 仍使用 EP8 和原有专家分片。MAGI 将 12 个 MoE 头补足到 16 个头，末两卡原本分发的是空头。此开关在 NCCL 分块大小中排除空头，六个真实 owner 各自接收相同的数据。
- `MAGI2_SM120_EXCHANGE=fp8` 对预览 Ulysses 和专家同步 all-to-all 采用 E4M3 传输。每个 head 向量独立保存二进制尺度，接收后还原为 BF16。算子测试计入打包和解包。
- `MAGI2_SM120_POINTWISE=1` 启用 SwiGLU7、单模态 RMSNorm 及适用形状的 RoPE 融合实现。
- `MAGI2_SM120_DENSE=fp8` 预先量化 QKV 和 MoE split 投影权重；大尺寸视频模态块和单模态层使用 FP8 输入、FP32 累加与 BF16 输出，小模态块保留 BF16。
- `MAGI2_SM120_PREVIEW_ATTN=sage3-fp4-global` 或 `sage3-fp4` 启用 Sage3 NVFP4，两者的 query 均值分别按分支全序列或分块计算。相应依赖需要应用 LSE 补丁。精度敏感时，对比真实样本完整去噪输出。
- `MAGI2_SM120_REFINER_ATTN=triton-ranges` 按同一 query 组的 K 区间做在线 softmax。实现复用区间元数据，保留 query 组之间原有的稀疏连接和 GQA 关系。

RTX 6000D 是独立测试机器。两台各用八卡；原机数据位于 `measurements/primary/`，6000D 诊断在 `measurements/6000D/preview.json`。

## 用同一输入复核解码器

`MAGI2_SM120_VAE=chunked` 在单张 GPU 上按时间维拆分超过 32 位元素索引范围的 BF16 Conv3d。每段保留卷积核的完整时间感受野，输出按原顺序拼接，外层滑窗尺寸、重叠和裁剪沿用发布版。相同权重与输入的卷积可因 cuDNN 选择不同内核产生舍入差异。

在 6000D 上用只读发布权重和固定合成输入，1080p 的 9 帧中间窗包含多次形状为 1×128×38×544×960 的卷积输入，每个输入有 2,540,175,360 个元素。配对测试得到原窗 79.891 秒、时间切分 3.330 秒。输出 225,607,680 个元素的整体相对 L2 为 0.1963%，最大绝对差 0.015625。仅切换卷积为 channels-last 的独立结果为 4.213 秒、相对 L2 为 0.3426%。

## 指标复核

输出的 JSON 保留各次前向秒数。运行 `python bench/summarize.py measurements/primary/full_metrics.json` 可重算预热后每步秒数、有效 TFLOP/s/卡和两种 MFU。相对 L2 以 BF16 对照张量的二范数作分母。按 seed 对齐仍会受到默认 MoE 原子累加顺序的影响。6000D 的三步 BF16 重复试验给出该配置的观测波动，另附固定合并顺序的重复试验。

完整视频使用 1080p 预设，实际 1920×1088；249 帧/25 fps 对应 9.96 秒视频，音轨为 44.1 kHz。用 `python bench/codec_compare.py bf16.mp4 optimized.mp4` 在装有 ffmpeg 和 ffprobe 的机器上逐帧解码两份视频，计算 YUV SSIM、PSNR 和 PCM 音频差异。单样本指标反映该输入上的生成差异。

## 保真对照

`MAGI2_SM120_FIXED_COMBINE=1` 用路由排序的逆映射按 top-k 槽位顺序累加专家结果，采用 FP32 累加并最终舍入到 BF16。需要审查数值复现性时，两臂都用这个开关。默认推理的 BF16 atomic_add 会随运行改变累加顺序；因此两次同 seed 推理本身也可能产生不同结果。

`MAGI2_SM120_POINTWISE=exact` 保留 PyTorch RMSNorm 的归约次序，以及 SwiGLU / RoPE 中 FP32 运算的舍入边界。与 `MAGI2_SM120_EP=active` 配合，在 6000D 的固定合并三步测例中，视频和音频每个 latent 元素都与固定合并 BF16 基线相同。该结论限定于本次权重、输入和三步调度。

`MAGI2_SM120_MHC=bf16x2` 将 mHC 的窄投影权重表示为两个 BF16 分量，融合 RMS 统计和 FP32 累加。该模式有精度损失。6000D 的单投影相对 L2 为 2.70×10⁻⁶，固定合并下单独启用这个开关，三步后视频与音频 latent 相对 L2 分别为 25.06% 和 12.04%。

`MAGI2_SM120_POINTWISE=exact-tree` 在 PyTorch 2.8.0、SM120 且形状符合已核验分支时，用一个内核复现 PyTorch 的 RMS 归约和舍入；其余受支持形状走两阶段 exact。配合 `MAGI2_SM120_SHARED_OVERLAP=1` 可在独立 CUDA 流计算共享专家并与路由专家重叠，返回时同步依赖。在 6000D 上以固定 BF16 作为两臂的累加规则，同时使用 `MAGI2_SM120_MOE=bf16`、`MAGI2_SM120_EP=active`、`MAGI2_SM120_POINTWISE=exact-tree` 和 `MAGI2_SM120_SHARED_OVERLAP=1`，三步后的完整视频和音频 latent 逐位相同。

## 最低延迟组的启动参数

使用上文同一条 torchrun 命令，改用独立输出目录。在新进程设置以下环境变量，保留 CPU Qwen、8 个 rank、预览 100 步及精炼 5 步。

```bash
export MAGI2_SM120_PREVIEW_ATTN=sage-int8-fp8
export MAGI2_SM120_MOE=fp8
export MAGI2_SM120_EXCHANGE=fp8
export MAGI2_SM120_EP=active
export MAGI2_SM120_DENSE=fp8
export MAGI2_SM120_POINTWISE=1
export MAGI2_SM120_MHC=bf16x2
export MAGI2_SM120_VAE=chunked
```

普通推理命令执行原有采样器。若要同时生成计时数据，可在容器中将此次实验的空输出目录挂载为 `/out`，以 `bench/run_profile.py capture --trace /out/preview.jsonl --` 取代命令中的 `inference/pipeline/entry.py`，模型参数沿用正常入口。每个新请求使用独立 trace 路径。需要重算按精度 MFU 时，运行以下命令。

```bash
python bench/preview_mfu.py summarize /out/preview.jsonl --skip-first 1 \
  --bf16-peak 467.8 --mixed-peaks 935.6 935.6 120 234
```

## 初版 CP8/EP8 高 MFU 组的启动参数

在新进程中沿用 BF16 基线的命令，使用 `MAGI2_SM120_PREVIEW_ATTN=fa2`、`MAGI2_SM120_MOE=fp8`、`MAGI2_SM120_EXCHANGE=fp8`、`MAGI2_SM120_EP=active`、`MAGI2_SM120_POINTWISE=1` 和 `MAGI2_SM120_VAE=chunked`。QKV、split 与 mHC 沿用基线精度。两组 FA2 候选的三步对照显示，进一步启用 dense FP8 可让 2.905 秒/步降到 2.867 秒/步，而严格 MFU 下界从 41.51% 变为 40.45%。正式完整测量选用了前者。

### 精度选择和分项计时

显式设置 FP8 / NVFP4 专家、低精度 attention / 投影或 FP8 传输时，启动程序会检查设备和全局确定性模式。需要固定专家合并顺序来比较量化方案时，使用 `MAGI2_SM120_FIXED_COMBINE=1`。不设置 SM120 精度选项时沿用原有设备路径。

`bench/preview_sections.py` 的 `cp_dispatch`、`cp_return` 计 Ulysses 交换，包括混合并行的行内交换。`cp_cfg_boundary_exchange` 计 CFG 对齐时移动边界 token 的双向总时间；通用 ring 的 KV P2P 落在 `attention_plus_cp`，未独立计时。流水 EP 的分发与回传事件记录在实际通信流上，TP2 时包含对应的 all-gather 和 reduce-scatter。各分项彼此可能重叠，完整前向以 trace 的最慢 rank 时间为准。较早的采集器未覆盖 U4/CFG、流水 EP 或 TP2 的部分调用，历史文件中这些路径缺少分项意味着未采集。

## 目标八卡的并行消融

`python bench/transport_ablation.py --output results/transport --high-mfu` 使用已挂载 checkpoint，依次运行固定累加的五档预览消融，另起进程测量 FA2、FP8 专家和新并行的高 MFU 配置。每次使用独立输出目录。输入和 40 层网络与首页的三步诊断一致。将同一高 MFU 配置用于公开提示词、完整采样和成片，可运行 `bash scripts/run_sm120.sh mfu-parallel`。[原始并行数据](../measurements/primary/transport_ablation.json) · [三步 MFU](../measurements/primary/high_mfu_parallel.json)
