# Preview MoE 的 EP、TP 与通信流水

Preview 的 36 个 MoE 层各有 12 个路由头，每头 256 个专家，top-6，头宽 256，中间宽 1280。下列布局均使用八张卡处理一个请求，attention 保持 CP8。配置文件的 `cp_size` 和 `ep_size` 均保留为 8。

| `MAGI2_SM120_EP` | 专家布局 | 每张卡的计算与通信 |
|---|---|---|
| `active` | EP8，六个有效 owner 各存两头 | 六卡处理所有 token，另外两卡参与 token 交换。线上的无效头已排除。 |
| `replica4` | 两个连续的 EP4 组，各保存全部专家 | 组内每卡持有三个头，各组处理半数 token。省去跨组的专家通信。 |
| `ep4-tp2` | EP4，每个 owner 用两张卡切分专家 FFN | Gate/up 沿输出维切分，down 沿输入维切分，宽度各为 640。TP 对由相距四个 rank 的两卡组成，先 all-gather 该 owner 的 token，再对 down 的部分结果做 reduce-scatter。 |

`replica4` 每层每卡存储 754,974,720 个路由矩阵权重，BF16 占 1,509,949,440 字节，FP8 数据占 754,974,720 字节，另计 FP8 缩放因子。TP2 所需的路由矩阵减半。BF16 TP2 改变 down 投影和 top-k 合并的舍入顺序。使用 FP8 专家时，各 TP 分片分别确定权重量化尺度。

用 `MAGI2_SM120_EP_CHUNKS=2` 可以将本地 token 一分为二。独立 CUDA 流提交各块的专家交换，主流等到各自输入就绪便执行路由和专家，回传结果按输入顺序拼接。`MAGI2_SM120_SHARED_OVERLAP=1` 还可以同时执行共享专家。每份工作负载应分别测量这两个开关。

## 复现三步对照

按 [基准说明](benchmark.md) 准备权重、PyTorch 和 FlashAttention。将每次运行的空目录挂为 `/out`，同一容器分配八张空闲 GPU。两次分别将以下 `MAGI2_SM120_EP` 设为 `active`、`replica4`，其余开关相同。

```bash
export MAGI2_CKPT_ROOT=/weights PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
export MAGI2_SM120_PREVIEW_ATTN=fa2 MAGI2_SM120_MOE=bf16
export MAGI2_SM120_POINTWISE=exact-tree MAGI2_SM120_SHARED_OVERLAP=1
export MAGI2_SM120_FIXED_COMBINE=1 MAGI2_SAVE_FULL_DIAGNOSTIC=1
export MAGI2_SM120_EP=replica4
export TORCH_COMPILE_DISABLE=1 MAGI_COMPILE_COMPILE_MODE=NONE
export NCCL_ALGO='^NVLS' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --standalone --nproc_per_node=8 bench/preview_only.py
```

计时覆盖完整 40 层前向。三步使用已发布的 Preview 权重及同一个 seed 42，经真实采样器调度。文本条件为固定合成 embedding。完整视频和音频 latent 可在各自的 `complete-latents.pt` 中比较。运行 `torchrun --standalone --nproc_per_node=8 bench/expert_transfer.py` 单独测量八卡同时从 pinned host memory 搬运一个专家分片的耗时。

逐步耗时、各试验开关、配对 latent 指标与 H2D 样本见 [RTX 6000D 实测](../measurements/6000D/expert_parallel.json)。

## 6000D 的计时与显存取舍

在 FA2、tuned BF16 专家、exact-tree、固定 top-k 累加和共享专家重叠的相同条件下，第二、三步的完整 40 层前向均值为 EP8 6.158 秒，EP8 两块流水 5.929 秒，双 EP4 复本 5.619 秒，EP4 两块流水 5.620 秒。后三组的最终视频 2,752,512 个元素和音频 16,000 个元素都与 EP8 对照逐位相同。EP4×TP2 为 6.280 秒，其最终视频、音频相对 L2 分别为 29.62% 和 10.17%。

单独测量八卡同时从固定页内存向各自 GPU 复制一个完整分片，七次重复的最慢 rank 中位数对应约 14.22 GB/s/卡。双 EP4 复本每卡每层的 FP8 拷贝为 53.09 ms，BF16 为 106.20 ms。若每个采样步都串行换入 36 层，单算搬运约为 1.91 或 3.82 秒。TP2 的分片大小减半。上述前向测量均将路由专家常驻显存，H2D 是单独的拷贝测量，实际预取能覆盖多少时间还取决于同时运行的计算和集合通信。

在 Sage2、FP8 路由专家、FP8 线传、FP8 dense 和 bf16x2 mHC 的低延迟组，EP8、EP4 复本、EP4 复本加共享专家重叠依次为 3.626、3.391、3.282 秒/步。最快一组相对固定 BF16 基线的最终视频、音频 latent 相对 L2 为 35.51%、45.01%。该组三步使用原子累加，包含低精度算子和不同累加顺序共同造成的差异。

NVFP4 权重打包要求每个本地矩阵的 K 可整除 64、N 可整除 16。发布权重的 TP2 局部形状为 gate/up 256×640、down 640×256；两个 TP rank 各自计算量化尺度并合并部分输出。实测项目和后端开关以对应 JSON 记录为准。

另外将 FA2+FP8 专家和 FP8 线传两边都切为固定合并，EP8、EP4 为 5.228、4.931 秒/步，最终完整的音视频 latent 仍逐位相同。它们的 PyTorch 已分配显存峰值分别为 48.83、62.83 GiB，缓存分配器保留峰值分别为 50.74、62.85 GiB。峰值取八个 rank 的最大值，包含加载及 BF16 权重打包为 FP8 的过程。

再次启动相同的 Sage2 / EP4 / 共享重叠配置，预热后均值为 3.280 秒/步，PyTorch 峰值已分配显存为 62.91 GiB。按同一套 4.8001074 PFLOP/步的有效矩阵运算计数，第一次试验从 EP8 的 165.46 提高到 182.84 TFLOP/s/卡。

单独固定 FA2、exact-tree、固定累加和共享重叠，并将路由专家换成原生 NVFP4 后，完整 40 层的 EP4 复本为 5.522 秒/步，EP4×TP2 为 6.200 秒/步。实测的 PyTorch 已分配显存峰值为 61.35、35.61 GiB；TP2 的最终视频和音频相对完整 EP4 复本的 L2 为 26.55%、18.68%。

## 固定注意力布局的四组对照

在三步命令的基础上，四组均使用以下设置，并用 `bench/verify_factorial.py` 替换诊断启动命令中的 `bench/preview_only.py`。每组单独启动进程并挂入新的 `/out`，使用同一权重和 seed。该诊断在每个 rank 记录实际进入的 CFG attention、Sage2、融合 QKV 交换与 INT8 投影次数。

```bash
export MAGI2_SM120_ULYSSES=4 MAGI2_SM120_RING_LAYOUT=cfg
export MAGI2_SM120_EP=replica4 MAGI2_SM120_SHARED_OVERLAP=1
export MAGI2_SM120_EXCHANGE=fp8 MAGI2_SM120_FUSE_QKV_EXCHANGE=1
export MAGI2_SM120_PREVIEW_ATTN=sage-int8-fp8 MAGI2_SM120_DENSE=fp8
export MAGI2_SM120_POINTWISE=1 MAGI2_SM120_MHC=bf16x2 MAGI2_SM120_FIXED_COMBINE=1
```

令 `MAGI2_SM120_MOE` 分别取 `fp8` 和 `nvfp4`。各自测两种投影配置。预设投影组执行 `unset MAGI2_SM120_ATTN_PROJ`，符合条件的 QKV 使用 dense FP8，attention 输出投影使用 BF16。另一组设置 `MAGI2_SM120_ATTN_PROJ=int8-row`，QKV 和 attention 输出投影均使用逐行 INT8。两组的 MoE split projection 均保留 FP8。NVFP4 组需将 `MAGI2_NVFP4_LIBRARY` 指向对应 SM120 共享库。

| 路由专家 | Attention 投影 | 秒/步 | 有效 TFLOP/s/卡 | 视频 / 音频相对 L2，对第一组 |
|---|---|---:|---:|---:|
| FP8 | 预设 | 2.9666 | 202.25 | 0 / 0 |
| FP8 | INT8-row | 2.9318 | 204.66 | 39.69% / 30.78% |
| NVFP4 | 预设 | 3.1213 | 192.23 | 31.66% / 40.44% |
| NVFP4 | INT8-row | 3.0846 | 194.52 | 33.42% / 34.38% |

在两种投影下，换成 NVFP4 专家使每步分别多 154.61、152.80 ms。在 FP8、NVFP4 专家下，换成 INT8-row 投影使每步分别少 34.82、36.64 ms，两因素的耗时交互为 −1.81 ms。这些差值来自两个预热后步骤的均值。每张卡在三个步骤累计执行 120 次 CFG attention 和 120 次融合 QKV 交换。Sage2 按 packed segment 调用，前四卡各 120 次，后四卡各 240 次。两种 INT8-row 配置均实际打包了 40 层 QKV 与输出投影。两种专家权重格式由实装张量确认。完整的逐组质量和单因素配对差异保存在测量 JSON 的 `factorial` 字段中。
