> **历史实验** · 当前正式版本和完整环境见 [9050 复现入口](../../../../KIRIN9050.md)。本页的默认值和原目录仅适用于当时的实验。

# Kirin 9050 的 W4A8 单图解码与分块预填充

2026-12-30，CMM-AL10，Kirin9050Pro_v2_0。以下数据使用同一份 v84480 随机 FP16 权重派生的量化权重。建议从 [最新汇总](tuning_summary.csv)、[逐轮结果](tuning_runs.csv)、[逐步结果](tuning_tokens.csv) 或 [详细 JSON](tuning.json) 复核。先前的 FP16、混合 W4A8、W4A16 和四种 W4A8 图划分见[基线报告](BENCHMARKS.md)。两个批次分开记录，方便核对测试时间和运行条件。

## 当前默认配置

[手机内存带宽实测](BANDWIDTH.md)单列 NPU 持续读取、整机共享内存压力测试和物理峰值估算。

[最新实测与各方案说明](EXPERIMENTS.md)列出权重预取、四核分片、NPU 选词、优化预填充和全内置版的逐项对照。120 token/s 只按单请求标准自回归计分。历史并发对照已单独归档。新测量的读取、解包与乘加效率见[单请求瓶颈与优化空间](LIMITS.md)。

`phone.sh` 默认选择 `pick4`。文本用 `opt6` 处理前 6 个位置，图文用 `opt14` 分 5 批处理前 70 个位置。最后一个输入位置和后续的每个生成步都调用一次解码图。NPU 在完成 28 层和全词表评分后，先在四个核上分别选出最高分，再从四个候选中选出一个，平分时取最小 ID。手机 CPU 负责查表、准备位置系数、调度和 KV 回写。精简版只回传选词结果和新增 KV，详细检查使用保留全词表输出的 `picktrace`。

默认组合三轮各 64 步，文本首词 27.02 ms、解码 96.49 token/s，图文首词 94.85 ms、解码 94.21 token/s。图文已预先算好视觉特征。文本最快的三轮均值 97.21 token/s 用的是相同的解码图和原来的 `pf6`。单请求尚未达到 120 token/s。

## 上一轮基线 vs4

用 `vs4` 做单图 decode，文本用 `pf6` 预填充，图文用 `pf14`。输入为已知提示，可以一次处理多个位置。自回归生成时每个新词都依赖上一个结果，逐步执行。表中每个测试都运行三个进程，各自从零初始化 KV。加载耗时与首词耗时分开计，首词时间从输入准备计至第一次完整输出头及贪心选词完成。吞吐为合计步数除以三轮 decode 墙钟总时间，P95 按全部单步耗时线性插值。

| 输入 | 轮数 × 后续生成步数 | 加载均值 ms | 首词 ms | 输入位置/s | Decode token/s | 每步 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 个文本位置 | 3 × 64 | 564.87 | 31.79 | 220.22 | **96.74** | 10.337 | 10.843 |
| 64 个视觉向量 + 7 个文本位置 | 3 × 64 | 687.33 | 117.27 | 605.42 | **92.66** | 10.792 | 11.538 |
| 7 个文本位置 | 3 × 192 | 660.72 | 30.77 | 227.52 | **93.32** | 10.716 | 11.340 |
| 64 个视觉向量 + 7 个文本位置 | 3 × 160 | 674.75 | 119.19 | 595.68 | **91.38** | 10.943 | 11.479 |

三轮短文本 decode 为 96.77、96.69、96.77 token/s。长测指输入长度不变，增加后续生成步数。最长测试仍在 256 槽 KV 范围内，未做数分钟的温控稳定性验证。未固定和测量实际芯片频率。每组分别启动进程，表中的最优小差异可能受调频、调度和温度影响。

**计时范围。** 使用随机输入和权重，batch 1，28 层、隐藏维 1536、FFN 5120、12 个查询头和 6 个 KV 头，词表 84,480。NPU 执行 28 层、最终 RMSNorm 和完整 lm_head，禁止 CPU 算子回退。本节的 vs4 由手机 CPU 做嵌入查表、准备旋转系数、提交图、增量 KV 回写、有限值检查和选词。图文使用手机 CPU 预先输出的 64 个视觉向量。单次 512×512 随机图像 ViT 约 7.012 秒，未计入这些首词数据。真实模型的分词、语义质量和量化精度损失仍需训练权重和正确的裁词表映射验证。

## 各个方案到底改变了什么

### 图和权重

OMC 是编译好的离线模型。单图表示 28 层和输出头在同一张解码计算图中，一次提交得到输出头结果和各层的新增 KV。基线返回完整 logits，精简版在图内完成选词。部署时另有独立的 FP16 输入嵌入表。外置权重在进程加载时绑定到输入张量，后续每步复用。外置与内置都由 NPU 做投影。它们的主要区别是文件组织、加载方式和能否在两张图之间共享同一份投影码。

| 基线代号 | 每个解码步的实际工作 | 3 × 64 文本 token/s |
|---|---|---:|
| three | 先跑 14 层，再跑 14 层，最后跑输出头，3 次同步调用 | 65.84 |
| all28 | 单图，前 28 层的 INT4 投影码均预先绑定，输出头内置 | 89.56 |
| large28 | 单图，前 18 层的投影码预先绑定，剩余 10 层和输出头内置，OMC 223.3 MiB | 90.75 |
| single28 | 单图，全部投影和输出头内置，OMC 486.5 MiB | 90.27 |

这台手机实际加载并执行了 510,148,246 字节的单 OMC，验证了本设备和本运行路径可超过 200 MiB。未测出平台文件大小上限。全内置版维护时少一个权重文件。后续分块方案复用外置权重，避免为每种 prefill 长度复制整个解码模型。约 77 MiB 的解码 OMC 还要配 429,391,872 字节的 `banks.bin`。这文件持有 28 层的 INT4 投影码，`large28` 只使用前 18 层。单图会减少跨图提交和中间状态交接，NPU 仍要读权重、读写片上缓冲及 KV。

### 精度和算子

- FP16 使用半精度。历史混合 W4A8 在 CPU 上执行主要投影和注意力，NPU 执行 FP16 输出头。W4A16 自定义算子为 INT4 权重配 FP16 激活，采用 Vector 解包和计算。
- 新 W4A8 的 197 个逻辑投影使用分组长 128 的有符号 INT4 权重和 FP16 缩放系数，逐 token 动态 INT8 激活。硬件把 INT4 解压到 INT8，Cube 执行 INT8 乘加并生成 INT32 分组结果，向量单元按分组做 FP32 反量化累加，算子间和 KV 为 FP16。原生 OMG 的 DynamicDequant 仍无法直接编译，本路径把相应计算写进自定义算子。
- `gqa_all28` 和 `gqa_fast28` 比较循环展开。长文本 87.77 和 87.57 token/s，长图文 86.00 和 86.69，收益不足以单独替换。
- `control` 是本次同设备、同输入、同调度的逐位置对照。文本和图文首词分别为 81.93 和 794.59 ms。`pair` 使用 `ov4`，每 4 个量化组交换一次双缓冲，穿插数据搬运、Cube 和向量反量化。
- `static` 与 `wide` 均用 `os4`，给 Cube 内核分配固定的片上地址，并合并每个 tile 的系数搬运。`static` 对两种输入都按 6 个位置处理，`wide` 把图文改成 14 个位置一批，三轮图文首词由 180.20 ms 降到 117.30 ms。
- `flat` 用 `of4` 合并连续权重的数据搬运。`l1` 用 `ol2` 将权重经 L1 再送到 L0B。`vec` 在 `os4` 的基础上，给残差归一化、SwiGLU 和注意力也分配固定片上地址。上一轮基线为 `vec`，同一配置的长测为 `vec_long`。
- `pf6` 与 `pf14` 都在 NPU 上跑全部 28 层。一个权重块只需读入和解压一次，供同一批中多个位置复用。每个位置独立量化，注意力只能看到自身及之前的 KV。预填充图与解码图按端口共用 28 层 KV 和预绑定权重，末尾填充行不会写回。文本先跑 6 个位置，再用解码图算第 7 个位置和首词。图文先跑 5 × 14，再算第 71 个位置和首词。此后每个 token 只调一次解码图，包含全词表投影。日志中 `head_ms=0` 表示没有单独给融合的输出头计时。

## 上一轮 vs4 距离 120 token/s 还差多少

vs4 短文本平均 10.337 ms/步，达到目标需要 8.333 ms/步，仍差 2.003 ms，吞吐需提高约 24.0%。其中同步执行调用占 10.250 ms，包含运行时、调度和 NPU 计算，无法直接分离成芯片内核耗时。图外剩余约 0.087 ms，KV 回写约 24.59 μs，选词约 15.18 μs。

按每步遍历 509,718,528 字节投影码与缩放值一次估算，vs4 对应 49.31 GB/s，目标对应 61.17 GB/s。这是按模型大小折算的有效吞吐，未实测 DDR 流量，也没有包括 KV、激活读写或运行时开销。现有数据不足以承诺 120，也不能据此认定 120 是硬件上限。分块 prefill 可以共享权重。逐 token 的真实 decode 无法预先知道下一步输入，此处没有把并行输入位置折算成生成速度。

## 数值核验

1. `summary.py` 比较云端、本地、真机的编译文件摘要和图分区，核对 988,545,024 个 INT4 码和 7,723,008 个缩放值对应的打包范围。早期缓存逐元素重算在上级目录的 `offline.py`。128×128 基向量测试全部 16,384 项匹配，第一层输出投影的 1,536 个数值也逐项匹配。
2. 文本和图文各前三次全词表输出，共 506,880 个 FP16 logits，四种图划分和主力优化版均逐字节一致。独立 PyTorch W4A8 参考用相同设备前缀重算，Top-1 共 6/6，文本最低余弦 0.997279，图文 0.997778。参考和设备之间有浮点差异。
3. `tuning.py` 额外比较每种输入完成 32 步后的完整 28 层 KV，大小为 22,020,096 字节，按手机端 SHA-256 与基线核对。每轮生成 ID 含首词，与相同输入的长序列参考逐个比较。独立 PyTorch 参考只覆盖前三个位置。测速轮关闭抓取，剔除文件写入。
4. 量化算法和 FP16 本身的差别应另看[基线报告](BENCHMARKS.md)的同一首位置对比。W4A8 与 FP16 的首位置 Top-1 在两种输入上都不同。设备和同量化参考一致只能验证实现，无法评价真实任务精度。

## 复测

在 Mac 的 `$WORKSPACE/kplm_random_1b/full` 执行。建议只连接目标手机，多个设备时指定 TARGET。首次部署给命令加 `INSTALL=1`，会先查手机 SHA-256，再按需传入当前模型、执行器和数据。默认工作目录为手机上的 `/data/local/tmp/kplm_full_20261230a`。脚本使用单独日志，不覆盖正式样本。

```bash
bash dyn.sh speed90/nd/run
INSTALL=1 bash speed90/nd/phone.sh text 64
INSTALL=1 bash speed90/nd/phone.sh image 64
bash speed90/nd/phone.sh text 192
bash speed90/nd/phone.sh image 160
INSTALL=1 MODEL=pick4 PROMPT_GRAPH=pf6 bash speed90/nd/phone.sh text 64
INSTALL=1 MODEL=vs4 bash speed90/nd/phone.sh text 64
INSTALL=1 MODEL=vfull bash speed90/nd/phone.sh text 64
MODEL=single28 bash speed90/nd/phone.sh text 64
MODEL=three bash speed90/nd/phone.sh text 64
PROMPT_GRAPH=none MODEL=vs4 bash speed90/nd/phone.sh text 64
```

运行参数为 PERF=4、BAND=0、PRIORITY=3，仅给本进程的提交线程设置 PIN=0x4000，不修改系统调度。脚本依赖本工作区的 hdc、嵌入表、各模型及其校验文件，图文还需手机此前输出的 `results/vit_phone.bin`。该 CPU 核掩码只在这台手机上验证过。另用 `PROMPT_GRAPH=opt6`、`opt14`、`pf6`、`pf14` 或 `none` 指定预填充图。

## Linux 编译

云端目录为 `/home/admin/cann-local-lm/performanceOpt/scripts/kplm9050/nd`。在已有 CANN、OMG、custom9050、工具链环境和 custom_weights 的服务器上执行。安装过程使用独立 nd9050 私有目录。构建脚本会拒绝覆盖同名 OMC，请为每次复编更换输出名。变体编译会暂时替换私有工具链中的源文件，结束时恢复，按顺序运行。

```bash
source /home/admin/kplm_random_1b/env.sh
cd /home/admin/cann-local-lm/performanceOpt/scripts/kplm9050/nd
bash install.sh
bash variant.sh fresh_pick 28 cube_static.cpp 4 0 1 0 2
bash pf_variant.sh fresh_opt6 6
bash pf_variant.sh fresh_opt14 14
python3 bounded.py fresh_pf6 stack 0 28 0 28 6
python3 bounded.py fresh_pf14 stack 0 28 0 28 14
bash variant.sh fresh_vs4 28 cube_static.cpp 4 0 1
python3 bounded.py fresh_single28 stack 0 28 1 0
```

产物在 `/home/admin/kplm_random_1b/ndbuild`。外置模型配套的 `banks.bin` 可在有权重缓存的环境中用 `python3 dump_banks.py` 生成。输入缓存来自本机的 `full/speed90/weight_cache` 或 Linux 的 `/home/admin/kplm_random_1b/custom_weights`。更换模型需重新适配归一化参数、形状和打包权重。现有随机模型归一化权重为 1。

## 离线复核

最新压缩包内的 `kirin9050_v84480_benchmarks.zip` 为首批 21 组固定快照。外层为后续对照和数据。可在解压后的外层目录运行 `shasum -a 256 -c SHA256SUMS`，再用 Python 3.11+ 执行 `python3 tuning.py`。脚本从原始日志检查图划分、KV、所选 token 及用时，生成单请求汇总、逐轮、逐步三张 CSV 及一份 JSON。整模 OMC 与权重不打进测试资料压缩包，若本机同目录下有 OMC，会另外做真实文件哈希检查。可另用 `python3 stream_report.py` 复算诊断图和前后两次环境对照。仓库工作区还可执行 `python3 reference.py single_text single_image` 和 `python3 summary.py` 独立重算初始基线，这两项需要原始权重、缓存、NumPy 和 PyTorch。
