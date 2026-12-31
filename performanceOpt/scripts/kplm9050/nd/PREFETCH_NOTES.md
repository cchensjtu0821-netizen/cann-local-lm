# 麒麟 9050 末层权重预取验证

2026-12-30，Kirin9050Pro_v2_0，v84480 随机权重。服务器 ccec 和成品 ELF 的 `.comment` 标识均为 clang 15.0.5，构建号 `9d36e31106d9`，构建时间 `2026-10-31T23:26:08+08:00`。成品链接器为 LLD 15.0.5。以下代码偏移只对应本轮编译。

## 两个实验分别测什么

`prefetch_head.cpp` 把最后一次残差加法、RMSNorm、INT8 激活量化和完整词表投影放进同一个算子。四核各自计算同一份 1536 维归一化结果，按交错顺序各处理 55 个 384 行的词表块。这样每个核都能直接消费自己提前读入的权重。每个输出仍按 12 个分组的原顺序做 FP32 逐项乘加，最后转为 FP16。

- `KPLM_PREFETCH_HEAD=1` 为默认值。每核先发出首个词表块的 9 KiB 尺度搬运和首两组各 24 KiB 的压缩权重搬运。MTE2 在载入 L0B 时硬件解压，向量单元可以同时计算末层残差、归一化和激活量化。Cube 在权重和量化激活均就绪后启动。
- `KPLM_PREFETCH_HEAD=0` 保留相同的算子融合与分组计算，将上述三次搬运移至量化激活写入 L1 之后。
- 两种配置都读取完整的 64,880,640 字节压缩权重和 2,027,520 字节尺度，每个分组只读一次。开关调整首波 228 KiB 搬运的发起时机。沿用原始的双缓冲和分组累加处理后续块。

`prefetch_down.cpp` 单独检验跨算子缓存效果。只替换最后一层、权重由外置 bank 提供的 down 投影。必须让 down 的第四个输入和后续 head 的第三个输入引用同一份原始权重。检查编译后模型是否复制了常量，必要时在运行时核对地址。

- `KPLM_PREFETCH_DOWN=1` 为默认值。每核在最后一组 down 权重已发出后，额外读取一个 24 KiB 的压缩头部权重块至独立 L1 区间 `[32768,57344)`。各核读取起点为 0、294912、589824、884736 字节，总额外流量为 96 KiB。使用普通只读 DMA，退出算子前排空流水。
- `KPLM_PREFETCH_DOWN=0` 保留同一接口、相同的实际 down 计算，省去额外 DMA。
- 后续 head 始终按照原有 GM 地址读取权重。预读进入 L1 的数据在 down 结束后即可丢弃。缓存是否保留、是否命中以及是否加速均需真机对照。

两个算子均为四核且无额外 workspace。使用 FP16[84480,384] 作为原始压缩字节载体，按位重解释，不做浮点转换。先固定 down 配置比较 head 的两个开关，再固定 head 配置比较 down 的两个开关。检查文本和图文的完整 logits、KV 摘要、逐步 token。交替重复测试并报告波动，单次端到端差异无法证明某级缓存命中。

## SDK 和机器码证据

平台文件 `$kit/tools/platform/kirin9050/config/kirin9050.ini` 的 AICoreSpec 给出单核 128 KiB L0B、1536 KiB L1、120 KiB 可用 UB。编译目标为 `dav-l510`，静态断言通过，`__NPU_ARCH__ == 5101`。下表的路径相对 `$ASCEND_HOME_PATH/x86_64-linux/asc/impl/basic_api`。

| SDK 源码和行号 | 该平台的实现 |
|---|---|
| `kernel_operator_cache_intf_impl.h` 51–74、159–187 和 `dav_5161/kernel_operator_cache_impl.h` 30–34 | 5101 走 dav_5161。DataCachePreload 不支持，MultiDataCachelinePreload、两种 Prefetch 的实际发射只对 9201/9202 编译。 |
| `kernel_operator_block_sync_intf_impl.h` 63–64、238–275 和 `dav_5161/kernel_operator_sync_impl.h` 28–67 | SyncAll 和 SoftSyncAll 只调用本核 PipeBarrier。提前启动下一任务、等待前任务和跨核通知均不支持。没有证据可依赖跨算子核绑定或 L1/L0B 数据保留。 |
| `kernel_tensor_impl.h` 1740–1755、`utils/kernel_utils_macros.h` 226–245 | 可表达 L2 缓存策略提示。设置提示不会自动发起搬运，也没有为下一算子锁定缓存的保证。 |
| `dav_5161/kernel_operator_mm_impl.h` 261–278、`dav_5161/kernel_operator_data_copy_impl.h` 199–204 | 支持 GM 到 L0B 的解压加载，以及普通 GM 到 L1 搬运。 |

`prefetch_sdk_probe.cpp` 只用于编译与反汇编，不注册到模型。在与 `compile_kernel.sh` 相同的 ccec 编译参数下加 `-DCASE_ID=N`，为各配置指定独立目标文件，再用 `llvm-objdump -d` 比较指令。实测 0 空函数、1 Prefetch、2 DataCachePreload、3 MultiDataCachelinePreload 的指令串相同。4 SyncAll 与 5 PipeBarrier 的指令串也相同。编译器生成的通用 DCCI 收尾在对照组也存在。

独立 ccec 测试使用 `-O2 --cce-aicore-only --cce-aicore-arch=dav-l510 -std=c++17`。开关前后按函数名比较，head 的 5 个向量函数共 180 条机器码、down 的 4 个向量函数共 149 条机器码分别逐条一致。down 开启时在最终组的 MATMUL_TO_L1（0x5e8）与 M_FIX 事件（0x614）之间，0x60c 处出现一条 MOV_OUT_TO_L1_ALIGN_V2.b8。关闭时没有该指令。

| 独立编译的 head 对象 | 激活 UB→L1 | MTE3→MTE2 等待 | 首两组 GM→L0B |
|---|---|---|---|
| `KPLM_PREFETCH_HEAD=0` | 0x274 | 0x2d4 | 0x2e0、0x2f8 |
| `KPLM_PREFETCH_HEAD=1` | 0x2d4 | 0x318 | 0x14c、0x168 |

在本轮生成的 `ahead0.omc` 与 `ahead1.omc` 中，各有九段可执行 ELF 代码，前八段逐字节一致。最后一段的 ELF 起点均位于文件偏移 80,730,433，代码段 `.text` 从该 ELF 的 0xb0 处开始，长度分别为 2764 和 2776 字节。下表列出各指令相对该代码段的字节偏移。它们证明编译后发射顺序确实变化，不单独证明运行时间缩短。

| 模型 | 激活 UB→L1 | MTE3→MTE2 等待 | 首两组 GM→L0B |
|---|---|---|---|
| ahead0 | 0x2a4 | 0x2f4 | 0x300、0x318 |
| ahead1 | 0x308 | 0x350 | 0x1a8、0x1b8 |

本轮文本和图文各三个位置的完整 logits 及 KV 摘要，ahead0 和 ahead1 均与 basekv 逐字节一致。

## 本轮版本标识

| 文件 | SHA-256 |
|---|---|
| `prefetch_head.cpp` | `cb0e3664648fe8a1913254facb527ca1e6ba07e313656fc281f94cdabc8574e1` |
| `prefetch_down.cpp` | `991e003be3559e519e939f4bae133bae183dffc9ffb88f10c3a8ff9b43aa24a7` |
| `ahead0.omc` | `42a62eb661b78760bb13c8f6e1f632a89d5bb2db74fbd51f08b8275f05f744cb` |
| `ahead1.omc` | `d676eeefdca8b9397af51819704215e4642732ab09cc9cc38e63656411355978` |
