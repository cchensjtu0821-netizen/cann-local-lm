> **历史实验** · 当前正式版本和完整环境见 [9050 复现入口](../../../KIRIN9050.md)。本页的默认值和原目录仅适用于当时的实验。

# 9050 端侧单 token 推理编译

工作目录为 /home/admin/cann-local-lm/performanceOpt/scripts/kplm9050。依赖现有的 /home/admin/kplm_random_1b/env.sh、decode_0/model.onnx、v84480/random_fp16.pth 和私有工具副本 custom9050。脚本按这份随机模型的图节点序号、各层归一化权重为 1、词表 84,480 和固定 KV 长度 256 编写。更换模型时先核实这些条件。

## W4A8 的自定义 AscendC 算子

后续单图与分块 prefill 实现在云端本目录的 nd 子目录，本机镜像在 full/speed90/nd。自定义算子保留 INT4 权重，使用每个 token 的动态 INT8 激活和分组反量化。详见 nd/README.md。先前分图产生的 72 个旧 OMC 已按 SHA-256 归档到 Mac 并从服务器清理，重建时使用新输出目录或按归档清单恢复。

## 已验证的 W4A16 构建路径

在现有服务器的算子注册环境中运行下列命令。pack.py 检查 ready 标志，各构建脚本检查 .ok 文件。已有输出会跳过。如果要改权重或内核，应先为新实验分配独立输出和缓存目录，以免命中旧结果。

```bash
cd /home/admin/cann-local-lm/performanceOpt/scripts/kplm9050
source /home/admin/kplm_random_1b/env.sh
python3 pack.py
bash build.sh 29 30 $(seq 0 27)
bash normhead.sh 28
bash build_single.sh 28
```

split_graphs 中 g00 至 g27、g29、g30 和 norm_graphs/g28.omc 组成正式推理路径。手机上最后一个文件改名为 g31.omc。custom_graphs/g28.omc 仅用于单测输出头。OMG 的 FP16 参数指定输入和输出类型，打包权重为每个字节存两个有符号 INT4 的 INT8 常量，缩放值为 FP16。

## 自定义算子

gemv/op_kernel/kplm_w4_gemv.cpp 为四核 Vector 内核，gemv/op_host 为形状和 tiling 注册，gemv/framework/onnx_plugin 为 ONNX 注册。build 目录只保留注册元信息。服务端已有通过 msopgen 和 kplm.json 生成的工程骨架，特别是 stage.sh 所需的 gemv/cmake/util。仓库未打包厂商 SDK 和完整生成树。

已有私有工具副本时，依次运行 python3 kit_header.py、bash plugin.sh、bash stage.sh、python3 adapter.py、python3 postproc.py 可重建注册和内核适配。kit_header.py 在本目录生成插件专用头，adapter.py 与 postproc.py 只改 custom9050 中的副本。切勿向系统目录安装这些兼容性调整。

整层直接替换投影的初版在 OMG 的 customAutoPartition 阶段发生 elementary_lib 和 ascendc_lib 冲突。正式构建使用分图。fused.py 和 fused.sh 是独立实验，在 fused_graphs 中用显式归约重写注意力，和正式产物隔离。

2026-12-30 设备实测使用 7 个固定文本 ID 和 84,480 词表的随机模型，包含最终 RMSNorm 和完整 lm_head。正式 W4A16 分图版三轮各 32 步合计 6.48 tokens/s，64 个预计算视觉向量加 7 个文本 ID 时为 6.43 tokens/s。独立交替对照中分图版 6.477 tokens/s，合图实验 5.981 tokens/s。合图实验使用云端独立编译的第 0、1 层，其余层在本地向同形状图副本填入对应权重。减少调用没有提高 decode 吞吐。此正式分图版保留作 W4A16 基线。
