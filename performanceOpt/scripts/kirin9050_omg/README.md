# Kirin_PerceptionLM · Kirin 9050 单层 Decode 上机测试

以下说明适用于本机生成的 9050 测试包。仓库只收录复现脚本，工具和数据准备见[工具链说明](../../KIRIN_TOOLCHAIN.md)。

本包只含第 0 个语言层的单步解码图，使用合成权重。它可以验证手机兼容性和数值，不能生成文本。未在手机执行，未验证 9050 Pro。无需外置权重。测试应用需另备。

## 上机

1. 解包后在当前目录运行 `sha256sum -c SHA256SUMS`，macOS 可用 `shasum -a 256 -c SHA256SUMS`。
2. 将 `model.omc` 和 `fixture/input_*.bin` 放入签名测试应用可读目录。用 CANN Kit / HiAI 离线模型接口加载，记录机型、系统、加载返回码及实际张量描述。若加载失败，请保留对应的 hilog。
3. 按下表索引绑定输入，执行一次。文件为小端 FP16 连续数组。以设备报告的内存布局处理补齐。请勿与 9030 测试包混用。

| 索引 | 张量 | 形状 | 每份字节 |
|---|---|---|---:|
| 输入 0 | hidden | [1,1,1536] | 3072 |
| 输入 1、2 | cos、sin | [1,1,1,128] | 256 |
| 输入 3 | mask | [1,1,1,257] | 514 |
| 输入 4、5 | past_k、past_v | [1,6,256,128] | 393216 |
| 输出 0 | y | [1,1,1536] | 3072 |
| 输出 1、2 | delta_k、delta_v | [1,6,1,128] | 1536 |

mask 为加性掩码。位置 0 至 6 和 256 为 0，其他位置为 -10000。导出三个净输出，剔除补齐字节，传回电脑，在本目录用 Python 3.10+ 比较。

```bash
python3 compare.py y.bin delta_k.bin delta_v.bin
```

脚本报告各输出的余弦相似度和最大绝对误差。参考值由 ONNX Runtime CPU 对 FP16 舍入后的输入执行 FP32 图并将输出转为 FP16 得到。脚本未预设阈值。

## 编译依据和限制

使用 Mobiinfer 路线导出的 ONNX，经 ONNX Runtime 基础优化折叠静态形状，再由 CANN Kit tools 7.0.1.0 的 OMG 和 DDK_PLATFORM_PLUGIN_100.600.020.010 编译。compile.log 可查 soc_ver: kirin9050、单 NPU 分区和保存成功记录。graph.json 由 OMG 模式 1 从成品回读，包含 1 个 NPUCL 子图、0 个 CPUCL 子图，外层仍有 3 个 CastT。不能据此推断手机端全部开销或推理速度。

编译器提示 Read platform version error!，并有算子匹配、路径探测及退出时的内存释放诊断。工具返回成功，能回读模型。模型与具体手机固件的兼容性仍待实测。
