# 模型适配与性能验证

已生成两个平台的单层 Decode OMC，均使用合成权重，尚未真机验证。

- Kirin 9050 使用 OMG 编译。[上机测试包](outputs/KPLM_Kirin9050_Decode0_FP16_Smoke.zip) · [模型](outputs/kirin9050_omg/decode_0/model.omc) · [输入输出](outputs/kirin9050_omg/decode_0/README.md)
- Kirin 9030 使用 cann_lm_compile 编译。[上机测试包](outputs/KPLM_Kirin9030_Decode0_FP16_Smoke.zip) · [两版编译结果](KIRIN_TOOLCHAIN.md)

两版缓存长度与掩码格式不同，请分开使用。


## 仓库版使用说明

从仓库根目录进入 `performanceOpt/` 运行示例。下文 `outputs/` 链接指向本机生成的实验产物。模型、权重、工具包、测试数据和缓存不随 Git 分发。模型快照只包含源码和配置。

[Kirin 9050 单层测试说明](scripts/kirin9050_omg/README.md) · [构建记录](KIRIN_TOOLCHAIN.md) · [演示文稿](Kirin_PerceptionLM_部署与算子融合.pptx) · [PDF](Kirin_PerceptionLM_部署与算子融合.pdf)

## 目录约定

| 路径 | 用途 |
| --- | --- |
| `checkpoints/<模型名>/original/` | 用户提供的原始配置和源码，保留文件名与相对导入关系 |
| `checkpoints/<模型名>/SHA256SUMS` | 原始文件的 SHA-256 校验清单 |
| `scripts/` | 后续适配和性能测试入口，按用途命名 |
| `tests/` | 对应的回归测试 |
| `outputs/` | 本地生成的适配副本、性能报告和临时产物，Git 忽略 |

适配脚本应读取原始目录，将结果写入独立输出目录。新增脚本时记录依赖、运行命令、输入输出和验证环境。性能数据需注明设备型号、软件版本、精度、输入形状、预热次数和计时口径。

## Kirin_PerceptionLM

[原始快照](checkpoints/kirin_perception_lm/original/) 来自 2026-12-28 提供的文本，包含配置和六个 Python 文件。未提供权重、分词器文件或完整运行环境。

从仓库根目录校验快照完整性

```bash
(cd checkpoints/kirin_perception_lm && sha256sum -c SHA256SUMS)
```

### 适配前注意事项

- `modeling_kplm.py` 的 `Kirin_PerceptionLM.forward()` 会打印输入并执行 `assert 0`，默认会中断。自定义 `generate()` 直接调用语言模型生成。
- `modeling_qwen3.py` 中调用 Hugging Face 注意力接口的代码已注释。实际调用 `dopt_lm.modules.attention.ScaledDotProductAttn`，其实现未随附。仅凭 `eager` 配置无法确定底层算子。
- `modeling_smolvlm.py` 在模块加载时直接导入 `flash_attn`。视觉层按 `config._attn_implementation` 选择实现，不能仅凭 `use_flash_attn=true` 判断实际后端。

## Kirin 9030 双路线导出实验

此目录下的 [导出入口](scripts/kplm_export.py) 调用 [静态模块](scripts/kplm_blocks.py)。固定 512×512 单图、无补边、batch 1。只针对上面的配置。缺少训练权重时必须显式使用 `--synthetic`，每类只导出一个代表图，输出不能用于生成有意义的回答。

- CANN 采用 cann-local-lm 8347b50 的 RMSNorm、RoPE、GE 转换注册、TorchDelegate Lite 和 epair 打包。该版本的模型注册表没有 Kirin_PerceptionLM，通过模块级接口导出。FP16 epair 的目标参数 Kirin9030 只指定转换目标，后续还要验证平台支持。Lite 模式关闭自动模式融合。
- Mobiinfer 采用 7792c871 的 static_kv 稳定归一化、注意力和 external_weights 编译入口。原版 Qwen 视觉导出器限制模型类型和尺寸，故另外构建 FP32 ONNX opset 17。没有生成 MNN 应用包。
- 视觉和语言的 Q/K/V 按输出通道拼接，文本 Gate/Up 也拼接。每层视觉线性投影由 6 次减到 4 次，文本由 7 次减到 4 次。GQA 让相邻的两个查询头共用一组 KV，避免复制 KV。算子数量变化不能直接换算为 NPU 调用或耗时。
- 视觉 patch 输出 1024×768，逐层执行 12 个视觉块，再由 bridge 做 post norm、4×4 空间重排和 mlp1，输出 64×1536。主机对照图像占位符替换词嵌入。真实文本输入需要分词器和 language_model.model.embed_tokens.weight。
- 9030 深度融合 CANN 图的历史长度为 Decode 255、Prefill 240，含当前块共 256 个位置。[打包约定](KIRIN_TOOLCHAIN.md#kirin-9030-融合注意力的输入约定)优先适用。
- 基线文本每层输入包括 hidden、cos、sin、加性掩码、历史 K/V。静态缓存每层两份 [1,6,256,128]。每块 16 个位置或单步 1 个位置，掩码最后 16 或 1 列对应当前块。仅将有效 delta K/V 写回历史对应位置。主机需限制历史加新增不超过 256。依次调用 28 层后取最后有效行，8 个 head 各输出 18992 项，按分片序号拼接为 151936。以上为适配约定，尚未接入手机调度器。
- 注意力按标准 Qwen3 GQA 和半旋转 RoPE 实现。缺失的 DOPT 实现、视觉 FlashAttention、动态切图及真实图文输出均未对拍。

### 重跑

在 performanceOpt 下使用 Python 3.10 隔离环境安装 scripts/requirements-kplm.txt。当前机器已将依赖安装到 outputs 下的独立目录，使用以下环境即可。两库位于 HOME 下。首次生成需要新输出目录，已有 outputs/smoke 可直接运行测试。

```bash
export CANN_LM_REPO="$(cd .. && pwd)"
export MOBIINFER_REPO="${MOBIINFER_REPO:-$CANN_LM_REPO/../Mobiinfer-HarmonyOS}"
export PYTHONPATH="$PWD/outputs/torchcpu:$PWD/outputs/deps:$PWD/outputs/air:$PWD/outputs/extra:$PWD/scripts:$CANN_LM_REPO:$CANN_LM_REPO/torch_delegate:$MOBIINFER_REPO/transformers/llm/export/kirin_llm_offline"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 scripts/kplm_export.py --backend cann --synthetic --out outputs/smoke/cann
python3 scripts/kplm_export.py --backend mobi --synthetic --out outputs/smoke/mobi
python3 tests/test_kplm.py -v
```

用 `--weights /path/to/hf_dir` 替换 `--synthetic` 并另指定全新输出目录，可按层读取 config.json 与一份或多份 *.safetensors。配置必须与原始快照一致。建议先加 `--kinds patch`。真实分片加载路径尚未用实际模型验证。每个输出目录下 manifest.json 记录已完成的图、张量形状与误差，导出中断时可能只有部分图。合成测试固定种子，Prefill 和 Decode 共享相同参数。各阶段独立验证，最终串联仅使用一个视觉块、一个文本层、一个词表分片。

### 编译单图

工具下载、版本核对与独立构建步骤见 [Kirin 9030 离线编译工具](KIRIN_TOOLCHAIN.md)。

只在安装匹配的编译工具及 Kirin9030 芯片支持后运行。先选 decode_0 验证目标算子。CANN 使用单独的 Mobile-Station 编译环境，确保 cann_lm_compile 位于 PATH，退出导出环境并清除其 PYTHONPATH。Mobiinfer 使用前述 Python 依赖和 DDK-tools，调用该库的 compile_external 检查编译分区与外置权重。

```bash
(source scripts/kplm_cann_env.sh && python3 scripts/kplm_compile.py outputs/kirin9030_fp16 --graph decode_0)
python3 scripts/kplm_compile.py outputs/smoke/mobi --graph decode_0 --ddk /path/to/DDK-tools
```

本机已安装 CANN Mobile-Station 9.3.0 和 Kirin9030 ops，已构建 Linux 端 cann_lm_compile。Mobiinfer 的 DDK 配套环境尚未验证。真实部署还需核对图输入输出、外置权重、手机运行时加载和参考结果。不能通过改扩展名或更换为 KirinX90 代替目标验证。

## 更深的融合实验

[融合图、接口与复现方法](KPLM_FUSION.md) 包括 CANN 四层合图、Mobiinfer 分段 KV 与分块视觉注意力、两条路线的贪心词表输出。原始导出默认保留，实验选项需显式开启。
