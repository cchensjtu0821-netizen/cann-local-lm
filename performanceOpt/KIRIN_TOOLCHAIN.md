# Kirin 9030 离线编译工具

## 本机结果 · 2026-12-28

**首选 [手机单图测试包](outputs/KPLM_Kirin9030_Decode0_FP16_Smoke.zip)**。内含 [内嵌权重的 OMC](outputs/kirin9030_core/decode_0/compiled/model.omc)、6 个测试输入、3 个 PyTorch CPU 参考输出、校验清单和对拍程序。使用方法见 [测试包说明](outputs/kirin9030_core/decode_0/README.md)。使用合成权重，已编译第 0 个语言层的单步 Decode。Prefill 已导出 Ascend IR 和权重，尚未编译。无真实 CKPT 权重、分词器或手机运行记录。

| 编译结果 | 9030 FP16 对照版 | 推荐上机版 |
| --- | --- | --- |
| 文件 | [外置权重 OMC](outputs/kirin9030_fp16/decode_0/compiled/model.omc) | [单文件 OMC](outputs/kirin9030_core/decode_0/compiled/model.omc) |
| 数据组织 | 合并 QKV，图内比较掩码 | Q、K、V 分别投影，主机输入 BOOL 掩码，True 表示屏蔽 |
| 图大小（字节） | 437,171，另需 weight 目录 | 61,774,853，含权重 |
| AIcoreEngine 计算节点 | 15，其中 4 个 MatMulV3 | 17，其中 6 个 MatMulV3 |
| AICPU 计算节点 | 2，Less 和 SplitV | 0 |
| 执行流 / 事件 | 2 / 1 | 1 / 0 |
| ATC 模式 1 检查 | [对照图](outputs/cann-logs/baseline-graph.json) | [上机图](outputs/kirin9030_core/decode_0/placement.json) |

两版都保留 FusedInferAttentionScore、SwiGlu、AddRmsNorm。对照版生成时记录了本机临时路径，已用本地软链接保持索引可解析，仅供本机分析。两版的权重组织、输入和矩阵乘数量不同，不能单凭节点数推断性能。

[编译日志](outputs/cann-logs/kirin9030_core-decode_0-embedded.log) 中建图和收尾均成功。[ATC 模式 6](outputs/cann-logs/core-info.log) 报告 Kirin9030 和 9.3.0，同时提示 om_info_list 缺失。模式 1 完整读取图，输入输出类型和形状与清单一致。未确认当前手机固件能否加载。[9 项 CPU 回归](outputs/cann-logs/regression-final.log) 通过，测试数据生成时已逐项比对 10 个参数与导出权重的原始字节。

### 复现推荐上机版

仅在新目录复现，现有目录有防覆盖保护。第一、三步用 README 的 PyTorch 导出环境，编译使用独立子进程。文件映射堆是本机的低内存实验选项，源码和构建辅助文件在 `outputs/cann-memory/`。内存充足的开发机用标准编译器，去掉 `KPLM_FILE_HEAP=1 taskset -c 0`。

```bash
python3 scripts/kplm_export.py --backend cann --synthetic --deep --host-mask --kinds decode prefill --out outputs/kirin9030_core
KPLM_FILE_HEAP=1 KPLM_EMBED_WEIGHTS=1 taskset -c 0 bash scripts/compile_kirin9030_fp16.sh decode_0 outputs/kirin9030_core
python3 scripts/kplm_decode_fixture.py
(
  source scripts/kplm_cann_env.sh
  graph="$PWD/outputs/kirin9030_core/decode_0/compiled/model.omc"
  atc --mode=6 --om="$graph"
  atc --mode=1 --om="$graph" --json="$PWD/outputs/cann-logs/core-graph.json"
  python3 scripts/check_kirin_graph.py "$graph" outputs/cann-logs/core-graph.json
)
```

## 从哪拿 cann_lm_compile

[实施手册 §2.4](kirin9030_vlm_guide.md#24-拉取代码仓切基座分支并构建) 说明了完整打包流程。在 cann-local-lm 中执行 `bash build.sh --pkg` 后，从 `build_out/cann_local_lm_converter-*.run` 解包即可获得编译器。完整打包还涉及 OHOS 引擎。仅编译 Linux 侧工具可用仓库的 `bash build.sh third_party` 和 `bash build.sh cpp`，默认输出 `build/cann_lm_compile`。本机源码见 [CMake 目标](../cann_local_lm/converter/export/csrc/CMakeLists.txt#L93) 和 [主程序](../cann_local_lm/converter/export/csrc/tools/compile_main.cc)。

## 下载和核验

下载目录为 `$HOME/cann-local-lm/performanceOpt/outputs/toolkits`。从该目录执行 `sha256sum -c SHA256SUMS` 对比本地归档。三个新增包均核对了 OBS ETag 与文件 MD5、包内声明的 SHA-256 与压缩载荷。校验记录用于检测文件变化，未验证独立发布者签名。

| 文件 | 出处及用途 |
| --- | --- |
| [rc003 / Mobile-Station 9.3.0](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run) | [仓库构建指南](../docs/zh/build_guide.md#L42) 给出的 Linux x86_64 基础包。运行时子包包含 `x86_64-linux/data/platform_config/Kirin9030.ini`。 |
| [rc003 / Kirin 9030 ops 9.3.0](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run) | 仓库以 X90 为例。按其文件名规则换成 kirin9030 后，实际下载并查到 9030 的 CV、Math、NN、Transformer 子包及 opbase。与上行一起用于 Ascend IR 编译。 |
| [rc005 / kirin9030.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/kirin9030.run) | [华为 CANN Kit 开发准备](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-preparations) 的[文档快照](https://github.com/liasica/harmonyos-skills/blob/master/harmonyos/references/harmonyos-guides/cannkit-preparations.md) 列出的平台插件。包内有 `kirin9030/config/kirin9030.ini` 和 JSON，安装脚本指向 `cann-*/omg/tools/platform`。文档配套基础包 9.2.0、扩展包 7.0.1.1。 |
| [CANN-Kit-tools-7.0.1.0.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/CANN-Kit-tools-7.0.1.0.run) | 已有扩展包，含 OMG 和 platform 说明。未确认其与 rc005 插件的兼容性。 |

注意基础包外层 [version.info](outputs/toolkits/rc003/info/version.info) 写有 9.1.0，内层 GE、Runtime、opbase 与 9030 算子均标为 9.3.0，详见[子包记录](outputs/toolkits/rc003/info/components.txt)。安装后应复核实际目录及版本。

## 本机独立构建与单图测试

本机已完成工具包和算子包安装。安装日志位于 `outputs/cann-logs/install-*.log`，实际安装根目录为 `outputs/Ascend/cann-9.3.0`，GE 编译器和 Runtime 均报告 9.3.0。以下安装命令供新环境复现。在接受[华为最终用户许可协议](outputs/toolkits/rc003/info/script/eula_cn.txt)后使用交互式安装，基础包和 ops 保持相同路径。这里只使用 rc003。当前仓库的脚本按 `ASCEND_HOME_PATH/x86_64-linux` 找头文件和库。

```bash
cd $HOME/cann-local-lm/performanceOpt
install_root="$PWD/outputs/Ascend"
export HOME="$PWD/outputs/cann-home" TMPDIR="$PWD/outputs/tmp-cann"
mkdir -p "$install_root" "$HOME" "$TMPDIR"
bash outputs/toolkits/rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run --install --install-path="$install_root"
bash outputs/toolkits/rc003/Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run --install --install-path="$install_root"
find "$install_root" -name set_env.sh -o -iname '*kirin9030*' | head -40
```

按实际安装目录选取基础包的 set_env.sh。项目里已单独准备 CMake 3.28.4 与 nlohmann_json 3.11.3，脚本直接构建 csrc 中的编译器及插件，限制为单任务以降低内存占用。缺依赖时才需执行注释内的 pip 命令。

```bash
cd $HOME/cann-local-lm/performanceOpt
# python3 -m pip install --target=outputs/toolkits/build-deps cmake==3.28.4 nlohmann_json==3.11.3
# python3 -m pip install --target=outputs/cann-python -r scripts/requirements-cann-compile.txt
(
    source scripts/kplm_cann_env.sh || exit 1
    bash scripts/build_cann_lm_compile.sh || exit 1
    python3 scripts/kplm_compile.py outputs/kirin9030_fp16 --graph decode_0
)
```

### 这台机器的处理记录

* `outputs/cann-compiler/` 下的 `cann_lm_compile`、`libtorch_delegate_backend.so`、`libcustom_pass_plugin.so` 已完成构建和动态库检查。该编译器在 x86_64 Linux 运行，手机端还需对应的推理引擎。
* 当前图为 FP16。源码环境启用的 INT4 Python 插件 `transdata_cpu.py` 在 GE 以单文件方式导入时触发相对导入错误。仅在此 FP16 子环境中取消量化插件路径。量化图需另行验证。
* C++ 加载器根据整个路径中是否包含 decode 或 prefill 决定权重表。单图导出使用 `graphs.single`。编译脚本通过相对路径 `single.json` 读取单图，并在独立临时工作目录生成 `onlinec`，原始索引和参数保持不变。已通过图提取与 GE 初始化。
* 本机约 1.6 GiB 内存、无交换空间。常规构建的编译器在 GE 初始化时发生严重内存压力。为本机另行链接了使用 jemalloc 文件映射的实验版主机程序和 Python 3.10 启动器，放在 `outputs/cann-memory/`。临时文件位于项目内，进程结束后释放。仅将该目录加入编译子进程的 PATH。保留标准构建供内存充足的环境使用。
* `GE_JIT_COMPILE=0` 优先使用配套算子二进制。TE 并发设为 1。日志中的 Linux 端进程内存与耗时不能用于评估手机。

### Kirin 9030 融合注意力的输入约定

原始 `outputs/deep_cann/decode_0` 的固定 256 个历史位置加当前 1 个位置导致 `KV_S=257`，无法满足 arch31 对带掩码的 FusedInferAttentionScore 的 32 字节行对齐要求。见 [原始日志](outputs/cann-logs/deep_cann-decode_0-bin.log)。保留原始文件供对照。新导出位于 `outputs/kirin9030_fp16/`，权重 SHA-256 与原始两图一致。

| 图 | 历史 K 和 V 各自的形状 | 掩码形状 | 当前块起始列（从零开始） |
| --- | --- | --- | ---: |
| decode_0 | [1,6,255,128] | [1,1,1,256] | 255 |
| prefill_0 | [1,6,240,128] | [1,1,16,256] | 240 |

主机保留 256 个位置的逻辑窗口。每次按上表打包历史，未用槽位在掩码中屏蔽。第 241 个历史位置开始需切换到单步图，禁止截去有效历史。当前块按因果顺序开放，只有有效位置的 delta K/V 可追加到历史。此变更仅适用于 Kirin9030 的深度融合 CANN 路线，旧图与新图输入尺寸不同。CPU 回归涵盖空历史、7 个有效位置和满窗口，见 [测试日志](outputs/cann-logs/regression.log)。

按 README 配置导出环境后，用全新的输出目录运行 `python3 scripts/kplm_export.py --backend cann --synthetic --deep --kinds decode prefill --out outputs/kirin9030_fp16`。本机低内存编译使用以下命令。已存在 compiled 的图会被保护，要求先选用新目录。

```bash
cd $HOME/cann-local-lm/performanceOpt
KPLM_FILE_HEAP=1 taskset -c 0 bash scripts/compile_kirin9030_fp16.sh decode_0
python3 scripts/check_kirin_cache.py
```

请逐步检查返回值。当前 `decode_0` 是合成权重单图。即便生成 `compiled/model.omc`，仍需在目标手机上验证加载、运行和数值。完整生成还需要真实权重、其他图和端侧调度。

## Mobiinfer 路线

[Mobiinfer 环境配置](https://github.com/IPADS-SAI/Mobiinfer-HarmonyOS#环境配置) 的示例组合是 `DDK-tools-next-6.1.1.0.zip` 和 `kirin9030-plugin-next-6.1.1.0.zip`。该路线由 OMG 编译 ONNX。新版本插件和旧版本 ZIP 的目录、打包方式有差异，不能直接断定可互换。保持 rc005 插件和 rc003 算子包分开存放。

## Kirin 9050 · 单步 Decode

[OMC](outputs/kirin9050_omg/decode_0/model.omc) · [测试包](outputs/KPLM_Kirin9050_Decode0_FP16_Smoke.zip) · [张量约定](outputs/kirin9050_omg/decode_0/README.md) · [编译日志](outputs/kirin9050_omg/decode_0/compile.log) · [执行图](outputs/kirin9050_omg/decode_0/graph.json)

本机 Mobile-Station 有 Kirin9050.ini，但缺少目标 OPP 的 tbe/config/kirin9050。[GE 初始化失败记录](outputs/kirin9050_cann/compile.log)。保留 9030 工具链不变，另在 outputs/kirin9050_omg/tools 解包 CANN-Kit-tools-7.0.1.0.run 和 rc005/kirin9050.run。后者是 DDK 平台插件。解开 tools_ascendc/package 的 Python wheels 后，AscendC 能识别目标。首轮缺少 te_fusion 的混合分区产物仅作诊断，交付包使用最终版本。

复用 outputs/deep_mobi/decode_0 的合成 ONNX。ONNX Runtime 基础优化在导出侧提前计算静态表达式，避免 OMG 为常量折叠创建临时 CPU 分区。对 7 个有效历史位置的样例，优化前后 CPU FP32 最大绝对差 4.77e-7。重建会重新对比样例，调用 OMG 编译和回读，运行 Mobiinfer 的 validate_compile_log，再验证目标、子图、张量和参考数据。需要本机已解包的工具目录、outputs/deps、outputs/cann-python 和相邻的 Mobiinfer-HarmonyOS 仓库。参数为新建目录名，已有目录会被保护。

首次准备时，将两份安装包放在 `outputs/toolkits/CANN-Kit-tools-7.0.1.0.run` 与 `outputs/toolkits/rc005/kirin9050.run`。在新建的 `outputs/kirin9050_omg/tools/` 下执行 `python3 ../../../scripts/kirin9050_omg/extract.py`，再执行 `tar -xzf kit/ddk_external_tools.tar.gz`。将 `tools_ascendc/package/*.whl` 解压至该目录的 `python/` 子目录。需要先准备 `outputs/deep_mobi/decode_0/model.onnx` 及配套的 `cpu_fixture_7/`。

```bash
cd $HOME/cann-local-lm/performanceOpt
bash scripts/kirin9050_omg/rebuild.sh new_decode
```

编译日志报告 kirin9050 和 NPU:1, CPU:0。保留 Read platform version error! 警告，尚未验证手机固件兼容性。此结果不代表 9050 Pro 支持或全模型推理。完整测试说明见上方张量约定。
