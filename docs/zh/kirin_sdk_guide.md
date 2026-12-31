# Kirin 9050 / 9030 鸿蒙部署指南：SDK、算子包和真机验证

**先选输入格式，再选芯片包。** 已有 ONNX、目标是 Kirin 9050 时，下载 [Mobile-Station 9.3.0](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run)、[CANN Kit tools 7.0.1.0](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/CANN-Kit-tools-7.0.1.0.run) 和 [kirin9050.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/kirin9050.run)。第 4 节提供可独立运行的最小示例，无需模型权重或手机。

| 手里有什么 | 需要什么 | 验证到哪一步 |
|---|---|---|
| ONNX → Kirin 9050 | Linux 上用 OMG 和 `kirin9050.run` | 已编译并回读单层 Decode 和 MatMul 示例。真机待测 |
| Ascend IR / epair → Kirin 9030 | Mobile-Station、9030 ops 和本仓库的 `cann_lm_compile` | 已编译并回读单层 Decode。真机待测 |
| Ascend IR / epair → Kirin 9050 | 需要匹配 GE 的 9050 OPP 算子库 | 本机只有平台配置，GE 初始化失败。未确认可下载的独立 ops 包 |
| 已有 OMC → 鸿蒙手机 | 能加载该模型的应用、手机运行时、签名和 hdc | 可跳至第 6 节。已有可用应用时无需重编引擎 |

这里的 9050 指编译目标 `kirin9050`。尚未验证 9050 Pro 是否共用该目标。单层试验使用合成权重，不能据此推断整机生成速度。

## 1. 下载清单

### Linux x86_64 编译机

下表直链于 2026-12-28 检查。OBS 路径中的 rc003、rc005 是发布目录，具体组件版本请看文件名和包内说明。

| 下载 | 安装位置与用途 |
|---|---|
| [Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run) | 基础工具链。提供 ATC、编译器、头文件和平台配置 |
| [Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run) | GE 的 9030 算子库，装在基础工具链同一前缀下 |
| [CANN-Kit-tools-7.0.1.0.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003/CANN-Kit-tools-7.0.1.0.run) | 含 OMG、tools_ascendc 和配套 Python wheels |
| [kirin9050.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/kirin9050.run) | OMG 的 9050 平台插件，实测包内版本 `DDK_PLATFORM_PLUGIN_100.600.020.010` |
| [kirin9030.run](https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc005/kirin9030.run) | OMG 的 9030 平台插件。已核对文件，未用本组合验证 9030 OMG 编译 |

`Kirin9050.ini` 给出芯片参数。`kirin9050.run` 安装至 `omg/tools/platform/kirin9050`。GE 另查找 `opp/built-in/op_impl/ai_core/tbe/config/kirin9050`。缺此目录时，仅改 `SOC_VERSION` 或复制 9030 目录都不能补齐实现。工具更新可查 [CANN Kit 开发准备](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-preparations/)。

### 手机联调电脑

| 组件 | 用途与获取方式 |
|---|---|
| [DevEco Studio](https://developer.huawei.com/consumer/cn/deveco-studio/) | 创建鸿蒙工程、管理 SDK、构建并签名 HAP。适合首次联调 |
| [HarmonyOS Command Line Tools](https://developer.huawei.com/consumer/cn/download/command-line-tools-for-hmos) | 命令行构建和调试。按**运行工具的电脑**选系统与架构。若页面要求登录，使用华为开发者账号 |
| OHOS Native SDK / NDK | 在 SDK 的 `openharmony/native` 下提供 Clang 和 sysroot，将 C/C++ 编译成手机可加载的库 |
| [hdc](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/hdc/) | 位于 SDK 的 `toolchains`，负责设备连接、安装应用、文件传输和日志 |
| [调试签名](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/ide-signing-auto/) | 单机优先尝试 DevEco Studio 自动签名。手动方式需注册设备并申请证书和 [调试 Profile](https://developer.huawei.com/consumer/cn/doc/app/agc-help-add-debugprofile-0000001914423102/) |
| [CANN Kit / HiAI 推理接口](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-guides/cannkit-model-inference/) | 手机应用通过系统运行时加载模型、绑定张量、执行推理。由手机系统和 SDK 决定可用接口 |

Mac 可作联调电脑。若另一台电脑已有匹配的 SDK 和 hdc，也可直接连接手机。训练卡或 910B 可用于模型校准，下面的离线示例无需加速卡。

## 2. 获取与核验安装包

示例环境为 Ubuntu 22.04 x86_64、Bash、Python 3.10。先确认可用空间。建议在干净目录内操作，避免全局加载其他 CANN 的环境脚本。以下使用独立前缀，后文沿用这些变量。

```bash
export WORK="$HOME/kirin_lab"
export PKG="$WORK/packages"
export PREFIX="$WORK/Ascend"
export CANN="$PREFIX/cann-9.3.0"
export REPO="$HOME/cann-local-lm"
mkdir -p "$PKG" "$WORK"
uname -m
df -h "$WORK"
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-venv python3-pip unzip curl
```

将下载文件按原名放进 `$PKG`。也可用下面的命令下载 9050 所需三包。请先了解对应软件的使用条款。若访问受限，转到开发者下载入口确认版本与账号权限。

```bash
(
  set -e
  cd "$PKG"
  base='https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0'
  for item in rc003/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run \
              rc003/CANN-Kit-tools-7.0.1.0.run rc005/kirin9050.run; do
    curl --fail --location --retry 2 --continue-at - --output "${item##*/}" "$base.$item"
  done
)
```

以下是本次归档的 SHA-256，用来比对文件内容。仍应按发布方要求验证来源与签名。只下载部分文件时，确认所需的每个文件均显示 `OK`，`--ignore-missing` 会跳过缺失项。

```bash
cd "$PKG"
cat > SHA256SUMS.kirin <<'SUMS'
ebf316255fe6a47daeaaa73b9f159282c19d5df1937e51542fa856cdf57c2c41  CANN-Kit-tools-7.0.1.0.run
4e089d8c02e8028668c27470a7347740af1fdaaa00c0a6771bbf541111f4ec16  Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run
b411ea050499e44a94c6389ed550bb532000179781cb4cb8ebdff713b8361a9e  Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run
b935928becba901c9791c2e54c851ad250d57aa473b568dc78a269c9766a60b9  kirin9030.run
1c81715b4688332c40a0aacee080eb2d62b2f06468bafcd35bc1c98b81147f8b  kirin9050.run
SUMS
sha256sum -c --ignore-missing SHA256SUMS.kirin
```

## 3. 安装工具链和 9050 插件

### 3.1 安装基础包

在新的安装前缀下运行，按提示阅读许可并决定是否继续。只走 9030 GE 路线时，完成这一步即可跳到第 5 节。

```bash
mkdir -p "$PREFIX"
bash "$PKG/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run" \
  --install --install-path="$PREFIX"
test -f "$CANN/set_env.sh"
grep -E '^(SoC_version|CCEC_AIC_version|NpuArch)=' \
  "$CANN/x86_64-linux/data/platform_config/Kirin9050.ini"
```

本次读到 `Kirin9050 / dav-l510 / 5101`。基础包外层版本信息和子包版本若不一致，检查实际安装目录及 GE、Runtime 版本。

### 3.2 安装 OMG，随后装平台插件

**请用独立前缀。** 该版本 Kit 安装器会替换原 ATC 入口并重建 `omg/tools`。不要在已有实验环境中直接重装。以下按本次包内安装脚本给出参数，其他版本先看 `--help`。Kit 接收版本目录，插件从父目录查找唯一一个 `cann-*` 子目录。避免把路径再次拼上 `/omg`。

```bash
python3 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python3 -m pip install numpy==1.26.4 onnx==1.17.0 protobuf==4.25.9 \
  sympy==1.14.0 jinja2 pyyaml decorator attrs psutil toml
bash "$PKG/CANN-Kit-tools-7.0.1.0.run" --run --install-path="$CANN"
bash "$PKG/kirin9050.run" --install-path="$PREFIX"
export DDK="$CANN/omg"
ls "$DDK/tools/tools_omg/master/omg" \
   "$DDK/tools/tools_ascendc/set_ascendc_env.sh" \
   "$DDK/tools/platform/kirin9050/config/kirin9050.ini"
cat "$DDK/tools/platform/kirin9050/ddk_platform_plugin_info"
```

本次离线验证用的是在工作目录隔离展开的同版工具和插件，未跑上述整套交互安装流程。若已有独立 DDK，令 `DDK` 指向包含 `tools/` 的实际目录。以下显式设置编译子进程环境，便于定位误加载的插件。

```bash
export HIAI_VERSION="$DDK/tools/tools_omg/master"
export PLUGIN="$DDK/tools/platform/kirin9050"
export ASC_TOOLS="$DDK/tools/tools_ascendc/package"
export DDK_PATH="$DDK" TOOLCHAIN_HOME="$DDK" SOC_VERSION=kirin9050
export CCE_LIB_DIR="$HIAI_VERSION/lib64/" KIRIN_CONF_JSON_PATH="$DDK/ddk/ascendcpp/conf/"
export LD_LIBRARY_PATH="$CCE_LIB_DIR:$PLUGIN/lib64:$PLUGIN/simulator"
export PYTHONPATH="$ASC_TOOLS/python:$PLUGIN/ops/impl${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ASC_TOOLS:$CANN/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TE_PARALLEL_COMPILER=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python3 -c 'import te_fusion.log_util, onnx, numpy; print(te_fusion.log_util.__file__)'
```

若缺 `te_fusion`，检查 `$ASC_TOOLS/python` 和包内 `ascendc_adapter-*.whl`。可以在上述虚拟环境中用 `python3 -m pip install --target "$WORK/adapter" "$ASC_TOOLS"/ascendc_adapter-*.whl` 补装，再执行 `export PYTHONPATH="$WORK/adapter:$PYTHONPATH"`。若 OMG 嵌入的 Python 未找到虚拟环境依赖，可将同版本 site-packages 目录显式附加到 `PYTHONPATH`。

## 4. 先编译一张 9050 最小图

此示例固定随机种子，计算 `[1,128] × [128,128]`。输入、权重和参考结果均不依赖业务模型。在第 3 节的 Bash 环境中使用新目录，避免把旧 OMC 当作本次结果。

```bash
export PROBE="$(mktemp -d "$WORK/probe_XXXXXX")"
cd "$PROBE"
python3 - <<'PY'
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

rng = np.random.default_rng(9050)
x = rng.uniform(-1, 1, (1, 128)).astype("<f2")
w = rng.uniform(-0.1, 0.1, (128, 128)).astype("<f2")
def port(name):
    return h.make_tensor_value_info(name, T.FLOAT, [1, 128])

g = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])],
                 "probe", [port("x")], [port("y")],
                 [nh.from_array(w.astype("float32"), name="w")])
m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
onnx.checker.check_model(m)
onnx.save(m, "probe.onnx")
x.tofile("input_0.bin")
(x.astype("float32") @ w.astype("float32")).astype("<f2").tofile("reference.bin")
PY
```

以下直接使用 Ubuntu 22.04 x86_64 的动态加载器执行同包中的 OMG 主程序。若系统或 DDK 布局不同，优先使用配套的 `tools/tools_omg/omg` 启动脚本。命令在子 Shell 中运行，遇到超时或编译错误会停止。

```bash
(
set -e
omg=(/lib64/ld-linux-x86-64.so.2 "$HIAI_VERSION/omg")
timeout 300 "${omg[@]}" --model="$PWD/probe.onnx" --framework=5 \
  --output="$PWD/probe" --input_shape="x:1,128" --target=omc \
  --platform=kirin9050 --weight_data_type=FP16 \
  --input_type=x:FP16 --output_type=y:FP16 >compile.log 2>&1
test -s probe.omc
timeout 60 "${omg[@]}" --mode=1 --om="$PWD/probe.omc" \
  --json="$PWD/probe.json" --platform=kirin9050 >inspect.log 2>&1
grep -E 'soc_ver: kirin9050|partition type|generate offline model|platform version error' compile.log | tail -5
)
```

回读结果检查。预期为一个 NPUCL 子图，输入和输出均为 FP16，各 256 字节。此处的 dtype 编号按本次 OMG 导出的 JSON 解释。

```bash
python3 - <<'PY'
import json
from pathlib import Path
log = Path("compile.log").read_text()
assert "soc_ver: kirin9050" in log and "OMG generate offline model success" in log
assert "partition type NPU:1, CPU:0, GPU:0, ISP:0" in log
with open("probe.omc", "rb") as f:
    assert f.read(4) == b"IMOD"
g, = json.loads(Path("probe.json").read_text())["graph"]
ops = g["op"]
sub, = [n for n in ops if n["type"] == "GraphOp"]
assert any(a["key"] == "cl_name" and a["value"]["s"] == "NPUCL" for a in sub["attr"])
data, = [n for n in ops if n["type"] == "Data"]
out, = [n for n in ops if n["type"] == "NetOutput"]
for port in (data["output_desc"][0], out["input_desc"][0]):
    assert port["shape"]["dim"] == [1, 128] and port["dtype"] == 2
print("Kirin 9050 offline check passed")
PY
```

本次编译返回成功，但日志中有 `Read platform version error!`。请保留 `compile.log`、`inspect.log`、`probe.json` 和安装包版本。文件头正确且能回读，仍要验证手机固件能否加载。退出码 134、139 或超时均应单独调查。

换成自己的 ONNX 时，需同步修改输入名称、形状、输出名称、精度及校验脚本。不要直接把 epair 交给 `--framework=5`。

## 5. 9030 的 Ascend IR 路线

在另一个干净终端重新设置第 2 节的目录变量，使用单独的安装前缀。安装第 3.1 节的基础包后，将第 1 节的 9030 ops 下载到 `$PKG` 并按第 2 节校验。此路线无需安装 OMG。按[构建指南](build_guide.md)准备编译依赖。

```bash
bash "$PKG/Ascend-cann-kirin9030-ops_9.3.0_linux-x86_64.run" \
  --install --install-path="$PREFIX"
source "$CANN/set_env.sh"
export SOC_VERSION=Kirin9030
ls "$CANN/x86_64-linux/data/platform_config/Kirin9030.ini"
ls "$CANN/opp/built-in/op_impl/ai_core/tbe/config/kirin9030"
cd "$REPO"
bash build.sh third_party
bash build.sh cpp
ls build/cann_lm_compile build/libtorch_delegate_backend.so
```

`cann_lm_compile` 由本仓库构建。若使用已打包的 converter，按[快速入门](QUICKSTART.md)解包后加载其环境。以下假定已按该文档导出标准双图，并退出用于 PyTorch 导出的 venv。将 `IR` 设为实际的导出目录。

```bash
(
  set -e
  cd "$REPO"
  source scripts/cann_lm_compile/set_env.sh
  export SOC_VERSION=Kirin9030
  IR="$WORK/epair"
  test -f "$IR/weight_info.json"
  out="$(mktemp -d "$WORK/omc_XXXXXX")"
  for stage in prefill decode; do
    mkdir "$out/$stage"
    build/cann_lm_compile "$IR/${stage}_ep_json_with_ascend_ir.json" \
      "$IR/weight_info.json" "$out/$stage/$stage"
    atc --mode=6 --om="$out/$stage/$stage.omc"
    atc --mode=1 --om="$out/$stage/$stage.omc" --json="$out/$stage/graph.json"
  done
)
```

本次在 9030 上完成的是**单层 Decode 离线编译**，上面的标准双图流程供完整模型参考。检查 ATC 输出中的 `soc_version`、算子分配和 I/O。外置权重需与 OMC 一起部署并保留相对路径。模式 6 若提示缺少 `om_info_list`，请同时保存模式 1 的回读结果和真机加载日志。

## 6. 鸿蒙应用、签名与真机

1. **确认测试入口。** 单图测试只需一个能通过 CANN Kit / HiAI 加载离线图、填写输入并导出输出的程序。完整语言生成还需要模型调度、分词器、KV 缓存和采样等功能。
2. **构建应用。** 在联调电脑安装适配主机的 DevEco Studio 或命令行工具。用 C++ 时确认 Native SDK 已安装。下例按独立 Command Line Tools 布局填写，IDE 用户从 SDK 管理器查看实际路径。
3. **连接与签名。** 在手机开启开发者选项及 USB 调试，连接数据线并授权。单机开发参照[自动签名](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/ide-signing-auto/)。多设备或离线签名参照[开发者调试说明](https://developer.huawei.com/consumer/cn/doc/app/agc-help-debug-overview-0000001955332054/)。设备连接 ID 和调试 Profile 中的 UDID 分别获取。私钥、密码、证书和设备标识留在本地。
4. **安装与推理。** 签名 HAP 是应用安装包，OMC 是应用加载的数据文件。测试应用应支持导入外置模型和输入，后续更换模型可复用同一应用。

```bash
export CLT="$HOME/command-line-tools"
export OHOS_SDK_NATIVE="$CLT/sdk/default/openharmony/native"
export PATH="$OHOS_SDK_NATIVE/../toolchains:$PATH"
"$OHOS_SDK_NATIVE/llvm/bin/clang++" --version
ls "$OHOS_SDK_NATIVE/sysroot"
hdc -v
hdc list targets
```

在能运行对应主机编译器的构建机上，可查阅[引擎构建脚本](../../scripts/cann_lm_engine/build_ohos.sh)和[测试程序目标](../../examples/test_engine/CMakeLists.txt)。本分支提供 `libcann_lm_engine.so` 的源码及 `c_api_smoke`、`golden_verify`、`cann_lm_server` 等目标。它们各有模型目录和配置要求。本文的 MatMul 样例需要单图加载器，仓库没有随本文分发签名 HAP。

```bash
# 在联调电脑替换下面两项
DEVICE="设备连接ID"
HAP="/实际路径/entry-default-signed.hap"
hdc -t "$DEVICE" shell param get const.product.model
hdc -t "$DEVICE" shell param get const.ohos.fullname
hdc -t "$DEVICE" install -r "$HAP"
hdc -t "$DEVICE" hilog
```

把 `probe.omc`、`input_0.bin` 从编译机复制到联调机。按测试应用支持的导入方式放进应用可读目录。若在应用内使用调试沙箱传输，先启动应用，再参考 [hdc 文件传输说明](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/hdc/) 中适配当前 API 的 `file send` 和 `file recv`。普通应用未必能读 `/data/local/tmp`。

应用加载 OMC 后先检查运行时报告的输入输出数量、形状、类型及补齐要求，再执行一步。把有效输出复制回编译机的样例目录，保存为 `device.bin`。下例报告偏差，验收阈值由业务精度目标决定。

```bash
python3 - <<'PY'
import numpy as np
ref, got = [np.fromfile(f, dtype="<f2").astype("float64")
            for f in ("reference.bin", "device.bin")]
assert ref.size == got.size == 128 and np.isfinite(got).all()
print("max_abs", np.max(np.abs(ref - got)))
print("cos", ref @ got / max(np.linalg.norm(ref) * np.linalg.norm(got), 1e-12))
PY
```

## 7. 常见问题

| 现象 | 首先检查 |
|---|---|
| GE 报 `tbe/config/kirin9050 is invalid` | 需要 GE 对应的 ops。若有 ONNX，可按第 4 节走 OMG |
| OMG 无法初始化 AscendC，或出现许多 CPU 分区 | 查 `te_fusion` 是否来自配套 wheel、平台插件是否正确，结合回读图核实最终分区 |
| 安装后工具出现在 `omg/omg` 或其他版本目录 | 核对安装参数、父目录下的 `cann-*` 数量，以及工具实际路径 |
| HAP 可以安装但 OMC 加载失败 | 保存机型、固件、目标 SoC、加载错误码、hilog，核对外置权重与文件权限 |
| 想复现 W4A16 或比较 tokens/s | 另需具体分支、量化权重、算子源码、匹配运行时与真实请求。单图重复执行或两个阶段独立耗时相加，都不能替代连续生成实测 |

记录性能时分开报告加载、首次推理和预热后的时延。注明输入尺寸、预热轮数、采样次数和温度。端到端测试要记录首 Token 等待、连续 Decode 吞吐和峰值内存。功耗注明采样设备和空闲基线，逐算子 Profiling 与速度测试分开运行。
