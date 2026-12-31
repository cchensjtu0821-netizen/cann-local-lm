# 鸿蒙手机（Kirin 9030）VLM 转换与性能调优完整实施手册

> **适用目标**：以 `Qwen/Qwen3.5-0.8B` 原生多模态 VLM 为首个落地模型，基于 `cann-local-lm`（主基座 `joey/feat/develop1218`）完成 **Linux 开发机环境搭建 → 手机端配置与签名 → 文本/视觉双图转换与自定义 AscendC 算子融合 → 多模态真机联合推理 → Kirin 9030 算子级性能剖析与调优** 全流程。
>
> **验证依据**：本文所有路径、脚本、环境变量与约束均已对照仓内源码（[build_guide.md](../docs/zh/build_guide.md)、[QUICKSTART.md](../docs/zh/QUICKSTART.md)、`joey/feat/develop1218`）、[config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) 及历史 Kirin 真机调优记录核实。

---

## 1. 总体架构与三端分工

由于华为 CANN Mobile-Station 离线编译与 AscendC 编译器仅支持 Linux（且当前 Kirin Mobile-Station Toolkit 仅提供 `x86_64` 包），项目采用「**Linux 编译转换机 + 本机 Mac 联调机 + Kirin 9030 真机**」三端协同架构：

```mermaid
flowchart LR
    subgraph Linux["Linux x86_64 开发机（编译/转换/量化）"]
        HF["Qwen3.5-0.8B BF16 权重"] --> P1["P1 venv: cllm-converter / ViT 导图"]
        P1 --> EPAIR["epair + weight_info.json"]
        OPS["AscendC 视觉/语言融合算子 (build_ops.sh)"] --> OPP["自定义 OPP 算子包"]
        EPAIR --> COMP["CANN 9.3+ cann_lm_compile (SOC=Kirin9030)"]
        OPP --> COMP
        COMP --> OMC["prefill.omc / decode.omc / vision.omc + weight/"]
        OHOS["OHOS Native SDK"] --> ENG["libcann_lm_engine.so + bench/server"]
    end

    subgraph Mac["本机 Mac (Apple M5 / macOS 26.2)"]
        DEV["DevEco Studio / hdc / AGC 调试签名"]
        HAP["签名调试 HAP 或签名产物"]
    end

    subgraph Phone["Kirin 9030 鸿蒙手机 (USB 直连)"]
        HIAI["hiaiserver / HiAI Foundation / NNRT"]
        RUN["端侧 VLM 推理 + op.csv / PMU / hilog 剖析"]
    end

    OMC -- "scp / rsync" --> Mac
    ENG -- "scp / rsync" --> Mac
    Mac -- "hdc install / hdc file send" --> Phone
    Phone -- "hilog / op.csv / trace" --> Mac
```

### 三端职责划分

| 节点 | 核心职责 | 必备组件 |
|---|---|---|
| **Linux 开发机（x86_64）** | 模型导出 `epair`、量化、自定义 AscendC 算子编译、`.omc` 离线图编译、交叉编译 `libcann_lm_engine.so` | Ubuntu 22.04/24.04、GCC 8–13、CMake 3.18–3.28、CANN Mobile-Station ≥ 9.3.0 + Kirin ops、OHOS Command Line Tools (Linux)、P1 venv（Python ≥ 3.10） |
| **本机 Mac（arm64）** | 代码管理、与 Linux 传输产物、USB 直连手机、HAP 打包与 AGC 调试签名、拉取真机日志与精度对拍 | DevEco Studio / HarmonyOS CLI（`hdc`）、Java JDK、华为开发者账号（AGC）、`~/models/transformers/Qwen3.5-0.8B` |
| **Kirin 9030 手机** | 运行 `vision.omc` + `prefill.omc` + `decode.omc`、输出图文结果、导出 `op.csv` 与 PMU/hilog 性能数据 | 开启开发者模式 + USB 调试、充足 `/data` 空间（≥ 20 GB）、确认内置 HiAI/CANN Kit 运行时 |

---

## 2. Linux 开发机完整配置

> **架构前提**：根据 [build_guide.md](../docs/zh/build_guide.md)，**CANN Toolkit Mobile-Station 目前仅支持 `linux-x86_64`**。请先执行 `uname -m` 确认 Linux 开发机为 `x86_64`（若是 `aarch64`，需核实是否有对应版本 CANN 包或走远程 x86_64 / CANNLab 节点）。

### 2.1 安装系统基础构建工具（Ubuntu / Debian）

```bash
sudo apt update
sudo apt install -y \
  cmake build-essential python3 python3-venv python3-pip \
  patchelf makeself git git-lfs default-jre unzip curl rsync
```

逐项校验版本红线：

```bash
gcc --version        # 必须 >= 8.0 且 < 14.0（仓库开启 -Wall -Wextra -Werror）
cmake --version      # 必须 >= 3.18；注意避开 >= 3.31（与 bisheng 链接器 --dependency-file 存在兼容坑）
python3 --version    # 必须 >= 3.10（推荐 3.11 或 3.12）
java -version        # 任意 JDK/JRE（用于 OHOS 签名）
```

### 2.2 安装 CANN Mobile-Station Toolkit 与芯片算子包

1. **下载并安装 CANN Toolkit Mobile-Station（≥ 9.3.0）及对应 Kirin 芯片 ops 包**：
   - 官方基线包（KirinX90 示例，Kirin 9030 请替换为对应 `kirin9030` ops 包或手机端专用 DDK/Mobile-Station 算子包）：
     - `Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run`
     - `Ascend-cann-<soc_name>-ops_9.3.0_linux-x86_64.run`
   - **切勿混装标准 Ascend910 Toolkit/ops**：Kirin 端侧必须走 `mobile-station` 套件。

```bash
export INSTALL_PATH="$HOME/Ascend"
export CANN_VERSION="9.3.0"

chmod +x Ascend-cann-toolkit_${CANN_VERSION}_linux-x86_64-mobile-station.run
./Ascend-cann-toolkit_${CANN_VERSION}_linux-x86_64-mobile-station.run \
  --install --install-path="${INSTALL_PATH}"

chmod +x Ascend-cann-*-ops_${CANN_VERSION}_linux-x86_64.run
./Ascend-cann-*-ops_${CANN_VERSION}_linux-x86_64.run \
  --install --install-path="${INSTALL_PATH}"

# 建立软链（GE 通过此路径检索 platform_config）
ln -sfn "${INSTALL_PATH}/cann-${CANN_VERSION}" "${INSTALL_PATH}/cann"
```

2. **关键核查：确认 CANN 是否内置 Kirin 9030 的 SoC 配置与 AscendC 编译器**：

```bash
source "$HOME/Ascend/cann/set_env.sh"
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"

# 1) 查找支持的 Kirin 平台 .ini 文件（确定 SOC_VERSION 精确大小写！）
find "$ASCEND_HOME_PATH" -iname "*kirin*.ini" 2>/dev/null

# 2) 查找对应的 OPP 目录名（确定 ASCEND_COMPUTE_UNIT 小写名！）
find "$ASCEND_HOME_PATH" -maxdepth 5 -iname "*kirin*" -type d 2>/dev/null

# 3) 验证 AscendC / ccec / atc 可用
which atc ccec 2>&1 || true
```

> **判断分叉**：
> - 若 `find` 找到 `Kirin9030.ini`（或对应实际 SoC 名），则后续 `SOC_VERSION` 与 `ASCEND_COMPUTE_UNIT` 直接按该名称填写。
> - 若只找到 `KirinX90.ini` 而无 `Kirin9030.ini`，需向芯片/工具链侧补齐 Kirin 9030 对应的 CANN ops 包或 `ddk9030` 工具包（切勿盲目用 `KirinX90` `.omc` 硬推，必须先过第 4 章 Phase 0 冒烟）。

### 2.3 安装 OHOS 交叉编译套件（用于编 `aarch64-linux-ohos` 推理引擎）

1. 登录 [华为开发者官网 - Command Line Tools](https://developer.huawei.com/consumer/cn/download/command-line-tools-for-hmos) 下载 Linux 版 `commandline-tools-linux-*.zip`。
2. 解压并配置环境变量：

```bash
mkdir -p "$HOME/ohos-sdk"
unzip -oq commandline-tools-linux-*.zip -d "$HOME/ohos-sdk"

export OHOS_SDK_NATIVE="$HOME/ohos-sdk/command-line-tools/sdk/default/openharmony/native"
# 建议写入 ~/.bashrc 持久化
```

3. 验证编译器、sysroot 与签名工具：

```bash
"$OHOS_SDK_NATIVE/llvm/bin/clang++" --version
ls "$OHOS_SDK_NATIVE/sysroot"
ls "$OHOS_SDK_NATIVE/../toolchains/lib/binary-sign-tool.jar"
```

### 2.4 拉取代码仓、切基座分支并构建

统一以 `joey/feat/develop1218` 为基座（含 `qwen3_5/` 文本骨干、通用化多模态 Vision C API、纯 FP16 ViT 融合算子库与 PMU profiling）：

```bash
mkdir -p "$HOME/work" && cd "$HOME/work"
git clone https://gitcode.com/cann/cann-local-lm.git
cd cann-local-lm
git remote add joey https://gitcode.com/Joey_guo/cann-local-lm.git
git remote add alohommora https://gitcode.com/Alohommora/cann-local-lm.git
git fetch joey feat/develop1218 feat/qwen4-vision-fp16-fa-d72-rope
git fetch alohommora minicpm4_7_support

# 基于 joey/feat/develop1218 创建本项目独立开发分支
git checkout -b feat/qwen35-08b-vlm-kirin9030 joey/feat/develop1218
```

执行全量打包构建（编译 `cann_lm_compile` + converter wheel + 交叉编译并签名 OHOS 引擎）：

```bash
source "$HOME/Ascend/cann/set_env.sh"
export OHOS_SDK_NATIVE="$HOME/ohos-sdk/command-line-tools/sdk/default/openharmony/native"

# 拷贝 binary-sign-tool.jar 到仓内 tools/（防止旧脚本路径硬检查报错）
mkdir -p tools
cp "$OHOS_SDK_NATIVE/../toolchains/lib/binary-sign-tool.jar" tools/

bash build.sh --pkg
```

构建成功后检查 `build_out/`：
- `cann_local_lm_converter-*.run`（含 `cann_lm_compile`、`libtorch_delegate_backend.so`、`wheels/cann_local_lm-*.whl`、`set_env.sh`）
- `cann_local_lm_engine-*+signed*.whl`（含交叉编译并签名的 `libcann_lm_engine.so`）

解压 `.run` 包至固定目录（如 `$HOME/opt/cann-local-lm`）：

```bash
mkdir -p "$HOME/opt/cann-local-lm"
bash build_out/cann_local_lm_converter-*.run --extract="$HOME/opt/cann-local-lm"
```

### 2.5 配置 P1 / P2 隔离 Python 环境

`cann-local-lm` 严格区分两套 Python 环境，**不可混用**：

1. **P1 Converter venv（必配，纯 CPU 即可，用于 HF → `epair` 导出与 ViT 导图）**：

```bash
python3 -m venv "$HOME/venvs/cann-p1"
source "$HOME/venvs/cann-p1/bin/activate"

pip install --upgrade pip
pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ \
  torch==2.9.0+cpu torch-npu==2.9.0.post9 \
  "$HOME/opt/cann-local-lm/wheels"/cann_local_lm-*.whl
```

> 说明：P1 中装 `torch-npu` 仅用于提供 vendored `torchair` Python 源码，实际运行时被 stub 覆盖，**不需要宿主机有昇腾 NPU 卡**。

2. **P2 量化环境（可选，仅在运行 `dopt_lm` NPU/GPU GPTQ 校准时需要）**：
   - 若 Linux 开发机带 **NVIDIA GPU**：独立建 `cann-p2` venv，按 `scripts/requirements-p2.txt` 装 CUDA 版 PyTorch 跑 GPTQ / AutoRound 量化。
   - 若 Linux 开发机带 **昇腾 NPU**：系统 Python 按 `scripts/requirements-p2.txt` + `scripts/requirements-p2-npu.txt` 严格对齐 `torch ↔ torch_npu ↔ CANN` 版本。
   - 若 Linux 开发机为 **纯 CPU**：`Qwen3.5-0.8B` 仅 0.8B 参数，CPU 上也可离线做 W8A8 / RTN / 轻量校准量化，不强依赖 NPU。

### 2.6 同步 `Qwen3.5-0.8B` 权重至 Linux

本机已校验通过（SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`），可直接从 Mac `rsync` 到 Linux，或在 Linux 直接从 ModelScope 拉取：

```bash
# 方式 A：从本机 Mac 同步（免重复下载）
rsync -avP $HOME/models/transformers/Qwen3.5-0.8B/ <linux-user>@<linux-host>:~/models/Qwen3.5-0.8B/

# 方式 B：Linux 直接拉取（ModelScope 国内最快）
pip install modelscope
modelscope download --model Qwen/Qwen3.5-0.8B --local_dir "$HOME/models/Qwen3.5-0.8B"
```

---

## 3. 本机 Mac 与 Kirin 9030 鸿蒙手机配置

### 3.1 Mac 侧工具安装（Apple M5 / macOS 26.2 `arm64`）

1. **安装 DevEco Studio（macOS arm64 版）**（推荐，兼顾 `hdc`、图形化自动签名和 HAP 构建）或独立 **Command Line Tools for macOS (ARM)**。
2. **配置 `PATH` 与 JDK**（写入 `~/.zshrc`）：

```bash
# 若安装的是 DevEco Studio：
export DEVECO_SDK_HOME="/Applications/DevEco-Studio.app/Contents/sdk"
export PATH="$DEVECO_SDK_HOME/default/openharmony/toolchains:$PATH"
# DevEco Studio 内置了 JBR，可直接复用省去另装 JDK：
export JAVA_HOME="/Applications/DevEco-Studio.app/Contents/jbr/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
```

3. **验证工具就绪**：

```bash
hdc -v
java -version
```

### 3.2 手机侧准备与体检

1. 在 Kirin 9030 手机上：**设置 → 关于手机 → 连续点击版本号开启开发者选项 → 系统和更新 → 开发者选项 → 开启「USB 调试」**。
2. 使用支持高速数据传输的 USB-C 线直连 Mac，手机弹窗点击「始终信任此电脑」。
3. 在 Mac 执行手机体检并记录关键信息：

```bash
# 1) 确认设备在线
hdc list targets -v

# 2) 获取 UDID（AGC 调试签名必备）
hdc shell bm get -u

# 3) 采集设备型号、系统版本、内存与存储预算
hdc shell "param get const.product.model; param get const.ohos.fullname; uname -a; free -h; df -h /data"

# 4) 检查系统内置 HiAI / NNRT 运行时库与进程
hdc shell "ps -ef | grep -i hiai; ls -l /system/lib64/*hiai* /system/lib64/*neural* /system/lib64/ndk/*hiai* 2>/dev/null"
```

### 3.3 确认真机执行与签名通道（商业版 vs 工程机）

执行下面一条探测命令判断手机权限模型：

```bash
hdc shell "cp /system/bin/sh /data/local/tmp/_wx_test && /data/local/tmp/_wx_test -c 'echo WX_OK'; rm -f /data/local/tmp/_wx_test"
```

- **情况 A（常见，商业版 HarmonyOS，报 `Permission denied` — W^X 限制）**：
  - 无法直接在 `/data/local/tmp` 执行无签名 ELF，且**商业版拒绝 OpenHarmony 离线自签根证书（`code:9568257`）**。
  - **标准做法（必须配置一次）**：
    1. 用华为开发者账号登录 **AppGallery Connect (AGC)** →「用户与访问」→「设备管理」，添加上面 `bm get -u` 查到的手机 UDID。
    2. 在「证书、APP ID 和 Profile」中创建/更新 Debug 证书（`.cer` / `.p12`）与调试 Profile（`.p7b`，勾选该手机 UDID）。
    3. 或直接在 DevEco Studio 打开测试工程（例如基于 `examples/app/modelstack` 精简的基准测试 HAP；注意在 `module.json5` 的 `deviceTypes` 中确认包含 `"phone"`），登录后使用「Automatically generate signature」自动完成 UDID 注册与签名配置。
  - 后续每次只需更新 `/data/local/tmp` 或应用沙箱内的 `.omc` 与权重文件，无需每次改权重都重装 HAP，迭代闭环可压到几十秒。
- **情况 B（已解锁工程机 / 支持自签名命令行）**：
  - 可直接用 `scripts/cann_lm_engine/sign_ohos.sh`（`binary-sign-tool.jar -selfSign 1`）签名 `libcann_lm_engine.so`、`bench_capi`、`cann_lm_server`，通过 `hdc file send` 推送后直接在 `hdc shell` 中执行，速度最快。

---

## 4. Phase 0：Kirin 9030 最小 `.omc` 兼容性门禁

> **目标**：在投入模型改造之前，用 1 个极小的图验证「Linux CANN 编出的 `.omc` 能否被 Kirin 9030 手机的 `hiaiserver` 成功加载与执行」。

1. **在 Linux 用 `cann_lm_compile` 编译最小测试图**（或直接把 `Qwen3.5-0.8B` 截断为 1 层导出小图）：
   ```bash
   deactivate 2>/dev/null || true
   source "$HOME/Ascend/cann/set_env.sh"
   export SOC_VERSION=Kirin9030   # 以 2.2 步实际查到的 .ini 名称为准
   source "$HOME/opt/cann-local-lm/set_env.sh"
   ```
   编译后先在 Linux 用 `atc --mode=6` 检查产物头部：
   ```bash
   atc --mode=6 --om=./smoke.omc
   # 确认输出中 soc_version 与目标芯片匹配、无意外 aicpu 算子
   ```
2. **推送至 Kirin 9030 真机执行加载 + 1 次推理**：
   - 同时在另一个终端抓取真机 `hilog`：
     ```bash
     hdc hilog | grep -iE "hiai|nnrt|hcl|cann|imod|error|fail"
     ```
3. **门禁通过标准**：
   - `OH_NNCompilation_Build` / `ExecutorCreate` 返回成功，无 IMOD 版本不兼容报错。
   - **若报 IMOD/HCL 格式拒载**：立即停下主线大改，核查手机系统版本对应的 CANN/DDK 版本，切换到匹配的 CANN 版本或评估 `DDK tools_omg`（`--framework=5 --target=om`）备用路线。

---

## 5. Phase 1：`Qwen3.5-0.8B` 纯文本骨干全链路（先出字、立基线）

`cann_local_lm/models/qwen3_5/` 已经原生支持 `Qwen3.5-0.8B` 文本骨干（24 层：18 层 GatedDeltaNet + 6 层 Full Attention GQA，`H=1024, I=3584, head_dim=256, vocab=248320`）。

### 5.1 步骤 1：导出 `epair`（Linux，**在 P1 venv 内，不 source CANN**）

```bash
source "$HOME/venvs/cann-p1/bin/activate"
source "$HOME/opt/cann-local-lm/set_env.sh"

cllm-converter \
  --hf-path "$HOME/models/Qwen3.5-0.8B" \
  --output-dir "$HOME/work/out/qwen35_08b_fp16" \
  --mode prefill-decode \
  --target-soc Kirin9030
```

> 校验输出目录包含：`prefill_ep_json_with_ascend_ir.json`、`decode_ep_json_with_ascend_ir.json`、`weight_info.json`、`weights_0.bin`、`host_weights_info.json`、`host_weights_0.bin`、`model.json`、`tokenizer.json`。

### 5.2 步骤 2：编译 `.omc`（Linux，**必须先退出 P1 venv**）

```bash
deactivate 2>/dev/null || true

source "$HOME/Ascend/cann/set_env.sh"
export SOC_VERSION=Kirin9030
source "$HOME/opt/cann-local-lm/set_env.sh"

BIN="$HOME/opt/cann-local-lm/cann_lm_compile"
OUT="$HOME/work/out/qwen35_08b_fp16"
for st in prefill decode; do
  mkdir -p "$OUT/$st"
  "$BIN" "$OUT/${st}_ep_json_with_ascend_ir.json" "$OUT/weight_info.json" "$OUT/$st/$st"
done
```

编译后务必检查两个关键点：
1. `prefill/prefill.omc` 与 `decode/decode.omc` 正常生成；
2. 确认 18 层 `linear_attention`（`ChunkGatedDeltaRule`）与 6 层 `full_attention` 在 Kirin 9030 上均落入 `aicore`，记录是否有算子回退到 `aicpu`。

### 5.3 步骤 3：Kirin 9030 真机文本出字与精度对拍

1. 将 `$OUT`（`prefill/`、`decode/`、`host_weights_0.bin`、`model.json`、`tokenizer.json`）经 Mac 推送到 Kirin 9030 手机。
2. 用测试 HAP（或工程机 `bench_capi` / `cann_lm_server`）跑 5 条固定 prompt（greedy `temperature=0, topK=1`）。
3. **精度与基线记录**：
   - 与本机 PyTorch `Qwen/Qwen3.5-0.8B`（FP16/BF16）对比 greedy 生成 token 序列及首步 logits `max_diff` / `cos`（预期对齐官方基准 `max_diff ≈ 0.02`）。
   - 记录 **FP16 纯文本基线**：Prefill TTFT (ms)、Decode 速度 (tok/s)、峰值内存 RSS / HWM。

### 5.4 步骤 4：文本骨干首版量化（W4A8 / W8A8）

- **路径 A（有 NPU/GPU，走 `dopt_lm` GPTQ）**：在 P2 环境下运行 `dopt_lm.opt_main` 产出 `trained_quant_weight.pth` + `dopt_config.json`，回到 P1 venv 用 `cllm-converter --quant-path <dopt_dir>` 导出量化 `epair` 并重编 `.omc`。
- **路径 B（纯 CPU 或需精细分层精度）**：对敏感层（如 Attention / GDN 线性投影或 `lm_head`）保留 W8A8/FP16，对 FFN 线性层应用 W4A8，重拍 greedy 输出与 Teacher-Forced Top-K 精度，确认无精度塌陷。

---

## 6. Phase 2：`Qwen3.5-0.8B` 视觉塔（12 层 ViT）导图与算子融合

`Qwen3.5-0.8B` 视觉塔规格（已从实测 `config.json` 与 safetensors 核对）：
- 12 层 ViT + 2×2 Spatial PatchMerger（共 153 个 `model.visual.*` BF16 张量，`deepstack_visual_indexes=[]`）。
- 维度：`patch_flat=1536`、`hidden_size=768`、`num_heads=12`、**`head_dim=64`**、`qkv=2304`、`intermediate_size=3072`、`merger_in=3072`、`out_hidden_size=1024`、`hidden_act=gelu_pytorch_tanh`。

建议分两步落地：

### 6.1 Step 2A：最小静态 ViT 导图（先跑通、立精度金标）

1. 参考仓内 [executorch_npu/examples/qwen3_5/export/vision.py](../executorch_npu/examples/qwen3_5/export/vision.py) 的改造思路：
   - 固定首档分辨率（建议 `448×448` → `28×28=784 patches` → 2×2 merge 后 **`196` 个视觉 token**，或 `384×384` → `144` 个视觉 token）；
   - 将 `pos_embed` 插值与 2D RoPE `cos/sin` 预计算放到 Host 侧作为图输入；
   - 将 varlen attention 替换为静态 full eager attention。
2. 导出 `vision_epair`，编译为基线 `vision.omc`。
3. 在 Kirin 9030 真机通过 `CANN_LMEngine_VisionCreate` / `CANN_LMEngine_VisionEncode` 跑通单图前向，将输出 `[196, 1024]` FP16 特征拉回与 PyTorch FP32 参考结果对拍：
   - **验收门槛**：余弦相似度 **`cos > 0.9999`**。
   - 记录未融合 ViT 的真机耗时（作为 Step 2B 的提速对照基线）。

### 6.2 Step 2B：升级为全融合纯 NPU 视觉三算子（核心提速）

`joey/feat/develop1218` 的 `cann_local_lm/models/qwen4/fused_ops/` 中已有一套经真机验证的纯 FP16 ViT 三算子，且权重命名与 `Qwen3.5-0.8B` **1:1 一致**：

| 算子 | 现有约束 | `Qwen3.5-0.8B` 维度 | 改造工作量 |
|---|---|---|---|
| `VisionLayerNormLocalLM` | `64 <= D <= 2048`，64 对齐 | `D = 768` | **零改动，直接复用** |
| `VisionLinearLocalLM` | `128 <= K,N <= 8192`，128 对齐；内置 `gelu_pytorch_tanh` / 残差加 / `row_div=4` 2×2 merge | `1536 / 768 / 2304 / 3072 / 1024`（全部 128 整数倍） | **零改动，直接复用** |
| `VisionRopeAttnLocalLM` | 当前 `op_host` 硬编码 `kVitHeads=16, kVitHeadDim=72, kVitHeadDimPad=80` | **`heads=12, head_dim=64`**（天生 16 对齐，无需 pad！） | **仅需参数化或新增 `H=12, D=64` 规格** |

实施步骤：
1. 修改 `vision_rope_attn_local_lm`（`op_host` + `op_kernel` + `tiling.h`），支持 `H=12, D=64`（去掉 `72→80` padding 逻辑，scale 改为 `64^-0.5 = 0.125`）。
2. 在 Linux 编译 3 个视觉融合算子 OPP：
   ```bash
   source "$HOME/Ascend/cann/set_env.sh"
   export ASCEND_COMPUTE_UNIT=kirin9030   # 与 2.2 步一致
   for op in vision_layer_norm_local_lm vision_linear_local_lm vision_rope_attn_local_lm; do
     OUT_OPP_DIR="$HOME/work/out/qwen35_opp" \
       bash cann_local_lm/models/qwen4/fused_ops/build_ops.sh "$op"
   done
   ```
3. 仿照 `cann_local_lm/models/qwen4/export_qwen4_vision.py` 与 `modeling_qwen4_vision.py`，新增 `Qwen3.5-0.8B` 12 层全融合视觉导出脚本（共 `25 VisionLayerNormLocalLM + 51 VisionLinearLocalLM + 12 VisionRopeAttnLocalLM = 88` 个纯 NPU 融合算子，零 Reshape/Transpose/Add/Gelu，零 AICPU）。
4. 重编 `vision.omc`，在 Kirin 9030 真机复测耗时与 `cos > 0.9999` 对拍。

---

## 7. Phase 3：多模态联合推理闭环（图 + 文端到端出字）

把 Phase 1 的语言骨干和 Phase 2 的视觉塔串成真正的端侧 VLM，只需解决 **3 处精准对接**：

### 7.1 文本图启用纯 `inputs_embeds` 入口
- `Qwen3_5ExportWrapper` 已支持 `use_embeddings=True`（外部化 `embed_tokens` 查表，`model.language_model.embed_tokens.weight` 留在 Host 侧 `host_weights_0.bin`，图入口直接吃 `[1, S, 1024]` embeddings）。
- 视觉特征 `[N_vis, 1024]` 可直接覆盖对应 `image_token_id = 248056` 的位置，无需进 NPU 再查表。

### 7.2 修复 `Qwen3.5` 3D M-RoPE 折叠问题（源码审计发现的关键点）
- 当前 [modeling_qwen3_5.py](../cann_local_lm/models/qwen3_5/modeling_qwen3_5.py#L148-L149) 的 `Qwen3_5TextRotaryEmbedding.forward` 在纯文本模式下执行了 `if position_ids.ndim == 3: position_ids = position_ids[0]`，丢弃了 H/W 空间位置轴。
- **VLM 必须修复**：
  - 参照 `joey/feat/develop1218` 的 `test_qwen4_mrope.cpp` 方案：在 Host 侧按 `mrope_section = [11, 11, 10]`（interleaved）为图文混排序列构造 `(T, H, W)` 3 轴位置并预计算 `cos / sin`（或把 3 轴 `position_ids` 传入图内分别查表拼接），传给 6 层 `full_attention` 的 `rotary_mul`。
  - 优先用 PyTorch 跑单图前向对比，确认修复后图文首步 logits 与 Hugging Face 原版 `Qwen3_5ForConditionalGeneration` 一致。

### 7.3 端侧引擎对接与真机图文验收
- 直接复用 `joey/feat/develop1218` 中已通用化的多模态 C API：
  - `CANN_LMEngine_VisionCreate` / `CANN_LMEngine_VisionEncode`（已自动从 `vision.omc` 解析 `max_feature_rows` 与 `feature_row_bytes=1024*2`）
  - `CANN_LMEngine_ExecutorCreateMultiModal` / `CANN_LMEngine_ExecutorGenerateMultiModal`
  - 图像预处理参考 [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/preprocessor_config.json)：`patch_size=16, temporal_patch_size=2, merge_size=2, mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]`，C++ 实现可参考 `examples/app/modelstack/entry/src/main/cpp/vision_opencv.cpp`。
- **真机验收套件**：准备 5–10 张覆盖 OCR、文字表格、自然场景、细节计数的测试图，在 Kirin 9030 真机跑出完整回答，与本机 PyTorch `Qwen3.5-0.8B` 输出逐题对比，确认视觉理解与定位均准确。

---

## 8. Phase 4：Kirin 9030 真机性能剖析（先算清时间账本）

调优前禁止凭感觉改算子，必须先拿到 **3 份实测数据**：

### 8.1 核验 NPU / DDR 真实频点与投票（必查避坑）
历史真机实测中，同时设置 `OH_NNCompilation_SetPerformanceMode(4)` + `HMS_HiAIOptions_SetBandMode(3)` 会被底层拼接为不支持的 `PerfModeExtend = 304`，导致 NPU/DDR 投票**静默掉回低频**。

- 在真机执行推理时同步抓 `hilog`：
  ```bash
  hdc hilog | grep -iE "PerfVoter|SetNPUPerf|SetDDRPerf|perfmode|bandMode"
  ```
- 对照测试 `perfMode=4, bandMode=0 (UNSET)` vs `perfMode=4, bandMode=3 (HIGH)` 等组合，确认 `hiaiserver` 真正投到最高频点与带宽档位，并固化到默认引擎配置中。

### 8.2 拆分 6 段端到端墙钟账本
在基准测试代码中打点记录单次图文请求（如 `448×448` 图 + 50 token prompt + 128 token 生成）的 6 段精确耗时：

| 阶段 | 执行硬件 | 指标 | 关注重点 |
|---|---|---|---|
| ① 图像解码/缩放/Patch 打包 | CPU | ms | 是否出现冗余内存拷贝或单线程瓶颈 |
| ② ViT 视觉编码 (`vision.omc`) | NPU | ms | 对比 2A 未融合 vs 2B 全融合收益 |
| ③ Embedding + 视觉拼接 + 3D M-RoPE | CPU | ms | 应压至 < 5 ms |
| ④ 图文 Prefill (`prefill.omc`) | NPU | **TTFT (ms) / Prefill tok/s** | VLM 交互延迟核心指标 |
| ⑤ Decode (`decode.omc`) | NPU | **ms/token / Decode tok/s** | 拆出 18×GDN、6×GQA、24×FFN、`lm_head` 占比 |
| ⑥ 采样 + Host↔NPU 同步拷贝 | CPU/DMA | ms | 检查是否已启用零拷贝 DMA-BUF |

### 8.3 算子级 Profiling（`op.csv` + 硬件 PMU）
1. **算子耗时表**：开启 `HIAI_OM_TYPE_PROFILING` 导出 `op.csv`，排查：
   - 是否有任何算子掉到 `aicpu`；
   - `TransData` / `Cast` / `Reshape` / `Transpose` 占总时间比例；
   - Top-15 耗时算子的实际执行时间与理论有效访存带宽（`weight_bytes / kernel_time`）。
2. **硬件 PMU 计数器（`joey/feat/develop1218` 内置能力）**：
   通过环境变量开启硬件 PMU 采集（需手机端 HiAI Foundation 支持 `HMS_HiAIOptions_SetOmAttr`）：
   ```bash
   export CANN_LM_PROF_OPEN_PMU=1
   export CANN_LM_PROF_PMU_LOG=1
   # 可选自定义最多 8 个 PMU 事件 ID：
   # export CANN_LM_PROF_PMU_ITEMS="..."
   ```
   分析 Cube 利用率、Vector 利用率、MTE2（DRAM→UB/L1）搬运停顿与流水气泡。

---

## 9. Phase 5：系统化性能调优实战清单

按「**投入产出比从高到低**」逐轮优化，每一轮都必须记录实测收益与精度回归：

### 第一梯队：零精度损失、见效最快
1. **消除图内 AICPU 与冗余格式转换**：
   - 替换所有回退到 AICPU 的算子；
   - Host 侧预构 `attention_mask` 与 3D M-RoPE 表，消除图内动态 `Pow/Sin/Cos/Where`；
   - 开启权重外置共享（`GE_EXTERNAL_WEIGHT=2`）与 `resident_dma` 零拷贝，减少 Host↔NPU 数据搬移。
2. **固定最优频点与大核亲和**：
   - 固化 Phase 4 实测出的真最高频 `perfMode / bandMode` 组合；
   - 通过 `CANN_LM_WORKER_CPUS` / `worker_affinity` 将 Host 预处理、Embedding 与采样线程绑定到大核，避免被小核调度拖慢。
3. **视觉分辨率档位化（直接砍 TTFT）**：
   - 编译 2–3 个常用静态分辨率档位（如 `384×384` [144 vis tokens]、`448×448` [196 vis tokens]、`640×384` [240 vis tokens]），根据图片内容（纯场景 vs 密集 OCR）动态选档，平衡清晰度与 TTFT。

### 第二梯队：模型与算子级深度加速（核心提速来源）
4. **248K 大词表 `lm_head` 专项优化（0.8B 模型头号 Decode 瓶颈）**：
   - `Qwen3.5-0.8B` 主干参数仅 ~0.5B，而 `embed_tokens / lm_head`（`248,320 × 1024`）单独占 ~0.25B（FP16 高达 **508 MB**），在单步 Decode 中极易吃掉 30%–50% 耗时！
   - 调优手段：
     - 将 `lm_head` 权重做 **W8 / W4 量化**（或按 `N` 维分块对齐 NPU Cube 通道）；
     - 结合 `joey` 仓的 Sampler 优化（消除全词表排序与标量 FP16 转换）；
     - 评估按业务语种构建词表 shortlist 或 NPU+CPU 异构流水。
5. **ViT 融合算子 Kirin 9030 专项调优**：
   - 针对 `Qwen3.5-0.8B` `head_dim=64` 的特性优化 `VisionRopeAttnLocalLM`（免 padding、最大化 UB/L1 双缓冲块大小、提升 FlashAttention-2 MTE2/Cube 重叠率）。
6. **混合注意力核心算子调优（18×GDN + 6×GQA）**：
   - 针对 Kirin 9030 的 UB/L1 容量与带宽特征，调优 `ChunkGatedDeltaRule`（Prefill 块大小与 Decode 单步状态更新融合）、`FusedInferAttentionScore` 与 KV Cache INT8 压缩；
   - 混合精度配比：在精度达标前提下，FFN 走 W4A8、Attention/GDN 按灵敏度选 W4A8 或 W8A8，逼近 Kirin 9030 实测有效 DRAM 带宽上限。

### 第三梯队：端到端吞吐进阶与稳定性收口
7. **启用原生 1 层 MTP 投机解码**：
   - `Qwen3.5-0.8B` 权重中**原生内置 1 层 MTP 头**（已核实 safetensors 中含 15 个 `mtp.*` 张量）；在纯 AR Decode 触及访存带宽上限后，可基于 `cann-local-lm` 已有的 `CANN_LMEngine_ExecutorCreateWithSpeculative` 接通 MTP 投机解码，在不损失精度的前提下显著拉升 Decode tok/s。
8. **手机真机长稳与温控验证**：
   - 连续跑 20–50 轮图文对话，记录冷态 vs 热态（5 分钟持续推理后）的 TTFT、Decode tok/s、机身温度/降频拐点与峰值内存 RSS/HWM。

### 每轮调优回归记录模板

| 轮次 / Commit | 改动内容 | 分辨率 | ViT (ms) | TTFT (ms) | Decode (tok/s) | Peak RSS (MB) | 精度对拍 (ViT cos / VQA) |
|---|---|---|---:|---:|---:|---:|---|
| Baseline FP16 | Phase 1+2A+3 首次打通 | 448×448 | — | — | — | — | — |
| Opt-1 | Phase 2B 全融合 ViT (`D=64`) | 448×448 | — | — | — | — | — |
| Opt-2 | 频点锁满 + W4A8/W8A8 + `lm_head` 优化 | 448×448 | — | — | — | — | — |
| Opt-3 | GDN/QSA 算子调优 + MTP 投机 | 448×448 | — | — | — | — | — |

---

## 附录：高频踩坑速查表

| 现象 / 报错 | 根因 | 解决方案 |
|---|---|---|
| `cann_lm_compile` 报 Python 缺 `decorator` / `attrs` 或 TBE 失败 | 在激活 P1 venv 状态下执行了编译 | 编译 `.omc` 前必须 `deactivate` 退出 P1 venv，只保留 CANN + `set_env.sh` |
| `GE can't find kirinxxx.ini` | `SOC_VERSION` 大小写不匹配（如写了全小写 `kirin9030`） | `SOC_VERSION` 用驼峰匹配 `.ini` 文件名；`ASCEND_COMPUTE_UNIT` 用全小写匹配 `opp` 目录名 |
| `hdc shell` 执行 `/data/local/tmp` ELF 报 `Permission denied` | 商业版 HarmonyOS W^X 安全策略限制 | 改走签名调试 HAP；或确认工程机是否支持自签名二进制路径 |
| `hdc install` 报 `code:9568257: fail to verify pkcs7 file` | 用了 OpenHarmony `hap-sign-tool.jar localSign` 离线自签 | 商业版 HarmonyOS 必须使用华为开发者账号在 AGC 绑定手机 UDID 签发的 Debug `.p7b` |
| `OH_NNCompilation_Build` 加载 `.omc` 报 IMOD/HCL 错误 | 编译机 CANN 版本产出的 `.omc` 格式与手机系统 `hiaiserver` 不兼容 | 立即在 Phase 0 核实手机运行时支持的 CANN/DDK 版本，切匹配版本或走 `tools_omg` |
| 真机 NPU 速度只有理论一半，且改 `perfMode` 没变化 | 同时设了 `perfMode=4` + `bandMode=3` 触发未支持的 `304` 掉回低频 | 抓 `hilog` 中 `PerfVoter` 日志，实测 `perfMode=4, bandMode=0` 等组合确认真实投票成功 |
| CMake 链接报不认识 `--dependency-file` | Linux 机装了 CMake ≥ 3.31 与 `bisheng` 不兼容 | 降级或安装独立 CMake 3.22–3.28 供 CANN 构建使用 |
| VLM 图文问答出现位置错乱 / 看图瞎编 | `modeling_qwen3_5.py` 纯文本逻辑折叠了 3D M-RoPE 为 `position_ids[0]` | 按 Phase 3.2 修复完整 3 轴 `[11, 11, 10]` interleaved M-RoPE |
| 0.8B 模型 Decode 速度远低于预期 | 248,320 超大词表 `lm_head`（FP16 占 508 MB）主导了单步访存 | 按 Phase 5 第 4 条对 `lm_head` 做 W8/W4 量化、分块或词表裁剪 |
| Hugging Face 大权重下载卡死或 SSL 中断 | `hf-xet` 尾块卡死或代理断流 | 优先使用 ModelScope 直连（`curl --noproxy '*' -C -`）并校验 SHA-256；走 HF 务必设 `HF_HUB_DISABLE_XET=1` |
