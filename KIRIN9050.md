# 麒麟 9050 · NCH-1B 单请求推理复现手册

**冻结标签 `kirin9050-nch1b-20261231-v1` · 2026-12-31 · CMM-AL10 / Kirin9050Pro_v2_0**

给接手的 agent：先完成第 1 至 3 节，拿到自己的结果再尝试重编。只需核实历史数字时做第 2 节。需要核对 W2 量化和 OMC 时做第 6 至 9 节。第 10 节需要独立的麒麟编译工具链。不要将任意旧版 `dec.omc` 和另一版的 bank 混合。

[发布附件](https://github.com/cchensjtu0821-netizen/cann-local-lm/releases/tag/kirin9050-nch1b-20261231-v1) · [机器可读清单](reproduce/kirin9050/assets.json) · [正式包 29 文件指纹](performanceOpt/scripts/kplm9050/nd/w2/vn/SHA256SUMS) · [原始统计与对照](performanceOpt/scripts/kplm9050/nd/w2/vn/RESULTS.md) · [每一轮 CSV](performanceOpt/scripts/kplm9050/nd/w2/vn/phone_rounds.csv) · [构建与验收记录](reproduce/kirin9050/VALIDATION.md)

## 0. 要复现的版本

本版优先选择长序列单请求的吞吐和图文首词。序列逐词自回归，batch=1。视觉 51 个矩阵 W8A8，语言主干 28 层对称 W2A8，输出头 W4A8，嵌入表 FP16。`aheaddec` 在包中重命名为 `nd/dec.omc`。语言和视觉的图内算子均在 NPU，运行时关闭图回退。CPU 仍然执行文件映射、输入转换、嵌入查表、位置准备、图提交和增量 KV 回写。未使用 MTP、投机、草稿模型或多请求合计。

数据来自随机权重、固定 token ID 和合成图像。裁剪仅取前 84,480 行，没有真实 tokenizer 映射。可以验证计算路径、数值一致性和速度，不评价任务准确率、自然语言生成质量或真实图片理解能力。不得将旧 W4 的约 97 tokens/s、双流合计、早期 CPU ViT 或纯 W2 输出头实验当成本版结果。

|正式版|轮数 × Decode 步|合并 tokens/s|P95 毫秒/步|语言 Prefill 毫秒|启动到首词毫秒|
|---|---:|---:|---:|---:|---:|
|文本短|6 × 64|138.18|7.70|21.42|501.32|
|文本长|6 × 192|134.34|7.89|21.57|537.00|
|文本满容量|10 × 249|130.74|8.22|21.51|544.95|
|图文短|6 × 64|151.32|7.52|77.98|922.37|
|图文长|6 × 160|147.82|7.86|78.77|915.45|
|图文满容量|10 × 185|149.60|7.80|78.03|926.36|

总计 44 轮、7,220 个 Decode 步。完整首词、逐轮范围、视觉算子消融和长测数据见上方原始统计。图文长测包含一个 130.34 的慢轮。保留所有有效慢轮。图文速度不能作为纯文本速度。连续重启十次的结果无法推断数分钟持续负载下的稳定性。

## 1. 固定代码和工件

使用有此私有仓库读取权限的 GitHub 账号。主机需要 Git、GitHub CLI 和 Python 3.12。线上实测使用 HarmonyOS hdc。离线日志分析需要 NumPy。重算权重再安装 CPU 版 PyTorch 2.9.0。可直接使用已有兼容内网环境。命令按 Bash 编写，从仓库根目录连续执行，使用全新工作目录。下文的 `R` 是复现工具目录，`N` 是正式编译器和执行器源码目录。

```bash
set -euo pipefail
export REPO=cchensjtu0821-netizen/cann-local-lm
export TAG=kirin9050-nch1b-20261231-v1
gh auth status
gh repo clone "$REPO" cann-local-lm-9050 -- --branch "$TAG" --single-branch
cd cann-local-lm-9050
test "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")"
git rev-parse HEAD
export R="$PWD/reproduce/kirin9050"
export N="$PWD/performanceOpt/scripts/kplm9050/nd"
export JOB="$(mktemp -d "$HOME/kirin9050-repro.XXXXXXXX")"
export A="$JOB/assets"
mkdir "$A"
echo "$JOB"
python3.12 -m venv "$JOB/venv"
source "$JOB/venv/bin/activate"
python -m pip install numpy==2.3.5
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
gh release download "$TAG" -R "$REPO" -D "$A" -p kirin9050_all_npu.zip -p kirin9050_npu_evidence.zip
python "$R/replay.py" phone "$A/kirin9050_all_npu.zip" "$JOB/phone"
```

`phone` 先比对 Git 内固定的整包 SHA-256，再检查路径、文件清单、29 个成员的独立 SHA-256 和文件数量。解压到已有目录会失败，防止覆盖其他版本。若只做离线审计，可以只下载 evidence 并跳过 phone 命令。完整下载约 4.17 GB，展开变体另需 4.71 GB，建议给全流程留至少 16 GB 可用空间，厂商 SDK 和编译缓存另计。

|Release 文件|内容和选择方法|
|---|---|
|`kirin9050_all_npu.zip`|首选，694,949,456 字节。两条输入路径、全部 6 张 OMC、原版运行器、权重、测试输入和校验值|
|`kirin9050_npu_evidence.zip`|正式版 NPU 日志、对照轮、参考输出、全词表和 KV 证据。归档时移除了一处本机个人路径|
|`random_fp16.pth`|服务器上裁剪后的随机语言权重，1,977,379,395 字节。视觉权重由固定种子独立生成|
|`kirin9050_w2_variants.zip`|去重保存 164 个文件，含 48 个 OMC。必须执行第 6 节的恢复工具|
|`kirin9050_w8_w2_w4_phone.zip`|先前对称 W2A8 + W4 头的独立手机包，视觉为 CPU SDOT，入口 `run_phone.sh`|
|`kirin9050_mixed_evidence.zip`|W4、非对称 W2、对称 W2、各自无损展开到 W4 的对照、CPU 视觉核验|
|`SHA256SUMS`|六个数据附件的摘要。信任根为当前标签的 [清单](reproduce/kirin9050/SHA256SUMS)|

仅用 GitHub 私有 Release 分发二进制，克隆 Git 无需拉取数 GB 权重。下载遇到 404，先检查账号、仓库读取权限和标签，再检查文件名。不要粘贴 token、SSH 私钥或设备标识到问题报告。

## 2. 无手机复核

```bash
python "$R/replay.py" audit "$A/kirin9050_npu_evidence.zip" "$JOB/audit"
D="$JOB/audit/nd/w2/vn/device/final"
python "$R/replay.py" logs text 192 "$D"/long/t*.log
python "$R/replay.py" logs image 160 "$D"/long/i*.log
```

审计器在临时展开目录依次执行 `decopt/report.py`、`vn/verify_release.py`、`vn/joint_metrics.py`。第一步核对交错比较的 136 轮、16,320 步以及独立诊断。第二步核对视觉 14 个阶段、执行器复用前后输出和早期分进程版本。第三步校验正式包 29 项、单进程桥接特征、每个 token 和 44 轮汇总。交错对照和正式测试分别统计。预期终行 `PASS 44 trials / 7220 decode steps`。长测未四舍五入的吞吐约为 134.336873 和 147.816075。

`logs` 独立读取实际执行标记和每步 token，要求 step 序号连续，首词及生成序列逐个等于 [参考序列](reproduce/kirin9050/tokens.json) 的对应前缀。所有步骤用同一设备的单调时钟。该命令只接收正式单进程版日志。分进程或 trace 有不同标记。

## 3. 在自己的 9050 上复测

在设备上开启并授权调试。先通过 SDK 的 `hdc list targets` 确认目标。以下脚本每次建立新的设备子目录，保留日志，永远不覆盖他人的手机目录。无需 root、锁频或修改系统配置。目标应有足够空间保存每轮独立部署。测试时请关闭其他推理进程，并记录设备型号、系统版本、电量、充电状态和温度。

```bash
export HDC=hdc
"$HDC" list targets
# 将本机选中的设备 ID 放入 TARGET 环境变量
: "${TARGET:?set TARGET to the authorized 9050 device}"
python "$R/phone.py" "$JOB/phone" "$JOB/plan" --suite formal --dry-run
python "$R/phone.py" "$JOB/phone" "$JOB/smoke" --suite smoke
python "$R/phone.py" "$JOB/phone" "$JOB/formal" --suite formal
python "$R/replay.py" logs text 192 "$JOB"/formal/text_192_*.log
python "$R/replay.py" logs image 160 "$JOB"/formal/image_160_*.log
```

1. `--dry-run` 只核对本地 29 个指纹和计划，输出 `rounds 44 steps 7220`。`smoke` 分别跑两步，先过 token 检查。`long` 只做文本和图文各六轮长测，`formal` 复现全部六组。
2. 设备路径保存在每个日志目录的 `device_dir.txt`。先发固定名单，再发 `SHA256SUMS`，设备端执行 `sha256sum -c SHA256SUMS`，29 项全部 OK 才运行。每轮在新进程中调用 `sh run_npu.sh text 192` 或 `sh run_npu.sh image 160`，保存完整输出和退出码。设备上旧目录可保留到核对结束。
3. 核对 `selected HIAI_F`、`fallback disabled`、`priority=3`、`affinity=4000 rc=0`、`layers=28 calls=1`、`head_in_graph=1`、`npu_selection=1 diagnostic_logits=0`、`PASS` 和 `rc=0`。图文还要有 `graphs=14 executors=3` 与 `visual_source=bridge_tensor`。只看加载成功无法证明算子路径正确。
4. 短测与长测在每组里轮换先运行的输入，满容量先十轮图文再十轮文本。使用 `PERF=4 BAND=0 PRIORITY=3 PIN=0x4000`。这是设备运行参数与绑核请求，不能据此认定 NPU 或 DDR 已锁频。若 CPU 拓扑或固件不同，记录差异并单列测试。
5. 从同一轮日志取 `wallN_ms`，合并吞吐为 `1000 × 总生成步数 / Σ wallN_ms`。step 0 在 Prefill 内，step 1 至 N 计入 Decode。P95 将所有生成步时间放在一起按线性插值计算。`monotonic_begin_ms − launch_ms` 是运行器启动至首词选定，计入模型加载和图文衔接，排除安装、传包和校验。语义上的可显示首字还涉及 tokenizer 与应用 UI，样例没有测这两项。
6. 同步的完整 Decode 包括输入准备、28 层、最终归一化、全词表输出头和 NPU 贪心选择、调度和增量 KV 回写。`head_ms=0` 源于输出头已经在单图计时中。主线程拿到当前 token 才能构造下一步输入。视觉与语言模型的加载可以重叠，不能把二者的加载耗时直接相加。

## 4. 端到端架构

```mermaid
flowchart TD
    IMG["512 × 512 合成像素"] --> PATCH["vnapatch × 1"]
    PATCH --> BLOCK["vnablock × 12 · 每层独立权重"]
    BLOCK --> BR["vnabridge × 1 · 64 × 1536 FP16"]
    BR --> MIX["视觉向量和 7 个文本嵌入"]
    IDS["7 个固定 ID"] --> EMB["FP16 表查找"]
    EMB --> MIX
    EMB --> T["pf6 × 1"]
    MIX --> I["pf14 × 5"]
    T --> LAST["末位置送入 dec.omc 产生首词"]
    I --> LAST
    LAST --> NEXT["查表和位置准备"]
    NEXT --> DEC["一次 NPU 提交 · 28 层 W2A8"]
    DEC --> HEAD["最终 RMSNorm · W4A8 全词表 · 四核 Top-1"]
    HEAD --> KV["写回增量 KV · 记录 token"]
    KV --> NEXT
    BANK["28 份外置 W2 bank · 与 Prefill 共享"] --> DEC
    BANK --> T
    BANK --> I
```

|边界|维度与行为|代码|
|---|---|---|
|输入|文本 ID 固定为 `123 321 1024 765 4335 234 8237`。FP16 嵌入表为 84480 × 1536，259,522,560 字节|[run2.c](performanceOpt/scripts/kplm9050/nd/w2/run2.c)|
|ViT|原始 FP32 NCHW，16 × 16 patch，共 1024 个位置，隐藏宽度 768，12 层，12 个 64 维头，MLP 3072。桥接将 16 个位置合并到宽度 12288，输出 64 × 1536，196,608 字节|[视觉图](performanceOpt/scripts/kplm9050/nd/w2/vn/graph.py) 和 [运行器](performanceOpt/scripts/kplm9050/nd/w2/vn/vision.c)|
|语言 Prefill|文本 6+1，图文 5×14+1。最后一个位置经 Decode 图生成首词。两张分块图都复用 28 份 bank 和 KV|[图构建](performanceOpt/scripts/kplm9050/nd/stack.py)|
|Decode|隐藏宽度 1536，28 层，12 个 Q 头、6 个 KV 头，head_dim 128，FFN 5120，RoPE θ=1,000,000，RMS ε=1e-6|[配置](reproduce/kirin9050/seed/v84480/config.json)|
|单图端口|隐藏状态 + 288 项位置缓冲 + 28 层 past + 28 个 bank，共 58 输入。winner 和 28 个增量，共 29 输出。每层 past 为 1×12×256×128 FP16，保存 6 头 K 和 6 头 V。每步每层 delta 为 1536 个 FP16|[W2 模板](performanceOpt/scripts/kplm9050/nd/w2/template.py)|
|语言上限|此图固定 256 个位置，文本最多再生成 249 步，图文 185 步。配置中更高的 max_position_embeddings 不改变这张图的容量|[设备入口](performanceOpt/scripts/kplm9050/nd/w2/vn/run_npu.sh)|

图文路径由 `nd/joint` 启动视觉工作线程，同时加载语言模型。在第一个语言阶段前等待视觉完成，直接使用 bridge 输出的内存张量。视觉阶段只创建三个执行器，block 的 12 层绑定不同权重和输出缓冲。`run_split.sh` 为分进程对照，写入 `vit_phone.bin`。正式版的 `nd/run2` 处理纯文本。

## 5. 为什么选这组算子

**主干。** 先合并 Q/K/V 和 Gate/Up，每层四个矩阵，形状按 [N,K] 为 [3072,1536]、[1536,1536]、[10240,1536]、[1536,5120]。执行顺序为 AddNorm、QKV、带 Q/K RMSNorm 和 RoPE 的 GQA、输出投影、残差归一化、Gate/Up、SwiGLU、Down、残差归一化。各层归一化参数在这个随机样例中均为 1。实际训练权重必须重新处理这些参数。

**对称 2 bit。** 对每行沿 K 每 128 个数分组。用半 RMS 初始化正 scale，按最近偶数取整选择 `u = clamp(round((x/s+3)/2),0,3)`，令 `q=2u−3`，每次用 `Σ(qx)/Σ(q²)` 更新 s，最小 1e-6。交替 8 次，舍入为 FP16 后再选码。每字节 4 个权重，较小 K 索引放低位。N 可被 384 整除时 T=384，否则 T=512。码布局为 [N/T,K/128,4,T,8]，scale 为 [N/T,K/128,T]。实际源码见 [quant_sym.py](performanceOpt/scripts/kplm9050/nd/w2/sym/quant_sym.py)。

**硬件展开与零点修正。** 实机探针确认载入模式 1 令 2 位码在片上展开为 0、1、2、3。激活按 token 以绝对最大值动态量化到 INT8。Cube 做整数乘加，每组的 INT32 点积经向量路径修正，再用 FP32 累加。对称版利用 `Σa(2u−3)·s = (Σau−1.5Σa)·(2s)`，另外乘激活 scale。绑定时检查 FP16 scale 翻倍可无损还原。投影码以真实打包字节进入手机，未在 CPU 预扩成 INT8。旧的非对称方案用 `u−2`，采用相应的编码转换和修正，严禁混用。详见 [内核生成](performanceOpt/scripts/kplm9050/nd/w2/kernels.py) 和 [修正代码](performanceOpt/scripts/kplm9050/nd/w2/unsigned.py)。

**输出头。** 84,480 行全部评分。W4 每 128 个值一组，`s=max(max(x)/7,min(x)/−8,1e−6)` 舍入成 FP16，再将 `round(x/s)` 限制到 [−8,7]。保留原头的 64,880,640 字节码和 2,027,520 字节 scale。四个核各自选最大值，再合并，分数相同取较小 ID。[分片](performanceOpt/scripts/kplm9050/nd/head_pick.cpp) 和 [归并](performanceOpt/scripts/kplm9050/nd/head_merge.cpp) 都在图内。辅助 `head.i2` 只用于实验，正式头为 W4。

**GQA。** 每核处理三个 Q，其中相邻两个共用历史 KV，第三个独立。每层 K、V 各从 12 份读取降到 8 份。位置 0–223 将 K、V 分开缓冲，在 QK 打分期间提前读 V，224–255 使用共享缓冲并等待 K 完成。选择 [gqa_ahead.cpp](performanceOpt/scripts/kplm9050/nd/w2/decopt/gqa_ahead.cpp) 的原因是同批六轮长文本从 131.34 到 133.07、长图文从 126.65 到 131.46。短文本相邻 Q 共享版略高，发布时统一选长测更快的版本。

**内存。** 每层 7,667,712 字节，28 层共 214,695,936 字节。主干 6,709,248 个 FP16 缩放共 13,418,496 字节，输出头 66,908,160 字节。合计逻辑权重 295,022,592 字节/步，比 W4 的 509,718,528 少 42.12%。按正式长文本和图文折算约 39.63 和 43.61 GB/s。这一估计没有包括缓存命中、KV、激活、读写放大以及系统其他流量，不能作为物理 DDR 硬件吞吐或利用率。性能瓶颈的历史实验见 [W4 带宽报告](performanceOpt/scripts/kplm9050/nd/BANDWIDTH.md)。

## 6. 恢复 W2 版本库与独立对照

```bash
gh release download "$TAG" -R "$REPO" -D "$A" \
  -p kirin9050_w2_variants.zip -p random_fp16.pth \
  -p kirin9050_mixed_evidence.zip -p kirin9050_w8_w2_w4_phone.zip
python "$R/replay.py" verify "$A"/*.zip "$A/random_fp16.pth"
python "$R/restore_variants.py" "$A/kirin9050_w2_variants.zip" "$JOB/variants"
python "$R/bind.py" "$JOB/variants" "$JOB/bound"
python -m zipfile -e "$A/kirin9050_mixed_evidence.zip" "$JOB/mixed"
(
  cd "$JOB/mixed/w2"
  python summarize.py --strict
  python verify_long.py
  python compare_mix.py mix/check mixref/check sym2/check symref/check --require-pairs --json comparison.json
)
```

`restore_variants.py` 根据 `index.json` 还原按 SHA-256 去重的片段。INT4 对照的 bank 用查表逐字节恢复，最后与标签中的 [164 项指纹](reproduce/kirin9050/variant_files.json) 逐个对比。预期 `PASS 164 files, 48 OMC`。这些 OMC 中包含模板和诊断图，不能当成 48 个独立的可运行模型。`bind.py` 另检验三张语言图各 112 个 scale 区间互不重叠、解码头占两段且逐字节等于 W4，最终生成 3 个正式图和 `banks.bin`。

|恢复目录，相对 `$JOB/variants`|说明|允许用来做什么|
|---|---|---|
|`models/w2s*.omc`、`models/w2m*.omc`、`models/w2a*.omc`|编译模板、.info 区间、回读 JSON、日志和 .ok|编译与绑定排查。模板仍有占位缩放，不能直接作为部署版|
|`models/pick4*`、`picktrace*`、`opt6*`、`opt14*`|W4 基线和输出头来源|核对全词表头、构造 W4 等价展开|
|`w2/u2`|早期 W2 主干和 W2 头，只有已绑定 trace、bank、文本诊断输出|连通性与诊断。没有声称它有完整正式手机包或等于正式速度|
|`w2/mix`|非对称 W2 主干和 W4 头，档位 −2、−1、0、1|与 `mixref` 比较。随机模型多轮同一 ID，不作为默认|
|`w2/sym2`|对称 W2 主干和 W4 头，档位 −3、−1、1、3|正式 PF6、PF14 和 bank 来源，默认解码图后续被 aheaddec 替换|
|`w2/ref4`、`mixref`、`symref`|原 W2 数值无损展开到 INT4 的图和 bank|用于验证打包与解包。这里的展开结果与原生 W4 量化的模型含义不同|
|`w2/decopt`|deepdec、pipedec、pairdec、aheaddec，各自已有的 trace 和校验值|对称版实验。只替换解码图时仍使用同一套 sym2 bank 和 Prefill|
|`w2/probes`|128 × 128 单位向量探针的二进制、OMC 和校验信息|检查硬件展开，探针源码见 `twob1.cpp` 至 `twob5.cpp`|

旧版手机包可单独解压到另一个设备目录，先核对包内 `SHA256SUMS`，再运行 `sh run_phone.sh text 192` 和 `sh run_phone.sh image 160`。该包用 CPU SDOT 运行 ViT，视觉平均约 2379 ms，图文 Prefill 只计语言模型。早期同批基线长测文本 94.41 对 129.09，图文 93.04 对 127.84 tokens/s。详细见 [混合精度对照](performanceOpt/scripts/kplm9050/nd/w2/RESULTS.md)。正式包已替换视觉路径与 GQA，切勿混合两套日志。

## 7. 从固定 FP16 重做语言量化

```bash
python -m pip install torch==2.9.0
python "$R/from_fp16.py" "$A/random_fp16.pth" "$JOB/quant"
python "$R/bind.py" "$JOB/variants" "$JOB/rebound" --quantized "$JOB/quant"
for n in dec.omc pf6.omc pf14.omc banks.bin; do
    cmp "$JOB/rebound/$n" "$JOB/phone/nd/$n"
done
cmp "$JOB/quant/emb84480.bin" "$JOB/phone/emb84480.bin"
```

1. 只读取预先登记的两种序列化指纹。服务器 `93bcc1b5…` 和原主机 `f942d1df…` 的存储和结构相同，容器中的序列化 ID 不同。所有成员按名字排序，每个名字后追加一个零字节和该成员内容，排除末尾为 `/serialization_id` 的成员，两份 SHA-256 均为 `635e29e27457e031c4e7e929c45e44743bb09ef7959f3157aa1f6f26b6500ea2`。正式下载固定采用服务器文件。
2. 读取时启用 `weights_only=True` 和 CPU mmap，验证 311 项、FP16、共享嵌入和输出头、归一化权重均为 1。去重后 988,639,744 参数。先导出 259,522,560 字节嵌入表，再逐层执行第 5 节的量化。每一块写回后复读，检验最近码、分组、布局和有限 scale。
3. 生成 `banks.i2` 214,695,936 字节，`head.i2` 32,440,320 字节，`scales.bin` 15,446,016 字节。末尾是辅助 2 bit 头的 scale。正式模型只取前 6,709,248 项主干 scale，并用独立 W4 重算核对输出头码与 scale 指纹。
4. 将 `w2saheaddec`、`w2spf6`、`w2spf14` 中每层 qkv/out/gu/down 的 112 个原始缩放区间回填，输入其他字节保持不动。`bind.py` 不信任固定偏移，按对应模板的 .info、.log 和哈希检查。精确复现模式以一次完整 cmp 为准。若改量化算法、权重或编译器，保留基线，在新版本建立新的数值对照，不能跳过失败的校验。

### 7.1 可选，从 151,936 词表的随机源重新生成

历史源为 [配置](performanceOpt/checkpoints/kirin_perception_lm/original/config.json) 中的 `llm_config`。先验证配置摘要 `bd7f75b042a966c828cdcea9213556ee6f646db5b9498a67e5323517415c6e14`。种子 20261230，先生成完整嵌入，再按层生成。直接一开始用较小词表会消耗不同数量的随机数，后面 28 层都将变化。脚本按 512 行分块，在 FP32 取样后转 FP16，并复用输出头存储。额外准备数 GB 空间。

```bash
export SCRIPTS="$PWD/performanceOpt/scripts"
mkdir -p "$JOB/seed-run/legacy_151936" "$JOB/seed-run/full"
(cd "$JOB/seed-run/legacy_151936" && python "$R/seed/generate.py")
(cd "$JOB/seed-run/full" && python "$R/seed/full/crop.py")
python - "$A/random_fp16.pth" "$JOB/seed-run/v84480/random_fp16.pth" <<'PY'
import sys, torch
a,b=(torch.load(x,map_location='cpu',weights_only=True,mmap=True) for x in sys.argv[1:])
assert a.keys()==b.keys() and len(a)==311
assert all(torch.equal(a[k],b[k]) for k in a)
assert b['lm_head.weight'].data_ptr()==b['model.embed_tokens.weight'].data_ptr()
print('PASS all tensors')
PY
```

如 PyTorch 的版本、随机实现或保存格式变化，先比所有张量再诊断序列化差异。发布验证采用已有两个 FP16 文件，没有在本次发布时重新执行 151,936 源生成。真实训练模型需要提供精确的 tokenizer 索引映射、视觉权重和非单位归一化权重，重新验证量化质量。

## 8. 视觉权重、运行器与重打包

在有 Python 3.12、NumPy 2.3.5、PyTorch 2.9.0 和 Zig 0.14.1 的主机执行。工具把编译输出和缓存放入新目录，不写入原工程。若只重算视觉，可省略 `--zig`。若只重建运行器，可省略 `--vision`。

```bash
python -m pip install ziglang==0.14.1
ZIG="$(python -c 'import pathlib,ziglang;print(pathlib.Path(ziglang.__file__).parent/"zig")')"
python "$R/build_host.py" "$JOB/host" --zig "$ZIG" --vision
python "$R/compare_elf.py" "$JOB/phone" "$JOB/host"
python "$R/repack.py" "$A/kirin9050_all_npu.zip" "$JOB/rebound" "$JOB/quant" "$JOB/host" "$JOB/rebuilt.zip"
cmp "$JOB/rebuilt.zip" "$A/kirin9050_all_npu.zip"
```

- `build_host.py` 在新目录创建 `kplm_random_1b/full/speed90/nd` 层级，保留原始相对路径。先调用 `w2/runner.sh` 生成 2 bit 执行器，再通过 `vn/integrate.py` 将视觉线程合入 `joint.c`。`dyn.sh` 用 Zig 交叉编译 aarch64-linux-musl，启用 fullfp16 和 dotprod，链接到 `/lib/ld-musl-aarch64.so.1`。动态依赖要由目标系统提供，不能在普通桌面环境执行手机 ELF。
- 视觉侧先用固定种子产生 3×512×512 FP32 输入，再按相同随机序列生成 patch、12 层视觉块和 bridge 的权重。`export_vision.py` 导出 430,777,344 字节。`vision/quant_vit.py` 沿输出通道计算 `max(abs(w))/127` 并限制 scale 下界，写入 106,758,144 个 INT8 码。`vn/prepare.py` 把 51 个矩阵重排为 Cube 所需布局，逐个逆变换校验，层间值和仿射参数使用 FP16。校验 `assets/patch.bin`、`b00.bin` 至 `b11.bin`、`bridge.bin`，共 14 份。
- 重编后源路径会进入 ELF 的调试区，原始整文件 SHA 可能变化。`compare_elf.py` 比较入口以及所有 SHF_ALLOC 区段的名字、类型、标志、地址、大小、对齐和内容。即使一致，更换可执行文件后仍需另跑真机。原包使用经实测的原件。
- `repack.py` 从重算结果替换 14 个视觉权重、输入像素、嵌入表、3 个语言 OMC 和 bank 共 20 项。保留发布包中的三个已编译视觉图、四个已测运行器、两个 shell 入口、说明和校验表，沿用原 ZIP 条目元数据。最终 SHA 应为 `00b4f3bbc2c7d52ebb57572f837df195bb00d54ffe1654b686ecc8ca3c17bc34`。该步骤验证重新量化和模板绑定，没有重新运行 OMG。

## 9. 对照和数值验收

1. 从 `$JOB/audit/nd/w2/vn/device` 读取 `compare_reuse.json`。先验证 patch、12 个 block、bridge 共 14 个阶段齐全，再核对 14 执行器和 3 执行器的输出逐字节相同。桥接输出指纹应为 `a4cbfd47ada4887e195d40e59d1bac4c35f565408ca24731d09ad5ea1cfd67fe`。和独立 PyTorch W8A8 输出的余弦约 0.999649，相对 L2 约 2.65%。
2. 检查 `$JOB/variants/w2/decopt/aheadtrace.omc` 对应的六份全词表 FP16 分数。文本和图文各取首词及后两次，共 506,880 项。ahead、pair 和原对称 W2 同权重的输出逐字节相同。独立 CPU 参考的 Top-1 六次相同，余弦为 0.998285–0.998544。禁止直接要求 W2 和原 W4 模型输出逐项相同。
3. 重新做诊断时，另建已核验的手机目录，在 `nd/` 添加 `aheadtrace.omc`，先用 `sh run_split.sh image 2` 生成同版 `vit_phone.bin`。下列命令在设备目录内执行。每次保存本次诊断文件后再做另一输入，避免覆盖。

```sh
export PERF=4 BAND=0 PRIORITY=3 PIN=0x4000
PF=pf6 STEPS=2 DUMP_KV=1 TRACE=1 ./nd/run2 text aheadtrace
sha256sum nd/logits0.bin nd/logits1.bin nd/logits2.bin nd/full_kv.bin
# 保存文本文件后再跑图文
PF=pf14 STEPS=2 DUMP_KV=1 TRACE=1 ./nd/run2 image aheadtrace
sha256sum nd/logits0.bin nd/logits1.bin nd/logits2.bin nd/full_kv.bin
```

4. 正常图使用 `PF=pf6 STEPS=192 DUMP_KV=1 ./nd/run2 text dec`；图文使用 `PF=pf14 STEPS=160 DUMP_KV=1 ./nd/run2 image dec`（需要该图的视觉特征）。用 [metrics.json](performanceOpt/scripts/kplm9050/nd/w2/decopt/metrics.json) 中 `kv_sha256` 和 `trace_sha256` 对照。两步、192/160 步以及 249/185 步分别使用自己的 key。KV 文件应为 28 × 786,432 = 22,020,096 字节，logits 每份 168,960 字节。出现差异先定位首个变化的 token、层或区间，再检查错版 bank、scale、视觉特征和头。诊断、校验、日志额外 I/O 不计入性能轮。
5. 优化结果用同版手机、同一输入、相同轮数做交错比较，报告每轮总时长、步数、P95、首词和吞吐的变化。若目标是 120 tokens/s，对应每步平均 8.333 ms，单步可有波动。速度与正确性分别判定，不能从温度或调频未知的单轮数据判定回归原因。

## 10. Linux 上从源码编译 OMC

这是工具链开发路径。前面的数字复核、上机、W2 重算和模板绑定都不需要安装此工具链。这里记录原环境与各脚本的依赖，本次发布未从干净的 Linux 主机完成一次全套厂商工具链冷构建。独立构建后以模型分区、正确性和真机日志验收。编译器可能写入时间和路径，不应把重新编译的 OMC 整文件 SHA 作为唯一的正确性标准。

### 10.1 环境和目录

- 在独立 Linux x86_64 环境以普通用户运行。原环境 Python 3.10.12、g++ 11.4.0、PyTorch 2.9.0+cpu、NumPy、ONNX、protobuf、nlohmann/json。主机离线工具另用 Python 3.12。原机 Mobile-Station 9.3.0、CANN Kit tools 7.0.1.0、目标 kirin9050，独立内核检查 `dav-l510`。原 OMG 可执行文件 SHA-256 为 `4d30ba267012421dabd94ff64b644e2a3f4fbc6c30de7c22eedeaea85a0b8f26`。下载、哈希和安装参考 [SDK 原始指南](docs/zh/kirin_sdk_guide.md)。SDK、设备系统库和登录凭据由内部环境提供。
- 历史脚本使用固定绝对目录。准备一个同名独立容器或虚拟机，避免在已运行的编译工作区覆盖 `nd9050`。`/home/admin/cann-local-lm` 为本标签仓库，`/home/admin/kplm_random_1b` 为构建根，`/home/admin/performanceOpt/outputs` 为原安装布局。`seed/env.sh` 是历史环境示例，列出了原环境额外 PYTHONPATH。只需核心流程时，确保 `nd/env.sh` 最终覆盖 PYTHONPATH 后仍能导入 numpy、onnx 和 torch。
- 工具树下要有 `Ascend/cann/bin/ccec`、`Ascend/cann/x86_64-linux/asc`、`kirin9050_omg/tools/{platform,tools_ascendc,tools_omg}`、`kirin9050_omg/env.sh`、`toolkits/build-deps/nlohmann_json/include/nlohmann/json.hpp`。环境模板见 [nd9050/env.sh](reproduce/kirin9050/seed/nd9050/env.sh)。缺少工具或版本不同，先核对 SDK 指南与实际安装路径。不要把服务器的凭据或整棵 SDK 复制进仓库。

### 10.2 建立独立的注册环境

以下假设 `A` 指向已下载并核对的附件，原始工具和开发头均已就绪。先检查路径。若 `B` 已存在请改用新的隔离环境。不要把旧目录整体删除。

```bash
set -eo pipefail
cd /home/admin/cann-local-lm
R="$PWD/reproduce/kirin9050"
K="$PWD/performanceOpt/scripts/kplm9050"
B=/home/admin/kplm_random_1b
O=/home/admin/performanceOpt/outputs
test -x "$O/Ascend/cann/bin/ccec"
test -x "$O/kirin9050_omg/tools/tools_omg/master/omg"
test -e "$O/toolkits/build-deps/nlohmann_json/include/nlohmann/json.hpp"
test ! -e "$B"
mkdir -p "$B/v84480" "$B/custom9050/tools"
cp "$R/seed/env.sh" "$B/"
cp "$R/seed/v84480/"*.json "$B/v84480/"
cp "$A/random_fp16.pth" "$B/v84480/"
(cd "$B/v84480" && echo '93bcc1b5a8ee88eb8505d55621c098efd39cd8d103bd042958c07964a45dbed1  random_fp16.pth' | sha256sum -c -)
cp -a "$O/kirin9050_omg/tools/"{platform,tools_ascendc,tools_omg} "$B/custom9050/tools/"
cp "$R/seed/nd9050/env.sh" "$B/custom9050/env.sh"
cd "$K"
source "$B/env.sh"
python3 -c 'import torch, numpy, onnx; print(torch.__version__, numpy.__version__, onnx.__version__)'
python3 pack.py
python3 kit_header.py
bash plugin.sh
bash stage.sh
python3 adapter.py
python3 postproc.py
cd nd
bash install.sh
test -s "$B/ndbuild/register.cpp"
test -s "$B/nd9050/tools/platform/kirin9050/lib64/libcustom_op.so"
```

`pack.py` 在 `custom_weights/g00` 至 `g28` 写 W4 码和 FP16 scale，供模板占位和输出头使用。每组有 ready 标记。`kit_header.py` 在本仓库临时构建目录创建注册表兼容头，`plugin.sh` 链接自定义 host、tiling 和 ONNX 注册。`stage.sh` 与 `adapter.py` 设置工具副本的内核和 Python 适配，`postproc.py` 为该工具版本处理 ELF 元数据。`nd/install.sh` 生成 ND 图的算子注册表、固定形状校验和 tiling。脚本对源文件片段做精确匹配，断言报错时需核实厂商版本及代码差异。

### 10.3 生成图、分区检查和绑定

```bash
cd "$K/nd"
bash w2/build.sh w2sdec w2strace w2spf6 w2spf14
bash w2/decopt/ahead.sh w2saheaddec w2saheadtrace
bash w2/vn/build.sh vnapatch:patch vnablock:block vnabridge:bridge
(
  cd "$B/ndbuild"
  for n in w2sdec w2strace w2spf6 w2spf14 w2saheaddec w2saheadtrace vnapatch vnablock vnabridge; do
    sha256sum -c "$n.ok"
    test "$(head -c 4 "$n.omc")" = IMOD
    grep -F 'partition type NPU:1, CPU:0, GPU:0, ISP:0' "$n.log" | tail -1
    grep -q NPUCL "$n.json"
    if grep -q CPUCL "$n.json"; then exit 4; fi
  done
)
```

- `build.sh` 根据第一个名字选择模式，`w2s` 为对称主干配 W4 头，`w2m` 为非对称主干配 W4 头，`w2a` 是旧的实验路径。每次仅传相同模式的模型。`ahead.sh` 将 GQA 替换为提前读取 V 的实现。`vn/build.sh` 暂时切到视觉注册并在退出时还原。各阶段共用排他锁，不要并行覆盖同一份插件。
- `nd/compile.sh` 中 OMG 的核心参数为 `--framework=5 --platform=kirin9050 --target=omc --weight_data_type=FP16`，具体端口取该图的 `.args`。图端口 FP16 可以作为原始码的承载格式。实际权重位宽由 bank 字节数、内核读法和 scale 决定。若看到 `CPUCL`、缺失分区记录或回退，停止测速。图内是否有额外布局转换还应结合回读 JSON 和 profiling 核实。
- 原始 Linux 编译输出在 `ndbuild`，其中语言图仍需绑定正确 scale。用 `python3 w2/template.py encode w2saheaddec 1 > "$B/ahead.transport"` 定位本次编译的精确权重区间。Prefill 的最后一个参数用 0，带头图用 1。`transfer.py` 以实际生成的 W4 占位内容匹配区间，要求地址有序、无重叠。若只做第 6 节的固定版本复现，使用归档的 .info 和 .omc 即可。
- 重新编译且 SHA 变化时，在独立副本执行 `python3 w2/template.py decode w2saheaddec < "$B/ahead.transport"`，其余两图同理。需有同一份 `custom_weights` 或对应 weight_cache。输出是新的 `models/*.info`、`.omc`、`.log`、`.json` 和 `.ok`。此时只能使用本次生成的偏移。基于 `w2/mix_export.py` 和 `w2/decopt/bind.py` 按层、键、类型匹配，另建候选目录，确认 112 段、W4 头和全部分区后跑第 9 节。不同 OMC 不得硬套标签偏移或修改基准清单让检查通过。
- 旧版想复现实验时，先看 [W4 流水线](performanceOpt/scripts/kplm9050/nd/PIPELINE.md)、[W2 量化对照](performanceOpt/scripts/kplm9050/nd/w2/RESULTS.md) 和 [NPU 视觉及 GQA 结果](performanceOpt/scripts/kplm9050/nd/w2/vn/RESULTS.md)。历史脚本中的手机目录属于原始实验，复跑用新路径。`.ok` 和 ready 会使部分构建跳过。修改源码后使用新的输出、缓存和标签，保留基线作对照。

## 11. 常见故障与内部交付

|现象|先核实的证据|处置|
|---|---|---|
|下载 404 或 zip 很小|账号、标签、权限、SHA|用 `gh release download` 取私有附件，排除登录页和传输中断|
|解压或设备校验失败|整包、Git 里的 29 项与设备指纹|只重取失败的包，换空目录重新发送|
|shape / ports 错误|58 输入、29 输出、bank 为每层 7,667,712 字节|核对是否混用了 W4 bank、全 W2 头和正式模板|
|首词就不同|输入 ID、像素、bridge 指纹、末位置、pf6/pf14 调用数|从视觉或首词开始定位，禁止先调性能参数|
|后续 token 变动|逐步 KV、位置标记、224 位置前后的独立缓冲逻辑|缩小到第一个不一致步，在独立目录调用 trace|
|全词表输出不一致|是否使用原 W2 的 W4 等价展开、scale 是否乘 2、是否保留 W4 头|比较码和 scale，再看反量化顺序与同分规则|
|速度偏低|每轮 wall、P95、设备状态、绑核响应、CPU 回退、诊断开关|同温度重跑交错对照，记录原始轮次，避免仅报告最快轮|
|编译未产出或内存不足|`.log`、`.inspect`、`.args`、工具版本、可用 RAM、磁盘和编译锁|`bounded.py` 保护内存，先解决资源和工具版本，再按单图顺序重试|

内部 agent 的交付物应包含 git commit、标签、实际附件哈希、设备和系统版本、测试输入、命令、各轮完整日志、退出码、每步 token、首词、Prefill、Decode、P95、异常轮原因及对照结果。另列正确性、性能和未验证部分。只做过归档重算时标注“离线复核”，只有重新运行设备后才可标注“本次真机实测”。不得上传账号凭据、设备序列号或私人日志。

