# Kirin_PerceptionLM 深度融合实验

已生成 Kirin 9030 单层 FP16 Decode OMC。使用合成权重，尚未真机验证。见 [上机测试包](outputs/KPLM_Kirin9030_Decode0_FP16_Smoke.zip) 和 [两版编译结果](KIRIN_TOOLCHAIN.md)。


2026-12-28，Linux x86_64 CPU。模型结构沿用原始快照，权重为固定种子的合成参数。下列结果仅验证 CPU 实现和导出的中间图。本机后续已构建编译器，离线编译记录见 [工具链说明](KIRIN_TOOLCHAIN.md)。尚无真机对拍、NPU 实测耗时、功耗或内存收益。

## CANN 单层和跨层融合

新增 cann-local-lm/cann_local_lm/models/fused_ops/kplm.py。通过 torch.library 注册两个前端算子、CPU 实现与形状推导，GE 转换调用已有 AddRmsNorm 和 SwiGlu。注意力复用已有 FusedInferAttentionScore 接口。未新增 AscendC 硬件内核，也不依赖 Lite 模式的自动模式融合。

| 路径 | 改写 | 检查结果 |
|---|---|---|
| 视觉 | QKᵀ、缩放、Softmax、乘 V 交给融合注意力，保持双向全注意力 | 每层 1 个 FIA，epair 节点 46 → 31 |
| 语言 | FIA 接收 12 个 Q 头和 6 个 KV 头，保留 0 / -10000 硬掩码输入，图内转布尔 | Decode 57 → 37，Prefill 59 → 37 |
| 残差与前馈 | AddRmsNorm 同时返回归一化结果和残差，SwiGlu 直接处理 10240 维 Gate/Up | 每层 1 个 AddRmsNorm、1 个 SwiGlu |
| 四层段 | 前一层 Down 输出与残差合并时计算下一层输入归一化 | 每段 7 个 AddRmsNorm、4 个 SwiGlu、4 个 FIA |

节点计数来自 graph_module.graph.nodes，不能推算 kernel 次数。新增 [四层导出器](scripts/kplm_segment.py) 以一张图覆盖 4 层。真实参数模式计划将 28 层打成 7 张主干图，预填充和解码分别导出。合成模式只生成第 0 至 3 层。每段约 235 MiB 的 FP16 参数可能增加常驻压力，须验证权重共享和装载。CANN 路线仍拼接历史和当前 KV。FIA 的掩码形状、头数、257/272 的 KV 长度及算子支持均需在实际目标编译验证，不能传入软偏置。

四层段输入顺序为 hidden、cos、sin、mask，再按层序传入四对历史 K/V。每份历史为 [1,6,256,128]。输出顺序为末层 hidden，再按层序返回四对新增 K/V。主机需统一推进有效长度。合成测试中两个阶段的参数文件散列相同。

| 对未合并 FP32 参考的最大绝对误差 | 四层 Decode | 四层 Prefill |
|---|---:|---:|
| CPU FP32 融合路径 | 7.75e-7 | 1.49e-6 |
| CPU FP16 融合路径 | 0.005236 | 0.005236 |

## Mobiinfer 静态图改写

新增 Mobiinfer-HarmonyOS/transformers/llm/export/kirin_llm_offline/kplm_attention.py，使用标准 ONNX 算子。无需自定义运行时插件。

- 语言层先分别用历史 K 和当前 K 计算分数，只拼分数，统一 Softmax 后按原长度拆分，再分别乘历史 V 和当前 V 并相加。每行都保留当前有效位置。每步避免显式生成两份 [1,6,257,128] 的拼接缓存，代价是更多小矩阵乘法。主机仍需提供历史缓存。
- 视觉层只按 Q 轴每 128 行切块，每个块都看完整的 1024 行 K/V。单个分数张量从 12×1024×1024 缩为 12×128×1024。FP16 下理论大小从 24 MiB 降至 3 MiB，实际 FP32 ONNX 对应 48 MiB 与 6 MiB。编译器可能并行执行各块，峰值须实测。
- ORT 对参考的最大绝对误差为 Decode 1.31e-6、Prefill 2.26e-6、视觉 4.77e-7。静态图按单步与 16 个位置的预填充分开导出，不能动态变长。

## 贪心输出

两条路径均可显式启用 --greedy-head。对每个 18992 行词表分片计算最大值与局部 int32 ID，主机调用 scripts/kplm_blocks.py 的 merge_greedy_shards，按词表顺序输入 8 对标量，相同最高分取最小 ID。CANN 导出含 ArgMaxWithValue。FP16 分数和 int32 ID 的理论有效负载合计 8×6=48 字节，原来是 151936×2=303872 字节，不含对齐及调用开销。只验证一个合成分片和八路归并逻辑。仍计算全词表并读取全部权重。仅适用于不修改 logits 的贪心选词，采样、重复惩罚或约束解码请保留完整输出。真机须核对并列时的索引规则。

## 复现

在 performanceOpt 下按 README 配置依赖和 PYTHONPATH，保留原 outputs/smoke 作基线。以下命令用于全新输出目录，已有结果可直接运行最后一行。

```bash
python3 scripts/kplm_export.py --backend cann --synthetic --deep --kinds decode prefill vision --out outputs/deep_cann
python3 scripts/kplm_export.py --backend mobi --synthetic --deep --kinds decode prefill vision --out outputs/deep_mobi
python3 scripts/kplm_segment.py --kind decode --synthetic --out outputs/segment_decode
python3 scripts/kplm_segment.py --kind prefill --synthetic --out outputs/segment_prefill
python3 scripts/kplm_export.py --backend cann --synthetic --greedy-head --kinds head --out outputs/greedy_cann
python3 scripts/kplm_export.py --backend mobi --synthetic --greedy-head --kinds head --out outputs/greedy_mobi
python3 -m unittest discover -s tests -v
```

对照每个目录的 manifest.json。先在匹配的编译环境里对 outputs/deep_cann 的 decode_0 和 outputs/segment_decode 的 decode_0_3 使用 kplm_compile.py，逐个确认分区与数值，再比较四次单层与一次四层的同步总时延、权重重载次数、DMA 配额和峰值内存。单层对比应依次使用相同的四层权重和缓存。模型与层号不同的图不能直接比较。
