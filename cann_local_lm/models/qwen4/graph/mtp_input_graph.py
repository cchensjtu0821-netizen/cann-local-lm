# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the Qwen4 draft input mixing path with native normalization and W4A8."""

import torch
from gated_residual_graph import GatedResidualGraph, HIDDEN, RESIDUAL, STREAMS
from export_gated_residual import checkpoint_tensor
from qsa_native_graph import join_matrices, slice_tensor
from w4a8_graph import Fp16DenseWeight, append_dense


class MtpInputProjection(torch.nn.Module):
    def __init__(self, checkpoint, dtype):
        super().__init__()
        cfg = checkpoint.config["text_config"]
        self.hidden = cfg["hidden_size"]
        self.streams = cfg["hc_count"]
        self.epsilon = cfg["rms_norm_eps"]
        for attr, name, shape in (
            ("embedding_norm", "pre_fc_norm_embedding.weight", (self.hidden,)),
            ("hidden_norm", "pre_fc_norm_hidden.weight", (self.hidden * self.streams,)),
            ("embedding_projection", "fc_embedding.weight", (self.hidden, self.hidden)),
            ("hidden_projection", "fc_hidden.weight", (self.hidden, self.hidden)),
        ):
            self.register_parameter(attr, torch.nn.Parameter(
                checkpoint_tensor(checkpoint, "mtp." + name, shape, dtype), requires_grad=False))


class NativeMtpInput:
    def __init__(self, checkpoint, quantize, pack):
        source = MtpInputProjection(checkpoint, torch.float16)
        if (source.streams, source.hidden) != (STREAMS, HIDDEN):
            raise ValueError("Unexpected Qwen4 draft input geometry")
        self.hidden_gain = source.hidden_norm
        self.embedding_gain = source.embedding_norm
        self.epsilon = source.epsilon
        self.hidden_proj = Fp16DenseWeight(source.hidden_projection, "mtp.fc_hidden.weight")
        self.embedding_proj = Fp16DenseWeight(source.embedding_projection, "mtp.fc_embedding.weight")

    def append(self, graph, residual, embedding, *, last_live=None):
        prefix = graph.scope
        for name, value in (("hidden_gain", self.hidden_gain), ("embedding_gain", self.embedding_gain)):
            graph.input(prefix + "_" + name, value.shape, value)
        norm_inputs = {
            "residual": residual,
            "embedding": embedding,
            "hidden_gain": prefix + "_hidden_gain",
            "embedding_gain": prefix + "_embedding_gain",
        }
        if last_live is not None:
            norm_inputs["last_live_row"] = last_live
        hidden, token, stream_last_live = graph.add_typed(
            "draft_norm",
            "MtpDualRmsNormLocalLM",
            norm_inputs,
            {
                "hidden": ("DT_FLOAT16", (graph.rows * STREAMS, HIDDEN)),
                "token": ("DT_FLOAT16", (graph.rows, HIDDEN)),
                "stream_last_live": ("DT_INT32", (1,)),
            },
            {"epsilon": {"f": self.epsilon}},
        )
        # The narrow GEMV accepts four rows. A wide projection accepts up to
        # 8,192 stream rows, so PF4096+ splits across panels.
        total = graph.rows * STREAMS
        panel = STREAMS if graph.rows <= 4 else 8192
        projected = []
        for start in range(0, total, panel):
            count = min(panel, total - start)
            streams = GatedResidualGraph(graph.graph, count, prefix + (f"_streams_{start}" if total > panel else "_streams"))
            streams.specs = graph.specs
            group = hidden if count == total else slice_tensor(
                streams, "slice", hidden, (start, 0), (start + count, HIDDEN), (count, HIDDEN))
            # stream_last_live = 4 * (last_live + 1) - 1 scales live rows to the 4-stream panel
            # without clipping; any secondary panel (graph.rows > 2048) falls back to full panel rows.
            panel_last_live = stream_last_live if (last_live is not None and start == 0) else None
            projected.append(append_dense(streams, "draft_hidden", group, self.hidden_proj, last_live=panel_last_live))
        hidden_proj = projected[0] if len(projected) == 1 else join_matrices(
            graph, "join_draft_hidden", projected, (total, HIDDEN))
        token_proj = append_dense(graph, "draft_token", token, self.embedding_proj, last_live=last_live)
        combine_inputs = {"hidden": hidden_proj, "token": token_proj}
        if last_live is not None:
            combine_inputs["last_live_row"] = last_live
        (out,) = graph.add("draft_combine", "MtpResidualAddLocalLM", combine_inputs, {"residual": RESIDUAL})
        return out, hidden, token
