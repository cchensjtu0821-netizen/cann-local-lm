# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build Qwen4 QSA with W4A8 projections, append-only state and sparse attention."""

import numpy as np
import torch
import torch.nn.functional as F
from gated_residual_graph import HIDDEN
from export_gated_residual import GatedResidual, checkpoint_tensor
from qsa_native_graph import HEAD_WIDTH, INDEX_HEADS, INDEX_WIDTH, KV_HEADS, QUERY_HEADS
from qsa_prepare_graph import append_prepare
from w4a8_graph import Fp16DenseWeight, W8a8DenseWeight, append_dense, make_w4_weight, quantize_rows


def rope_values(positions, dims, theta, dtype):
    inverse = theta ** (-torch.arange(0, dims, 2, dtype=torch.float32) / dims)
    phases = positions[:, None, None].float() * inverse[None, None, :]
    phases = torch.cat((phases, phases), dim=-1)
    return phases.cos().to(dtype), phases.sin().to(dtype)


CHANNELS = QUERY_HEADS * HEAD_WIDTH

INDEX_QUERY = INDEX_HEADS * INDEX_WIDTH


class QsaAttention:
    def __init__(self, checkpoint, layer, quantize, pack, *, draft=False, slim_qo_w8a8=False):
        cfg = checkpoint.config["text_config"]
        self.epsilon = cfg["rms_norm_eps"]
        self.rotary_width = int(HEAD_WIDTH * cfg["partial_rotary_factor"])
        self.theta = cfg["rope_parameters"]["rope_theta"]
        sparse = 0 <= layer < cfg["mtp_num_hidden_layers"] if draft else cfg["layer_types"][layer] == "full_attention"
        if self.rotary_width != 64 or not sparse:
            raise ValueError("Use a Qwen4 layer with sparse attention and the 64-channel rotary prefix")
        prefix = f"mtp.layers.{layer}." if draft else f"model.language_model.layers.{layer}."
        self.hc = GatedResidual(checkpoint, prefix + "attn_hyper_connection.", torch.float16).eval()

        def weight(name, shape):
            return checkpoint_tensor(checkpoint, prefix + "self_attn." + name, shape, torch.float16)

        sizes = {"query": ("q_proj", 2 * CHANNELS, HIDDEN),
                 "key": ("k_proj", KV_HEADS * HEAD_WIDTH, HIDDEN),
                 "value": ("v_proj", KV_HEADS * HEAD_WIDTH, HIDDEN),
                 "index": ("indexer.index_qk_proj", INDEX_QUERY + INDEX_WIDTH, HIDDEN),
                 "out": ("o_proj", HIDDEN, CHANNELS)}
        self.weights = {}
        for role, (name, n, k) in sizes.items():
            full_name = prefix + "self_attn." + name + ".weight"
            if draft and slim_qo_w8a8 and role in ("query", "out"):
                w_f32 = checkpoint_tensor(checkpoint, full_name, (n, k), torch.float32).numpy()
                amax = np.max(np.abs(w_f32), axis=1)
                sc_raw = amax / np.float32(127.0)
                sc_stored = np.where(amax > 0.0, sc_raw, np.float32(1.0)).astype("<f2").astype("<f4")
                denom = np.where(sc_raw > 0.0, sc_raw, np.float32(1.0))[:, None]
                w_s8 = np.clip(np.rint(w_f32 / denom), -127.0, 127.0).astype(np.int8)
                self.weights[role] = W8a8DenseWeight.from_prepacked(w_s8, sc_stored, name=full_name)
            elif draft or role == "index":
                matrix = weight(name + ".weight", (n, k))
                if role == "index":
                    matrix = F.pad(matrix, (0, 0, 0, (-n) % 256))
                self.weights[role] = Fp16DenseWeight(matrix, name)
            else:
                self.weights[role] = make_w4_weight(
                    checkpoint, full_name, lambda nm=name, rn=n, rk=k: weight(nm + ".weight", (rn, rk)), quantize, pack
                )
        self.gains = tuple(weight(name, (width,)) for name, width in (
            ("q_norm.weight", HEAD_WIDTH), ("k_norm.weight", HEAD_WIDTH),
            ("indexer.q_layernorm.weight", INDEX_WIDTH), ("indexer.k_layernorm.weight", INDEX_WIDTH)))

    def project_graph(self, graph, residual, rotary, last_live=None, *, compression=None):
        needs_a8 = any(not getattr(self.weights[role], "is_fp16", False) for role in ("query", "key", "value", "index"))
        if needs_a8 and getattr(graph, "wide_upmix_last_live", None) is not None:
            _, mixed, inject, codes, scale = graph.mix(residual, self.hc, output_a8=True)
            quantized = (codes, scale)
        else:
            _, mixed, inject = graph.mix(residual, self.hc)
            quantized = quantize_rows(graph, "attention_input", mixed, HIDDEN) if needs_a8 else None
        projections = [append_dense(graph, "project_" + role, mixed, self.weights[role], quantized, last_live=last_live)
                       for role in ("query", "key", "value", "index")]
        names = tuple(graph.scope + "_" + role for role in ("q_gain", "k_gain", "iq_gain", "ik_gain"))
        for name, gain in zip(names, self.gains, strict=True):
            graph.input(name, gain.shape, gain)
        prepared = append_prepare(graph, *projections, rotary, names, self.epsilon, compression=compression)
        return prepared, names[-1], inject

    def project_cache(self, graph, residual, rotary, last_live=None):
        _, mixed, _ = graph.mix(residual, self.hc, include_injection=False)
        needs_a8 = any(not getattr(self.weights[role], "is_fp16", False) for role in ("key", "value", "index"))
        quantized = quantize_rows(graph, "cache_input", mixed, HIDDEN) if needs_a8 else None
        key, value, index = (append_dense(graph, "project_" + role, mixed, self.weights[role], quantized,
                                         last_live=last_live) for role in ("key", "value", "index"))
        kgain, igain = graph.scope + "_k_gain", graph.scope + "_ik_gain"
        for name, gain in ((kgain, self.gains[1]), (igain, self.gains[3])):
            graph.input(name, gain.shape, gain)
        shape = ("DT_FLOAT16", (KV_HEADS, graph.rows, HEAD_WIDTH))
        key, value, raw = graph.add_typed("prepare_kv", "QsaKvRmsNormRopeLocalLM", {
            "k_projection": key, "v_projection": value, "index_projection": index, "rotary": rotary, "key_gain": kgain,
        }, {"key": shape, "value": shape, "index_key_raw": ("DT_FLOAT16", (graph.rows, INDEX_WIDTH))},
            {"epsilon": {"f": self.epsilon}})
        return key, value, raw, igain


    def rope_factors(self, positions):
        cos, sin = rope_values(positions, self.rotary_width, self.theta, torch.float16)
        return torch.cat((cos.squeeze(1), sin.squeeze(1)), dim=-1)
