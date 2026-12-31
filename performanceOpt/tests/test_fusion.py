"""Post-export regressions for the optional KPLM graphs, CPU only."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from cann_local_lm.models.fused_ops.kplm import attention
from kplm_attention import split_cache_attention, tiled_vision_attention
from kplm_blocks import merge_greedy_shards
from kplm_export import inputs
from test_kplm import step

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()


def run_model(folder, kind, fn):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        str(ROOT / folder / (kind + "_0") / "model.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )
    return fn(sess)


class TestFusion(unittest.TestCase):
    def test_four_layers(self):
        weights = []
        for kind in ("prefill", "decode"):
            folder = ROOT / ("segment_" + kind) / (kind + "_0_3")
            weights.append(digest(folder / "weights_0.bin"))
            graph = json.loads((folder / "ep_json_with_ascend_ir.json").read_text())[
                "graph_module"
            ]["graph"]
            self.assertEqual(len(graph["outputs"]), 9)
            ops = [op["type"] for n in graph["nodes"] for op in n["ascend_ir"]["ops"]]
            self.assertEqual(
                [
                    ops.count(t)
                    for t in ["AddRmsNorm", "SwiGlu", "FusedInferAttentionScore"]
                ],
                [7, 4, 4],
            )
        self.assertEqual(*weights)

    def test_hard_mask(self):
        torch.manual_seed(17)
        for n in [1, 16]:
            for start in [0, 7, 256 - n]:
                q = torch.randn(1, 12, n, 128)
                k, v = torch.randn(2, 1, 6, n, 128)
                pk, pv = torch.randn(2, 1, 6, 256, 128)
                mask = torch.full((1, 1, n, 256 + n), -10000.0)
                mask[..., :start] = 0
                mask[..., 256:] = torch.triu(mask[..., 256:], 1)
                keys, values = torch.cat((pk, k), 2), torch.cat((pv, v), 2)
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q,
                    keys.repeat_interleave(2, 1),
                    values.repeat_interleave(2, 1),
                    attn_mask=mask,
                )
                # Kirin9030 FIA only sees the valid prefix and current block.
                # The removed cache tail is always masked under the 256-token limit.
                history = 256 - n
                aligned = inputs("decode" if n == 1 else "prefill", kirin_fia=True)
                self.assertEqual(aligned["past_k"].shape[2], history)
                self.assertEqual(aligned["past_v"].shape[2], history)
                self.assertEqual(aligned["mask"].shape[-1], 256)
                aligned_mask = torch.cat((mask[..., :history], mask[..., 256:]), -1)
                if start == 7:
                    torch.testing.assert_close(aligned["mask"], aligned_mask)
                actual = attention(
                    q, torch.cat((pk[:, :, :history], k), 2),
                    torch.cat((pv[:, :, :history], v), 2), aligned_mask,
                )
                torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)
                for y in (
                    attention(q, keys, values, mask),
                    split_cache_attention(q, k, v, pk, pv, mask),
                ):
                    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-4)

    def test_vision_last_tile(self):
        q, k, v = torch.randn(3, 1, 12, 129, 64)
        torch.testing.assert_close(
            tiled_vision_attention(q, k, v),
            torch.nn.functional.scaled_dot_product_attention(q, k, v),
            atol=1e-5,
            rtol=1e-4,
        )

    def test_ort_cache(self):
        rng = np.random.default_rng(311)
        h = rng.standard_normal((1, 16, 1536), dtype="f")
        for start in [0, 240]:
            cache = rng.standard_normal((2, 1, 6, 256, 128), dtype="f")
            ref = run_model(
                "smoke/mobi",
                "prefill",
                lambda s, cache=cache, start=start: step(s, h, cache, start),
            )
            y = run_model(
                "deep_mobi",
                "prefill",
                lambda s, cache=cache, start=start: step(s, h, cache, start),
            )
            for a, b in zip(y, ref, strict=True):
                np.testing.assert_allclose(a, b, atol=5e-5, rtol=1e-4)

            def decode(s, cache=cache, start=start, ref=ref):
                for i in range(16):
                    output = step(s, h[:, i : i + 1], cache, start + i)
                    for a, b in zip(output, ref, strict=True):
                        np.testing.assert_allclose(
                            a, b[..., i : i + 1, :], atol=5e-5, rtol=1e-4
                        )
                    cache[:, :, :, start + i : start + i + 1] = output[1:]

            run_model("deep_mobi", "decode", decode)

    def test_head(self):
        graph = json.loads(
            (ROOT / "greedy_cann/head_0/ep_json_with_ascend_ir.json").read_text()
        )["graph_module"]["graph"]
        ops = [op["type"] for n in graph["nodes"] for op in n["ascend_ir"]["ops"]]
        self.assertIn("ArgMaxWithValue", ops)
        h = np.random.default_rng(6).standard_normal((1, 1, 1536), dtype="f")

        def predictions(sess):
            return [sess.run(None, {"hidden": x}) for x in [h, h * 0, -h]]

        full = run_model("smoke/mobi", "head", predictions)
        top = run_model("greedy_mobi", "head", predictions)
        for (logits,), (val, idx) in zip(full, top, strict=True):
            self.assertEqual(idx.item(), logits.argmax())
            self.assertAlmostEqual(val.item(), logits.max(), places=5)
        self.assertEqual(
            merge_greedy_shards([(0, 1)] * 6 + [(2, 18991), (2, 0)]), 7 * 18992 - 1
        )
        with self.assertRaises(ValueError):
            merge_greedy_shards([(0, 1)] * 7)


if __name__ == "__main__":
    unittest.main()
