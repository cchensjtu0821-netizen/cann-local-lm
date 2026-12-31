"""CPU smoke integration on the six synthetic graph types, not phone accuracy."""

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "outputs/smoke"


def session(kind):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(SMOKE / "mobi" / (kind + "_0") / "model.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )


def step(model, hidden, cache, start):
    n = hidden.shape[1]
    angle = np.arange(start, start + n)[:, None] * 1e6 ** (
        -np.arange(0, 128, 2) / 128.0
    )
    angle = np.tile(angle, (1, 2))[None, None].astype("f")
    mask = np.full((1, 1, n, 256 + n), -10000.0, dtype="f")
    mask[:, :, :, :start] = 0
    mask[:, :, :, 256:] = np.triu(mask[:, :, :, 256:], 1)
    return model.run(
        None,
        {
            "hidden": hidden,
            "cos": np.cos(angle),
            "sin": np.sin(angle),
            "mask": mask,
            "past_k": cache[0],
            "past_v": cache[1],
        },
    )


class TestSmoke(unittest.TestCase):
    def test_pixel_shuffle(self):
        source = ROOT / "checkpoints/kirin_perception_lm/original/modeling_kplm.py"
        fn = next(
            n
            for n in ast.walk(ast.parse(source.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == "pixel_shuffle"
        )
        namespace = {}
        exec(  # noqa: S102 - isolated archived pixel_shuffle method only
            compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"),
            namespace,
        )
        x = torch.arange(1024 * 768).reshape(1, 32, 32, 768)
        ref = namespace["pixel_shuffle"](
            type("Config", (), {"ps_version": "v2"})(), x, 0.25
        )
        self.assertTrue(
            torch.equal(
                ref.reshape(1, 64, -1),
                x.reshape(8, 4, 8, 3072).transpose(1, 2).reshape(1, 64, -1),
            )
        )

    def test_cann_ir(self):
        folder = SMOKE / "cann"
        graphs = json.loads((folder / "manifest.json").read_text())["graphs"]
        self.assertEqual(len(graphs), 6)
        for row in graphs:
            nodes = json.loads((folder / row["epair"]).read_text())["graph_module"][
                "graph"
            ]["nodes"]
            self.assertTrue(
                all(
                    n["ascend_ir"]["device"] == "npu"
                    and n["ascend_ir"]["source"] == "converter"
                    for n in nodes
                )
            )
            ops = [n["target"].split(".")[-2] for n in nodes]
            if row["name"].startswith(("prefill", "decode")):
                self.assertEqual(
                    [ops.count(k) for k in ["mm", "rms_norm", "rotary_mul"]], [4, 4, 2]
                )
            if row["name"] == "vision_0":
                self.assertEqual(ops.count("addmm"), 4)
        self.assertEqual(
            (folder / "decode_0/weights_0.bin").read_bytes(),
            (folder / "prefill_0/weights_0.bin").read_bytes(),
        )

    def test_connected(self):
        rng = np.random.default_rng(13)
        image = rng.standard_normal((1, 3, 512, 512), dtype=np.float32)
        h = session("patch").run(None, {"pixels": image})[0]
        h = session("vision").run(None, {"hidden": h})[0]
        h = session("bridge").run(None, {"hidden": h})[0]
        self.assertEqual(h.shape, (1, 64, 1536))
        pre = session("prefill")
        cache = np.zeros((2, 1, 6, 256, 128), dtype="f")
        for pos in range(0, 64, 16):
            y, k, v = step(pre, h[:, pos : pos + 16], cache, pos)
            cache[:, :, :, pos : pos + 16] = [k, v]
        text = rng.standard_normal((1, 16, 1536), dtype=np.float32)
        ref = step(pre, text, cache, 64)
        del pre
        dec = session("decode")
        diffs = []
        for i in range(16):
            y, k, v = step(dec, text[:, i : i + 1], cache, 64 + i)
            for actual, expected in zip((y, k, v), ref):
                target = expected[..., i : i + 1, :]
                np.testing.assert_allclose(actual, target, atol=5e-5, rtol=1e-4)
                diffs.append(float(np.max(np.abs(actual - target))))
            cache[:, :, :, 64 + i : 65 + i] = [k, v]
        del dec
        logits = session("head").run(None, {"hidden": y})[0]
        self.assertEqual(logits.shape, (1, 1, 18992))
        self.assertTrue(np.isfinite(logits).all())
        print("prefill vs decode max abs:", max(diffs))


if __name__ == "__main__":
    unittest.main()
