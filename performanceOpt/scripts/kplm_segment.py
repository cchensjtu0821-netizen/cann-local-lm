"""CANN: four transformer layers per graph with residual+norm across layer boundaries."""

import argparse
import gc
import json
from pathlib import Path

import torch
from kplm_blocks import Block, Weights
from kplm_export import SOURCE, cann_export, inputs


class Segment(torch.nn.Module):
    deep = True

    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, hidden, cos, sin, mask, *cache):
        deltas = []
        normalized = self.layers[0].rms("ln1", hidden)
        for i, layer in enumerate(self.layers):
            down, residual, k, v = layer.decoder_core(
                hidden, normalized, cos, sin, mask, cache[2 * i], cache[2 * i + 1]
            )
            deltas.extend((k, v))
            if i + 1 < len(self.layers):
                normalized, _, hidden = torch.ops.cann_local_lm.kplm_add_rms_norm(
                    down, residual, self.layers[i + 1].params["ln1"]
                )
            else:
                hidden = residual + down
        return (hidden, *deltas)


@torch.no_grad()
def export_group(weights, kind, start, folder, soc):
    data = inputs(kind, kirin_fia=soc.lower() == "kirin9030")
    history = data.pop("past_k").shape[2]
    data.pop("past_v")
    layers = []
    expected = []
    hidden = data["hidden"]
    for i in range(start, start + 4):
        torch.manual_seed(500 + i * 10)
        layer = Block(weights, kind, i, "ref").eval()
        layer.fused = False
        k, v = torch.randn(2, 1, 6, history, 128).unbind()
        data[f"past_k_{i}"], data[f"past_v_{i}"] = k, v
        hidden, dk, dv = layer(hidden, data["cos"], data["sin"], data["mask"], k, v)
        expected.extend((dk, dv))
        layer.backend = "cann"
        layer.deep = layer.fused = True
        layers.append(layer)
    expected.insert(0, hidden)
    model = Segment(layers).eval()
    args = tuple(data.values())
    outputs = model(*args)
    for a, b in zip(outputs, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=5e-5)
    diff = max(
        (a - b).abs().max().item() for a, b in zip(outputs, expected, strict=True)
    )
    print(kind, start, "FP32 max diff", diff, flush=True)
    half = model.half()(*(t.half() for t in args))
    if not all(torch.isfinite(t).all() for t in half):
        raise ValueError("non-finite FP16 output")
    half_diff = max(
        (a.float() - b).abs().max().item() for a, b in zip(half, expected, strict=True)
    )
    name = f"{kind}_{start}_{start + 3}"
    cann_export(model, args, folder / name, soc)
    ep = Path(name) / "ep_json_with_ascend_ir.json"
    nodes = json.loads((folder / ep).read_text())["graph_module"]["graph"]["nodes"]
    if any(
        n["ascend_ir"]["source"] != "converter" or n["ascend_ir"]["device"] != "npu"
        for n in nodes
    ):
        raise RuntimeError("Check graph placement before compiling")
    ops = [op["type"] for n in nodes for op in n["ascend_ir"]["ops"]]
    counts = {
        op: ops.count(op) for op in ("AddRmsNorm", "SwiGlu", "FusedInferAttentionScore")
    }
    if list(counts.values()) != [7, 4, 4]:
        raise RuntimeError(counts)
    return {
        "name": name,
        "epair": str(ep),
        "operators": counts,
        "inputs": [{"name": k, "shape": list(v.shape)} for k, v in data.items()],
        "outputs": [list(t.shape) for t in outputs],
        "fp32_max_abs": diff,
        "fp16_eager_max_abs": half_diff,
    }


def main():
    import cann_local_lm.models  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--soc", default="Kirin9030")
    parser.add_argument("--kind", choices=["decode", "prefill"], required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--weights", type=Path)
    group.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.weights and json.loads(
        (args.weights / "config.json").read_text()
    ) != json.loads((SOURCE / "config.json").read_text()):
        raise ValueError("Only the archived configuration is supported")
    weights = Weights(args.weights)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "backend": "cann",
        "soc": args.soc,
        "synthetic": args.synthetic,
        "graphs": [],
    }
    for index in range(0, 4 if args.synthetic else 28, 4):
        torch.manual_seed(100 + index)
        row = export_group(weights, args.kind, index, args.out, args.soc)
        manifest["graphs"].append(row)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        gc.collect()


if __name__ == "__main__":
    main()
