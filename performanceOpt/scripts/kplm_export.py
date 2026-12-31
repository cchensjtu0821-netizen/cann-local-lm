"""Export independent KPLM graph units. Synthetic mode never loads user weights."""

import argparse
import gc
import json
import os
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch
from kplm_blocks import Block, Weights

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "checkpoints/kirin_perception_lm/original"
KINDS = ("decode", "prefill", "vision", "bridge", "patch", "head")


def inputs(kind, *, kirin_fia=False):
    if kind == "patch":
        return {"pixels": torch.randn(1, 3, 512, 512)}
    if kind in ("bridge", "vision"):
        return {"hidden": torch.randn(1, 1024, 768)}
    if kind == "head":
        return {"hidden": torch.randn(1, 1, 1536)}
    n = 16 if kind == "prefill" else 1
    positions = torch.arange(7, 7 + n)
    angle = positions[:, None] * 1e6 ** (-torch.arange(0, 128, 2) / 128.0)
    angle = angle.repeat(1, 2).view(1, 1, n, 128)
    # Arch31 requires the masked FIA key length (history plus query) to be
    # divisible by 32. Reserve the last n positions in the 256-token window.
    history = 256 - n if kirin_fia else 256
    mask = torch.full((1, 1, n, history + n), -10000.0)
    mask[:, :, :, :7] = 0
    mask[:, :, :, history:] = torch.triu(torch.full((n, n), -10000.0), 1)
    return {
        "hidden": torch.randn(1, n, 1536),
        "cos": angle.cos(),
        "sin": angle.sin(),
        "mask": mask,
        "past_k": torch.randn(1, 6, history, 128),
        "past_v": torch.randn(1, 6, history, 128),
    }


def cann_export(block, args, path, soc):
    import torch_delegate as td
    from cann_local_lm.converter.export.epair_utils import consolidated_weights_save
    from cann_local_lm.converter.export.ge_converters import register_ge_converters

    lite = td.LiteConfig(target_soc=soc)
    with td.lite_export_context(lite):
        register_ge_converters()
        if block.deep:
            from cann_local_lm.models.fused_ops.kplm import register_kplm_converters

            register_kplm_converters()
    ep = torch.export.export(block.half(), half_inputs(args), strict=False)
    with td.lite_export_context(lite):
        bundle = td.export_to_epair(ep, td.EpairConfig())
    consolidated_weights_save(bundle, path, max_file_size=2**30)


def half_inputs(args):
    return tuple(t.half() if t.is_floating_point() else t for t in args)


def as_tuple(y):
    return y if isinstance(y, tuple) else (y,)


def check_result(actual, expected):
    if expected.is_floating_point():
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def export_one(opts, weights, kind, index):
    torch.manual_seed(100 + KINDS.index(kind) + index * 10)
    name = f"{kind}_{index}"
    folder = opts.out / name
    folder.mkdir(parents=True, exist_ok=True)
    data = inputs(kind, kirin_fia=opts.deep and opts.backend == "cann" and opts.soc.lower() == "kirin9030")
    args = tuple(data.values())
    # Prefill and decode must share exactly the same synthetic parameters.
    torch.manual_seed(
        500 + KINDS.index("decode" if kind == "prefill" else kind) + index * 10
    )
    block = Block(weights, kind, index, "ref").eval()
    block.fused = False
    with torch.no_grad():
        expected = as_tuple(block(*args))
        if opts.greedy_head and kind == "head":
            block.greedy = True
            score, local_id = expected[0].max(dim=2)
            expected = (score, local_id.int())
        block.fused = True
        block.backend = opts.backend
        block.deep = opts.deep
        if opts.host_mask:
            block.separate_qkv()
            data["mask"] = data["mask"] < 0
            args = tuple(data.values())
        actual = as_tuple(block(*args))
        errors = []
        for a, b in zip(actual, expected, strict=True):
            check_result(a, b)
            errors.append((a - b).abs().max().item())
    row = {
        "name": name,
        "inputs": [{"name": k, "shape": list(v.shape),
                    "dtype": "bool" if v.dtype == torch.bool else
                    ("float16" if opts.backend == "cann" else "float32")}
                   for k, v in data.items()],
        "outputs": [list(v.shape) for v in actual],
        "fp32_fusion_max_abs": errors,
    }
    print(name, errors, flush=True)
    if opts.backend == "cann":
        with torch.no_grad():
            half_result = as_tuple(block.half()(*half_inputs(args)))
            row["fp16_eager_max_abs"] = []
            for a, b in zip(half_result, expected, strict=True):
                if not torch.isfinite(a).all():
                    raise ValueError(f"nonfinite FP16 result in {name}")
                row["fp16_eager_max_abs"].append((a.float() - b).abs().max().item())
        cann_export(block, args, folder, opts.soc)
        row["epair"] = str(
            (folder / "ep_json_with_ascend_ir.json").relative_to(opts.out)
        )
    else:
        import onnx
        import onnxruntime as ort
        from experiment import sha256

        path = folder / "model.onnx"
        torch.onnx.export(
            block,
            args,
            str(path),
            dynamo=False,
            opset_version=17,
            input_names=list(data),
            output_names=["score", "local_id"]
            if block.greedy
            else ["y", "delta_k", "delta_v"][: len(actual)],
        )
        onnx.checker.check_model(str(path), full_check=True)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(
            str(path), so, providers=["CPUExecutionProvider"]
        )
        values = session.run(None, {k: v.numpy() for k, v in data.items()})
        diffs = []
        for a, b in zip(values, expected, strict=True):
            t = torch.from_numpy(a)
            check_result(t, b)
            diffs.append((t - b).abs().max().item())
        row.update(
            onnx=str(path.relative_to(opts.out)),
            onnx_sha256=sha256(path),
            external_data_sha256={},
            ort_max_abs=diffs,
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mobi", "cann"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--deep", action="store_true", help="KPLM fused GE or split-KV/tiled ONNX"
    )
    parser.add_argument(
        "--greedy-head",
        action="store_true",
        help="Only return score and int32 local ID for each head shard",
    )
    parser.add_argument("--soc", default="Kirin9030")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--host-mask", action="store_true",
                        help="Use boolean mask and separate Q/K/V weights for Kirin9030 FIA")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--weights", type=Path)
    opts = parser.parse_args()
    if opts.host_mask and not (opts.backend == "cann" and opts.deep
                               and opts.soc.lower() == "kirin9030"
                               and set(opts.kinds) <= {"decode", "prefill"}):
        parser.error("--host-mask requires Kirin9030 CANN --deep --kinds decode and/or prefill")
    if opts.backend == "cann":
        import cann_local_lm.models  # noqa: F401 - register custom operators
    config = json.loads((SOURCE / "config.json").read_text())
    if (
        opts.weights
        and json.loads((opts.weights / "config.json").read_text()) != config
    ):
        raise ValueError("Only the archived configuration is supported")
    weights = Weights(opts.weights)
    opts.out = opts.out.resolve()
    opts.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "backend": opts.backend,
        "host_mask": opts.host_mask,
        "deep": opts.deep,
        "greedy_head": opts.greedy_head,
        "synthetic": opts.synthetic,
        "soc": opts.soc,
        "graphs": [],
    }

    def save():
        (opts.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    counts = {"vision": 12, "prefill": 28, "decode": 28, "head": 8}
    for kind in opts.kinds:
        for index in range(1 if opts.synthetic else counts.get(kind, 1)):
            manifest["graphs"].append(export_one(opts, weights, kind, index))
            save()
            gc.collect()


if __name__ == "__main__":
    main()
