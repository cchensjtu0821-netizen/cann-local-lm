"""Prepare raw inputs and FP16 CPU references for the Kirin9030 synthetic decode_0."""
from pathlib import Path
import hashlib
import json

import torch
import cann_local_lm.models  # noqa: F401
from kplm_blocks import Block, Weights
from kplm_export import inputs, half_inputs


@torch.no_grad()
def main():
    root = Path(__file__).resolve().parents[1] / "outputs/kirin9030_core"
    graph = root / "decode_0"
    spec = json.loads((root / "manifest.json").read_text())
    if not (spec["synthetic"] and spec["host_mask"] and spec["soc"] == "Kirin9030"):
        raise ValueError("Expected Kirin9030 synthetic host-mask export")
    torch.manual_seed(100)
    data = inputs("decode", kirin_fia=True)
    data["mask"] = data["mask"] < 0
    args = half_inputs(data.values())
    torch.manual_seed(500)
    block = Block(Weights(), "decode", 0, "cann").eval()
    block.deep = True
    block.separate_qkv()
    block.half()
    index = json.loads((graph / "weight_info.json").read_text())
    for name, tensor in block.named_parameters():
        blob = index["blobs"][index["graphs"]["single"][name]]
        with (graph / blob["bin"]).open("rb") as stream:
            stream.seek(blob["offset"])
            if stream.read(blob["size"]) != tensor.detach().contiguous().numpy().tobytes():
                raise ValueError("Weight mismatch: " + name)
    result = block(*args)
    dest = graph / "fixture"
    dest.mkdir(exist_ok=True)

    def save(group, names, tensors):
        records = []
        for i, (name, tensor) in enumerate(zip(names, tensors, strict=True)):
            if not torch.isfinite(tensor).all():
                raise ValueError(name)
            raw = tensor.contiguous().numpy().tobytes()
            path = dest / f"{group}_{i}_{name}.bin"
            path.write_bytes(raw)
            records.append(dict(index=i, name=name, file=path.name,
                                shape=list(tensor.shape), dtype=str(tensor.numpy().dtype),
                                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        return records

    record = dict(synthetic=True, reference="PyTorch CPU FP16 eager", valid_history=7,
                  inputs=save("input", ["x", "cos", "sin", "mask", "past_k", "past_v"], args),
                  outputs=save("reference", ["hidden", "delta_k", "delta_v"], result))
    (dest / "io.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Checked all parameter bytes and saved", dest)


if __name__ == "__main__":
    main()
