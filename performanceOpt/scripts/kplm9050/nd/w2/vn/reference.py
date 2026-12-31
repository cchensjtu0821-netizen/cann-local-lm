"""Independent PyTorch W8A8 ViT reference at each 9050 graph boundary.

The only inference inputs are the original SDOT-format vit8.bin and pixels.f32.
Tensor edges and affine parameters are FP16. Attention, layer normalization
and GELU use FP32 internally. Reduction order and transcendental implementations
can differ from the device, so compare values as well as file digests.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
VISION = HERE.parent / "vision"
FULL = HERE.parents[3]
WEIGHTS = VISION / "vit8.bin"
PIXELS = FULL / "pixels.f32"
OUT = HERE / "ref"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(actual, reference):
    a, b = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (actual, reference))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Mismatched element counts or nonfinite output")
    e = a - b
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(cosine=float((a @ b) / denom) if denom else None,
                relative_l2=float(np.linalg.norm(e) / np.linalg.norm(b)),
                max_abs=float(np.max(np.abs(e))), rmse=float(np.sqrt((e*e).mean())),
                different=int(np.count_nonzero(e)))


def layer_norm(x, params):
    z = x.float()
    gamma, beta = params.float()
    centered = z - z.mean(-1, keepdim=True)
    var = centered.square().mean(-1, keepdim=True)
    return (centered * (var + 1e-6).rsqrt() * gamma + beta).half()


@torch.inference_mode()
def reference():
    manifest = json.loads((VISION / "vit8_weights.json").read_text())
    hashes = {path.name: digest(path) for path in (WEIGHTS, PIXELS)}
    if any(manifest["sha256"][name] != value for name, value in hashes.items()):
        raise ValueError("ViT inputs do not match the W8 manifest")
    OUT.mkdir(exist_ok=True)
    outputs = {}
    matrices = 0

    def save(name, x):
        shape = (64, 1536) if name == "bridge" else (1024, 768)
        if x.dtype != torch.float16 or tuple(x.shape) != shape or not torch.isfinite(x).all():
            raise ValueError(f"Bad {name} output")
        path = OUT / f"{name}.bin"
        values = x.contiguous().numpy().astype("<f2", copy=False)
        values.tofile(path)
        if not np.array_equal(np.fromfile(path, "<f2"), values.ravel()):
            raise ValueError(f"Readback mismatch for {path}")
        outputs[name] = dict(shape=list(shape), bytes=path.stat().st_size, sha256=digest(path),
                             min=float(values.min()), max=float(values.max()),
                             rms=float(np.sqrt(np.mean(np.square(values.astype("f8"))))))
        print(name, outputs[name]["sha256"], flush=True)

    with WEIGHTS.open("rb") as stream:
        if stream.read(64) != struct.pack("<8s4I40x", b"KPVIT8V1", 51, 768, 1024, 12):
            raise ValueError("Unexpected W8 header")

        def params(*shape):
            data = np.fromfile(stream, "<f4", int(np.prod(shape))).reshape(shape)
            return torch.from_numpy(data).half()

        def linear(x, n):
            nonlocal matrices
            rows, k = x.shape
            info = manifest["matrices"][matrices]
            if x.dtype != torch.float16 or (k, n, stream.tell()) != (
                    info["k"], info["n"], info["weight_offset"]):
                raise ValueError(f"Input or weight layout mismatch at {info['name']}")
            matrices += 1
            # SDOT storage: [output/8, input/4, output%8, input%4].
            packed = np.fromfile(stream, "i1", k*n).reshape(n//8, k//4, 8, 4)
            weight = torch.from_numpy(packed.transpose(1, 3, 0, 2).reshape(k, n)).float()
            scale, bias = params(2, n).float()
            x = x.float()
            step = (x.abs().amax(-1, keepdim=True) / 127).clamp_min_(1e-8)
            code = (x * step.reciprocal()).round().clamp_(-127, 127)
            # Each 1024-term integer dot product and every partial sum fits
            # exactly in FP32. Accumulate across chunks in INT32 before scaling.
            dot = torch.zeros((rows, n), dtype=torch.int32)
            for start in range(0, k, 1024):
                dot += (code[:, start:start+1024] @ weight[start:start+1024]).int()
            return (dot.float() * step * scale + bias).half()

        image = torch.from_numpy(np.fromfile(PIXELS, "<f4")).reshape(1, 3, 512, 512).half()
        patches = F.unfold(image.float(), 16, stride=16).squeeze(0).T.contiguous().half()
        x = (linear(patches, 768).float() + params(1024, 768).float()).half()
        save("patch", x)
        for i in range(12):
            ln1, ln2 = params(2, 2, 768)
            qkv = linear(layer_norm(x, ln1), 2304)
            q, k, v = qkv.float().reshape(1024, 3, 12, 64).permute(1, 2, 0, 3)
            prob = ((q @ k.transpose(1, 2)) * 0.125).softmax(-1)
            context = (prob @ v).transpose(0, 1).reshape(1024, 768).half()
            x = (x.float() + linear(context, 768).float()).half()
            mid = linear(layer_norm(x, ln2), 3072)
            hidden = F.gelu(mid.float(), approximate="tanh").half()
            x = (x.float() + linear(hidden, 768).float()).half()
            save(f"b{i:02d}", x)
        x = layer_norm(x, params(2, 768))
        merged = x.reshape(8, 4, 8, 4, 768).transpose(1, 2).reshape(64, 12288)
        x = layer_norm(merged, params(2, 12288))
        x = F.gelu(linear(x, 1536).float(), approximate="none").half()
        x = linear(x, 1536)
        if matrices != 51 or stream.read(1):
            raise ValueError("Unexpected projection count or trailing weights")
        save("bridge", x)

    # Existing results are used solely for a post-inference sanity comparison.
    comparisons = {}
    for path in (VISION / "vit8_reference.bin", FULL / "visual.bin"):
        if path.is_file():
            comparisons[path.name] = compare(x.numpy(), np.fromfile(path, "<f2"))
    summary = dict(inputs=hashes, matrices=matrices, dtype="<f2", torch=torch.__version__,
                   outputs=outputs, bridge_vs_existing=comparisons)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2))


def compare_folder(folder):
    summary = json.loads((OUT / "summary.json").read_text())
    results = {}
    for name, meta in summary["outputs"].items():
        ref = OUT / f"{name}.bin"
        actual = folder / ref.name
        if digest(ref) != meta["sha256"]:
            raise ValueError(f"Reference changed: {ref}")
        if actual.is_file():
            results[name] = compare(np.fromfile(actual, "<f2"), np.fromfile(ref, "<f2"))
    if not results:
        raise ValueError(f"No matching stage dumps in {folder}")
    print(json.dumps(dict(compared=results, missing=sorted(set(summary["outputs"]) - set(results))),
                     indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Compare available same-named stage dumps only")
    args = parser.parse_args()
    if args.compare is None:
        torch.set_num_threads(4)
        reference()
    else:
        compare_folder(args.compare)
