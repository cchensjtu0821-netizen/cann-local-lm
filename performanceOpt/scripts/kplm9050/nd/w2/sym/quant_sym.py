"""Independent FP16 -> symmetric 4-level UINT2 for the 28-layer ND runner.

Run with Python 3.12, torch, numpy. No W4 files are read. Only the linear
weights are exported. The existing runtime owns dynamic per-token A8, FP16
embedding lookup and all other non-linear operations.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[4]
DIMS = dict(qkv=(3072,1536), out=(1536,1536), gu=(10240,1536),
            down=(1536,5120), head=(84480,1536))
GROUP = 128
STEPS = 8


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint():
    path = ROOT / "v84480/random_fp16.pth"
    meta = json.loads(path.with_name("manifest.json").read_text())
    check(meta["sha256"] == digest(path), "FP16 checkpoint hash")
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    original = torch.load(ROOT / "legacy_151936/random_fp16.pth", mmap=True,
                          weights_only=True, map_location="cpu")
    tied = ("lm_head.weight", "model.embed_tokens.weight")
    check(state[tied[0]].data_ptr() == state[tied[1]].data_ptr(), "tied embedding")
    check(state.keys() == original.keys() and len(state) == 311, "source keys")
    for key, w in state.items():
        source = original[key][:84480] if key in tied else original[key]
        check(w.dtype == torch.float16 and torch.equal(w, source), key)
    print("FP16 SHA256 verified, 311 tensors match original after crop", flush=True)
    return state, meta


def projections(i):
    if i == 28:
        return {"head": ["lm_head.weight"]}
    def names(path, keys):
        return [f"model.layers.{i}.{path}.{j}_proj.weight" for j in keys]
    return dict(qkv=names("self_attn", "qkv"), out=names("self_attn", "o"),
                gu=names("mlp", ["gate","up"]), down=names("mlp", ["down"]))


def levels(x, scale):
    """Choose u by ties-to-even, then return the signed odd value 2*u-3."""
    return (x / scale).add_(3).mul_(0.5).round_().clamp_(0,3).mul_(2).sub_(3)


def quantize(x):
    """Half-RMS initialization, alternating nearest codes and least-squares scales."""
    s = x.square().mean(-1, keepdim=True).sqrt().mul_(0.5).clamp_min_(1e-6)
    for _ in range(STEPS):
        q = levels(x, s)
        s = ((q*x).sum(-1, keepdim=True) /
             q.square().sum(-1, keepdim=True).clamp_min_(1)).clamp_min_(1e-6)
    s = s.half()
    q = levels(x, s.float()).to(torch.int8)
    return q.numpy(), s.squeeze(-1).numpy()


def encode(q, s, tile):
    rows, groups, _ = q.shape
    p = ((q + 3).view("u1") >> 1).reshape(rows, groups, 32, 4)
    b = p[...,0] | p[...,1]<<2 | p[...,2]<<4 | p[...,3]<<6
    b = b.reshape(-1, tile, groups, 4, 8).transpose(0,2,3,1,4)
    scale = s.reshape(-1, tile, groups).transpose(0,2,1)
    return b.tobytes(), scale.astype("<f2", copy=False).tobytes()


def decode(raw, scales, rows, k, tile):
    # Restore the logical output row before expanding little-endian lanes.
    blocks, groups = rows//tile, k//128
    p = np.frombuffer(raw, "u1").reshape(blocks, groups, 4, tile, 8)
    p = p.transpose(0,3,1,2,4).reshape(rows, groups, 32)
    q = np.empty((rows, groups, 128), "i1")
    lut = np.array([-3,-1,1,3], dtype="i1")
    for j in range(4):
        q[...,j::4] = lut[(p >> (2*j)) & 3]
    s = np.frombuffer(scales, "<f2").reshape(blocks, groups, tile)
    return q, s.transpose(0,2,1).reshape(rows, groups)


def stats(records):
    count = sum(r["weights"] for r in records)
    xx, yy, xy, ee = (sum(r[key] for r in records)
                      for key in ("fp16_sq","w2_sq","dot","error_sq"))
    return dict(weights=count, groups=count//128, fp16_sq=xx, w2_sq=yy, dot=xy,
                fp16_mean=math.fsum(r["fp16_mean"]*r["weights"] for r in records)/count,
                w2_mean=math.fsum(r["w2_mean"]*r["weights"] for r in records)/count,
                error_sq=ee, rmse=math.sqrt(ee/count), relative_l2=math.sqrt(ee/xx),
                cosine=xy/math.sqrt(xx*yy), max_abs=max(r["max_abs"] for r in records),
                histogram=[sum(r["histogram"][j] for r in records) for j in range(4)],
                scale_min=min(r["scale_min"] for r in records),
                scale_max=max(r["scale_max"] for r in records))


def export(state, layer, key, names, weights, scales):
    n, k = DIMS[key]
    tile = 384 if n % 384 == 0 else 512
    w0, s0 = weights.tell(), scales.tell()
    chunks = []
    row = 0
    for name in names:
        w = state[name]
        check(w.shape[0] % tile == 0 and w.shape[1] == k, name)
        for part in w.split(tile * max(1, 2400000 // (tile*k))):
            rows = len(part)
            x = part.float().reshape(rows,-1,128)
            q,s = quantize(x)
            raw, scale = encode(q,s,tile)
            wi,si = weights.tell(),scales.tell()
            weights.write(raw)
            scales.write(scale)
            weights.seek(wi)
            scales.seek(si)
            z,t = decode(weights.read(rows*k//4), scales.read(rows*k//64), rows,k,tile)
            check(np.array_equal(z,q) and np.array_equal(t,s), f"round trip {name} {row}")
            check(np.isfinite(t).all() and t.min()>0, f"scales {name}")
            # Recompute the nearest code from serialized FP16 scales independently.
            a = x.numpy()
            f = t.astype("f4")[...,None]
            check(np.array_equal(2*np.rint((a/f + 3)/2).clip(0,3)-3, z), f"nearest code {name}")
            y = z*f
            e = a-y
            def dot(u,v):
                return float((u*v).sum(dtype=np.float64))
            chunks.append(dict(weights=a.size, fp16_mean=float(a.mean(dtype="f8")),
                               w2_mean=float(y.mean(dtype="f8")), fp16_sq=dot(a,a), w2_sq=dot(y,y),
                               dot=dot(a,y), error_sq=dot(e,e),max_abs=float(abs(e).max()),
                               histogram=[int(np.count_nonzero(z==j)) for j in (-3,-1,1,3)],
                               scale_min=float(t.min()),scale_max=float(t.max())))
            row += rows
    check(row == n and weights.tell()-w0 == n*k//4 and scales.tell()-s0 == n*k//64, key)
    return dict(layer=layer,key=key,sources=names,shape=[n,k],tile=tile,
                weight_file=Path(weights.name).name.removesuffix(".part"),
                weight_offset_bytes=w0,scale_offset_bytes=s0,**stats(chunks))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    state, meta = checkpoint()
    files = ["banks.i2","head.i2","scales.bin"]
    pending = [OUT / (name+".part") for name in files]
    matrices, layers = [], []
    with pending[0].open("w+b") as bank, pending[1].open("w+b") as head, pending[2].open("w+b") as scales:
        for i in range(29):
            records = [export(state, i, key, names, bank if i<28 else head, scales)
                       for key,names in projections(i).items()]
            matrices.extend(records)
            result = stats(records)
            layers.append(dict(layer=i if i<28 else "head", **result))
            print(f"{i:02}  verified={result['weights']}  cosine={result['cosine']:.7f}  rmse={result['rmse']:.7f}", flush=True)
    total = stats(matrices)
    check([p.stat().st_size for p in pending] == [214695936,32440320,total["weights"]//64], "lengths")
    check(sum(total["histogram"]) == total["weights"], "histogram")
    report = dict(source="v84480/random_fp16.pth", source_manifest=meta,
                  source_tensors_compared_to_original=311,group_size=128,
                  method=f"FP32 RMS/2 init + {STEPS} alternating LS steps, FP16 scale then round to nearest even",
                  zero_point=1.5, histogram_order=[-3,-1,1,3],
                  dequantization="(2*u - 3)*scale, u=0..3, no XOR; scale is stored directly",
                  activation="unchanged per-token dynamic signed INT8, absmax/127",
                  weights_layout="[N/T,K/128,4,T,8] unsigned 2-bit code u, first K in low 2 bits",
                  scales_layout="[N/T,K/128,T] little-endian FP16, per layer qkv out gu down, then head",
                  verification="all serialized codes and scales round-trip and nearest-code checks passed",
                  overall=total, layers=layers, matrices=matrices,
                  files={name:dict(bytes=p.stat().st_size,sha256=digest(p)) for name,p in zip(files,pending)})
    for name,p in zip(files,pending):
        p.replace(OUT/name)
    tmp = OUT / "quant_summary.json.part"
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(OUT / "quant_summary.json")
    print(json.dumps([total,report["files"]]),flush=True)


if __name__ == "__main__":
    main()
