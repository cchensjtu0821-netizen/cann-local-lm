"""Pack the 51 FP32 ViT and bridge matrices as symmetric per-output W8."""
from pathlib import Path
import hashlib
import json
import struct
import numpy as np

DIR = Path(__file__).resolve().parent
FULL = DIR.parents[3]
SOURCE = FULL / "vit.f32"
PIXELS = FULL / "pixels.f32"
WEIGHTS = DIR / "vit8.bin"
HEADER = struct.pack("<8s4I40x", b"KPVIT8V1", 51, 768, 1024, 12)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def layout():
    # The source is full/export_vision.py's [K,N] layout, followed by bias.
    yield "patch", 768, 768
    yield "position", 0, 1024*768
    for i in range(12):
        yield f"block{i}.norms", 0, 4*768
        yield f"block{i}.qkv", 768, 2304
        yield f"block{i}.out", 768, 768
        yield f"block{i}.fc1", 768, 3072
        yield f"block{i}.fc2", 3072, 768
    yield "post_norm", 0, 2*768
    yield "bridge.norm", 0, 2*12288
    yield "bridge.fc1", 12288, 1536
    yield "bridge.fc2", 1536, 1536


def quantize():
    if SOURCE.stat().st_size != 430777344 or PIXELS.stat().st_size != 3145728:
        raise ValueError("Unexpected ViT or input size")
    src = np.memmap(SOURCE, dtype="<f4", mode="r")
    if not np.isfinite(src).all() or not np.isfinite(np.fromfile(PIXELS,"<f4")).all():
        raise ValueError("Non-finite source data")
    pos, count, records = 0, 0, []
    tmp = WEIGHTS.with_suffix(".bin.part")
    with tmp.open("wb") as out:
        out.write(HEADER)
        for name,k,n in layout():
            if k:
                w = src[pos:pos+k*n].reshape(k,n)
                pos += k*n
                scale = np.maximum(np.max(np.abs(w),axis=0)/np.float32(127), np.float32(1e-8))
                q = (w/scale).round().clip(-127,127).astype("i1")
                # Each 32 bytes give two SDOT vectors for 8 channels x 4 inputs.
                offset = out.tell()
                packed = np.ascontiguousarray(q.reshape(k//4,4,n//8,8).transpose(2,0,3,1))
                packed.tofile(out)
                scale.astype("<f4",copy=False).tofile(out)
                err = q.astype("f4")*scale - w
                records.append(dict(name=name, k=k, n=n, weight_offset=offset,
                                    relative_l2=float(np.sqrt((err*err).sum(dtype="f8")/(w*w).sum(dtype="f8")))))
                count += k*n
            src[pos:pos+n].tofile(out)
            pos += n
    if (len(records), pos, count, tmp.stat().st_size) != (51, len(src), 106758144, 110850112):
        raise ValueError("Unexpected matrix count or packed layout")
    # Read back from the file. Verify all codes and scales, not just a sample.
    pos = 0
    with tmp.open("rb") as f:
        if f.read(64) != HEADER:
            raise ValueError("Bad header")
        for name,k,n in layout():
            if k:
                w = src[pos:pos+k*n].reshape(k,n)
                pos += k*n
                p = np.fromfile(f,"i1",k*n).reshape(n//8,k//4,8,4)
                code = p.transpose(1,3,0,2).reshape(k,n)
                scale = np.fromfile(f,"<f4",n)
                expected = np.maximum(np.max(np.abs(w),axis=0)/np.float32(127), np.float32(1e-8))
                if not np.array_equal(expected,scale) or not np.array_equal(code,np.rint(w/scale).clip(-127,127)):
                    raise ValueError(f"Bad W8 data in {name}")
            if not np.array_equal(np.fromfile(f,"<f4",n),src[pos:pos+n]):
                raise ValueError(f"Bad FP32 vector in {name}")
            pos += n
        if f.read(1):
            raise ValueError("Extra bytes")
    tmp.replace(WEIGHTS)
    meta = dict(weight_matrices=len(records), weight_codes=count, packed_bytes=WEIGHTS.stat().st_size,
                sha256={p.name:digest(p) for p in (SOURCE, PIXELS, WEIGHTS)}, matrices=records)
    (DIR/"vit8_weights.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"PASS W8 {count} codes across {len(records)} matrices, {WEIGHTS.stat().st_size} bytes")


if __name__ == "__main__":
    quantize()
