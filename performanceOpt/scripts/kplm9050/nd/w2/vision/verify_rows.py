"""Check SDOT accumulators against the original unpacked weights for 3 rows/layer."""
import argparse
import json
from pathlib import Path
import numpy as np
from quant_vit import DIR, SOURCE, digest, layout


def verify(trace,features,timed):
    weights=np.memmap(SOURCE,dtype="<f4",mode="r")
    off, rows, codes, dots = 0,0,0,0
    with trace.open("rb") as f:
        for name,k,n in layout():
            if not k:
                off+=n
                continue
            w=weights[off:off+k*n].reshape(k,n)
            bias=weights[off+k*n:off+k*n+n]
            off+=k*n+n
            scale=np.maximum(np.max(np.abs(w),axis=0)/np.float32(127),np.float32(1e-8))
            q=np.rint(w/scale).clip(-127,127).astype("i1")
            for s in range(3):
                x=np.fromfile(f,"<f4",k)
                step=np.fromfile(f,"<f4",1)[0]
                a=np.fromfile(f,"i1",k)
                d=np.fromfile(f,"<i4",n)
                y=np.fromfile(f,"<f4",n)
                desired=max(np.abs(x).max()/np.float32(127),np.float32(1e-8))
                target=np.rint(x*(np.float32(1)/desired)).clip(-127,127)
                if step!=desired or not np.array_equal(a,target):
                    raise ValueError(f"{name} row sample {s}: A8 quantization mismatch")
                # Compute directly against the original [K,N] order, never reading vit8.bin.
                exact=np.einsum("i,ij->j",a,q,dtype=np.int32)
                if not np.array_equal(d,exact):
                    raise ValueError(f"{name} row sample {s}: INT32 SDOT mismatch")
                # NEON uses one FP32 multiply followed by a fused multiply-add.
                expected=((exact.astype("f4")*step).astype("f8")*scale+bias).astype("f4")
                if not np.array_equal(y,expected):
                    raise ValueError(f"{name} row sample {s}: dequantization mismatch")
                rows+=1
                codes+=k
                dots+=n
        if f.read(1) or off!=len(weights) or rows!=153:
            raise ValueError("Invalid number of projection rows")
    if features.stat().st_size!=196608 or features.read_bytes()!=timed.read_bytes():
        raise ValueError("Audited and timed features disagree")
    result=dict(matrices=rows//3,rows=rows,activation_codes=codes,exact_int32_dots=dots,
                exact_fp32_projection_elements=dots,identical_timed_features=True,
                trace_sha256=digest(trace),features_sha256=digest(features))
    (trace.parent/(trace.stem+"_check.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path,nargs="?",default=DIR/"vit8_rows.bin")
    parser.add_argument("features",type=Path,nargs="?",default=DIR/"vit8_audit_features.bin")
    parser.add_argument("timed",type=Path,nargs="?",default=DIR/"vit8_phone.bin")
    args=parser.parse_args()
    verify(args.trace,args.features,args.timed)
