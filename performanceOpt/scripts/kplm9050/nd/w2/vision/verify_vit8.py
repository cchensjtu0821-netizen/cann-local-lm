"""Recompute from raw pixels and original FP32 matrices, then compare features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from quant_vit import DIR, FULL, PIXELS, SOURCE, WEIGHTS, digest


@torch.inference_mode()
def reference():
    # No deployment pack, precomputed features or CPU kernel outputs are read here.
    source = torch.from_numpy(np.memmap(SOURCE, dtype="<f4", mode="c"))
    offset = 0
    matrices = 0

    def take(n):
        nonlocal offset
        offset += n
        return source[offset-n:offset]

    def linear(x, n):
        nonlocal matrices
        matrices += 1
        k = x.shape[-1]
        w = take(k*n).reshape(k,n)
        bias = take(n)
        step = (x.abs().amax(-1,keepdim=True)/127).clamp_min_(1e-8)
        scale = (w.abs().amax(0)/127).clamp_min_(1e-8)
        a8 = (x*step.reciprocal()).round().clamp_(-127,127)
        b8 = (w/scale).round().clamp_(-127,127)
        # Every intermediate integer in an FP32 matmul of this width is
        # represented exactly (1024 * 127^2 < 2^24). Sum chunks in int32.
        dots = torch.zeros((len(x),n),dtype=torch.int32)
        for j in range(0,k,1024):
            dots += (a8[:,j:j+1024] @ b8[j:j+1024]).int()
        return dots.float()*step*scale+bias

    def norm(x, params):
        # Mirror the double-precision sums and FP32 application in vit8.c.
        mean = x.double().mean(-1,keepdim=True)
        var = (x.double()-mean).square().mean(-1,keepdim=True)
        return (x-mean.float())*(var+1e-6).rsqrt().float()*params[0]+params[1]

    img = torch.from_numpy(np.fromfile(PIXELS,"<f4")).view(1,3,512,512)
    patches = F.unfold(img,16,stride=16).squeeze(0).T.contiguous()
    x = linear(patches,768)+take(1024*768).view(1024,768)
    for _ in range(12):
        ln1,ln2 = take(4*768).view(2,2,768)
        q,k,v = linear(norm(x,ln1),2304).view(1024,3,12,64).permute(1,2,0,3)
        p = ((q@k.transpose(1,2))*0.125).softmax(-1)
        x += linear((p@v).transpose(0,1).reshape(1024,768),768)
        hidden = F.gelu(linear(norm(x,ln2),3072),approximate="tanh")
        x += linear(hidden,768)
    x = norm(x,take(2*768).view(2,768))
    x = x.reshape(8,4,8,4,768).transpose(1,2).reshape(64,12288)
    x = norm(x,take(2*12288).view(2,12288))
    features = linear(F.gelu(linear(x,1536)),1536)
    if matrices != 51 or offset != len(source) or not torch.isfinite(features).all():
        raise ValueError("ViT reference did not finish cleanly")
    return features.half().numpy()


def compare(x, y):
    x,y = x.astype("f8").ravel(),y.astype("f8").ravel()
    if len(x)!=98304 or len(y)!=98304 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid visual features")
    err = x-y
    return dict(cosine=float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y))),
                relative_l2=float(np.linalg.norm(err)/np.linalg.norm(y)),
                max_abs=float(np.abs(err).max()),rmse=float(np.sqrt(np.mean(err*err))),
                different=int(np.count_nonzero(err)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features",type=Path,nargs="?",default=DIR/"vit8_mac.bin")
    args = parser.parse_args()
    meta = json.loads((DIR/"vit8_weights.json").read_text())
    for path in (SOURCE,PIXELS,WEIGHTS):
        if digest(path)!=meta["sha256"][path.name]:
            raise ValueError(f"Source changed: {path}")
    torch.set_num_threads(4)
    ref = reference()
    ref.tofile(DIR/"vit8_reference.bin")
    got = np.fromfile(args.features,"<f2")
    result = dict(shape=[64,1536], file=args.features.name, sha256=digest(args.features),
                  w8a8_reference=compare(got,ref),
                  fp32_model=compare(got,np.fromfile(FULL/"visual.bin","<f2")))
    print(json.dumps(result,indent=2))
    if result["w8a8_reference"]["cosine"]<0.999 or result["fp32_model"]["cosine"]<0.99:
        raise ValueError("Unexpected visual feature mismatch")
    (DIR/(args.features.stem+"_check.json")).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
