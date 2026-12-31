"""CPU reference for signed W2A8. Run ref.py, then ref.py --compare DEVICE_DIR.

Files use the naming convention text_0.bin, ..., image_2.bin, text_kv.bin,
image_kv.bin. The KV dump follows run.c (DUMP_KV). Only compare populated
positions and only while both runs consumed identical token prefixes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REF = HERE / "ref"
MODES = ("text", "image")
PROMPT = [123, 321, 1024, 765, 4335, 234, 8237]
KV_SHAPE = (28, 12, 256, 128)
VOCAB = 84480
DIMS = [(3072, 1536), (1536, 1536), (10240, 1536), (1536, 5120)]
# Two's complement via sign extension, lowest two bits first.
LUT = np.array([[((b << (6-2*j)) & 255) for j in range(4)]
                for b in range(256)], dtype='u1').view('i1') >> 6


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_weights():
    scales = np.fromfile(HERE/"scales.bin", "<f2")
    if not (np.isfinite(scales).all() and scales.min() > 0):
        raise ValueError("Invalid FP16 group scales")
    cursor = 0
    matrices = []
    for fname, shapes in [("banks.i2", DIMS*28), ("head.i2", [(VOCAB,1536)])]:
        data = np.memmap(HERE/fname, mode="r", dtype='u1')
        pos = 0
        for rows,k in shapes:
            tile = 512 if rows == 10240 else 384
            g = k//128
            raw = data[pos:pos+rows*k//4].reshape(-1,g,4,tile,8)
            s = scales[cursor:cursor+rows*g].reshape(-1,g,tile)
            matrices.append((raw, s))
            pos += rows*k//4
            cursor += rows*g
        if pos != len(data):
            raise ValueError(fname)
    if cursor != len(scales):
        raise ValueError("scales.bin")
    return matrices


def verify_codes(state, matrices):
    """Check each unpacked row against the original FP16 tensor and stored scale."""
    sources = (("self_attn.q","self_attn.k","self_attn.v"), ("self_attn.o",),
               ("mlp.gate","mlp.up"), ("mlp.down",))
    count = 0
    for idx,(raw,s) in enumerate(matrices):
        layer,proj = divmod(idx,4)
        if layer == 28:
            weight = state["lm_head.weight"]
        else:
            weight = torch.cat([state[f"model.layers.{layer}.{k}_proj.weight"]
                                for k in sources[proj]])
        tile = raw.shape[-2]
        for off in range(0,len(raw),8):
            q = LUT[raw[off:off+8].transpose(0,3,1,2,4)].reshape(-1,s.shape[1],128)
            scale = torch.from_numpy(s[off:off+8].transpose(0,2,1).reshape(-1,s.shape[1],1))
            src = weight[off*tile:(off+8)*tile].reshape(q.shape).float()
            expected = (src/scale.float()).round_().clamp_(-2,1).to(torch.int8)
            if not torch.equal(expected,torch.from_numpy(q)):
                raise ValueError(f"INT2 mismatch, matrix {idx}, tile {off}")
            count += expected.numel()
    return count


def linear(x, matrix):
    raw,s = matrix
    _,g,_,tile,_ = raw.shape
    step = x.float().abs().amax(-1,keepdim=True).clamp_min(1.27e-6)/127
    a = (x.float()/step).round().clamp(-127,127).reshape(len(x),g,128).transpose(0,1)
    chunks = []
    for start in range(0,len(raw),8):
        # Decode directly to [group, output row, 128] in bounded chunks.
        p = raw[start:start+8].transpose(1,0,3,2,4).copy()
        w = torch.from_numpy(LUT[p].reshape(g,-1,128)).float()
        scale = torch.from_numpy(s[start:start+8].transpose(1,0,2).reshape(g,-1)).float()
        # Products and intermediate sums are exact integers in FP32:
        # 128 * 127 * 2 = 32512. Keep the device's group accumulation order.
        z = torch.bmm(a,w.transpose(1,2)) * scale[:,None,:]
        y = z[0].clone()
        for part in z[1:]:
            y.add_(part)
        chunks.append((y*step).half())
    return torch.cat(chunks,dim=-1)


def norm(x):
    f = x.float()
    return (f / (f.square().mean(-1,keepdim=True)+1e-6).sqrt()).half()


def attention(qkv, cache, base):
    n = len(qkv)
    stop = base+n
    pos = torch.arange(base,stop)
    theta = pos[:,None] * 1e6**(-torch.arange(64,dtype=torch.float64)/64)
    c,s = theta.cos().half(),theta.sin().half()

    def rope(x):
        l,r = norm(x).chunk(2,-1)
        return torch.cat((l*c-r*s, r*c+l*s),-1)

    q,k,v = qkv.reshape(n,24,128).transpose(0,1).split((12,6,6))
    cache[:6,base:stop] = rope(k)
    cache[6:,base:stop] = v
    k,v = cache[:,:stop].repeat_interleave(2,0).chunk(2)
    q = rope(q) * torch.tensor(128**-0.5,dtype=torch.float16)
    score = q.float() @ k.float().transpose(1,2)
    p = score.masked_fill(torch.arange(stop) > pos[:,None],-torch.inf).softmax(-1).half()
    return (p.float() @ v.float()).half().transpose(0,1).reshape(n,1536)


@torch.inference_mode()
def generate():
    REF.mkdir(exist_ok=True)
    ckpt = HERE.parents[3]/"v84480/random_fp16.pth"
    vis = HERE.parents[2]/"results/vit_phone.bin"
    state = torch.load(ckpt,mmap=True,map_location="cpu",weights_only=True)
    if any(not (v==1).all() for key,v in state.items() if 'norm' in key):
        raise ValueError("This reference requires unit RMSNorm gains")
    emb = state["model.embed_tokens.weight"]
    vision = torch.from_numpy(np.fromfile(vis,'<f2').reshape(64,1536))
    inputs = [emb[PROMPT],torch.cat([vision,emb[PROMPT]])]
    kv = [torch.zeros(KV_SHAPE,dtype=torch.float16) for _ in MODES]
    base = [0,0]
    matrices = load_weights()
    summary = {m:dict(prompt=len(x),steps=[]) for m,x in zip(MODES,inputs)}
    summary["verified_codes"] = verify_codes(state,matrices)
    summary["sha256"] = {p.name:sha(p) for p in (ckpt,vis,HERE/"banks.i2",HERE/"head.i2",HERE/"scales.bin")}
    for j in range(3):
        sizes = [len(x) for x in inputs]
        x = torch.cat(inputs)
        for i in range(28):
            qkv,out,gu,down = matrices[4*i:4*i+4]
            projected = linear(norm(x),qkv).split(sizes)
            ctx = torch.cat([attention(z,k[i],b) for z,k,b in zip(projected,kv,base)])
            x = x + linear(ctx,out)
            gate,up = linear(norm(x),gu).chunk(2,-1)
            silu = (gate.float() / (1+torch.exp(-gate.float()))).half()
            x = x + linear(silu*up,down)
        logits = linear(norm(torch.stack([u[-1] for u in x.split(sizes)])),matrices[-1])
        if not logits.isfinite().all():
            raise ValueError("Non-finite logits")
        inputs = []
        for idx,(mode,row) in enumerate(zip(MODES,logits)):
            row.numpy().tofile(REF/f"{mode}_{j}.bin")
            ids = row.argsort(descending=True,stable=True)[:3]
            token = row.argmax().item()
            inputs.append(emb[token:token+1])
            base[idx] += sizes[idx]
            record = dict(token=token,top3=ids.tolist(),scores=row[ids].tolist())
            print(mode,j,record,flush=True)
            summary[mode]['steps'].append(record)
    for mode,k,n in zip(MODES,kv,base):
        if not k.isfinite().all():
            raise ValueError("Non-finite KV")
        k.numpy().tofile(REF/f"{mode}_kv.bin")
        summary[mode]["valid_kv"] = n
    (REF/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def metrics(a,b):
    if not np.isfinite(b).all():
        raise ValueError("Non-finite device result")
    x,y = a.astype('d').ravel(),b.astype('d').ravel()
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return dict(cosine=float((x@y)/denom) if denom else None,
                max_abs=float(abs(x-y).max()),rmse=float(np.sqrt(np.mean((x-y)**2))),
                matches=int(np.count_nonzero(x==y)),values=x.size)


def compare(folder,device_steps):
    summary = json.loads((REF/"summary.json").read_text())
    report = {}
    for mode in MODES:
        n = summary[mode]['prompt']
        rows = []
        for j in range(3):
            name = f"{mode}_{j}.bin"
            if not (folder/name).exists():
                break
            a,b = [np.fromfile(p/name,'<f2').reshape(VOCAB) for p in (REF,folder)]
            rows.append(dict(step=j,cpu=int(a.argmax()),device=int(b.argmax()),**metrics(a,b)))
            if a.argmax()!=b.argmax():
                break
            n = min(n+1,summary[mode]["valid_kv"])
        if not rows:
            continue
        report[mode] = dict(logits=rows)
        name = f"{mode}_kv.bin"
        if (folder/name).exists():
            n = min(n,summary[mode]["prompt"]+device_steps)
            a,b = [np.fromfile(p/name,'<f2').reshape(KV_SHAPE)[:,:,:n] for p in (REF,folder)]
            report[mode]['kv'] = dict(positions=n,**metrics(a,b),
                per_layer=[metrics(x,y) for x,y in zip(a,b)])
    if not report:
        raise ValueError(f"Expected text_0.bin or image_0.bin in {folder}")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--device-steps",type=int,default=2,help="STEPS used for device KV dump (default 2)")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.compare:
        compare(args.compare,args.device_steps)
    else:
        generate()
