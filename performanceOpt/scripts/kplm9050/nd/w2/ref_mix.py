"""Mixed W2A8 transformer, W4A8 lm_head. Without --vision, run text only.
Use --symmetric for odd signed levels. Supply --vision vision/vit8_phone.bin
for both prompts. Alternate vision fixtures are isolated by content hash.

Files use the naming convention text_0.bin, ..., image_2.bin, text_kv.bin,
image_kv.bin. The KV dump follows run.c (DUMP_KV). Only compare populated
positions and only while both runs consumed identical token prefixes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from layout import weights
PROMPT = [123, 321, 1024, 765, 4335, 234, 8237]
KV_SHAPE = (28, 12, 256, 128)
VOCAB = 84480
DIMS = [(3072, 1536), (1536, 1536), (10240, 1536), (1536, 5120)]
# Two's complement via sign extension, lowest two bits first.
SIGNED = np.array([[((b << (6-2*j)) & 255) for j in range(4)]
                for b in range(256)], dtype='u1').view('i1') >> 6


ODD = np.array([[2*((b >> (2*j)) & 3)-3 for j in range(4)]
                for b in range(256)],dtype="i1")
HEAD = np.array([[(b << 4) & 255, b] for b in range(256)],dtype="u1").view("i1") >> 4


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_weights(folder,symmetric):
    # Ignore the W2 head and its entire scale suffix.
    count = sum(n*k//128 for n,k in DIMS)*28
    scales = np.fromfile(folder/"scales.bin","<f2",count=count)
    data = np.memmap(folder/"banks.i2",mode="r",dtype="u1")
    if len(scales) != count or len(data) != count*32:
        raise ValueError("Invalid W2 bank or scale length")
    if not (np.isfinite(scales).all() and scales.min() > 0):
        raise ValueError("Invalid FP16 group scales")
    cursor = 0
    matrices = []
    for rows,k in DIMS*28:
        tile = 512 if rows == 10240 else 384
        g = k//128
        end = cursor+rows*g
        raw = data[cursor*32:end*32].reshape(-1,g,4,tile,8)
        s = scales[cursor:end].reshape(-1,g,tile)
        matrices.append((raw,s,ODD if symmetric else SIGNED))
        cursor = end
    raw,s = weights(28,"head")
    if not (np.isfinite(s).all() and s.min() > 0):
        raise ValueError("Invalid W4 head scales")
    hashes = {"banks.i2":sha(folder/"banks.i2"),
              "W2_scale_prefix":hashlib.sha256(scales).hexdigest(),
              "W4_head.i4":hashlib.sha256(raw).hexdigest(),
              "W4_head.f16":hashlib.sha256(s).hexdigest()}
    matrices.append((raw.view("u1").reshape(-1,12,4,384,16),s.reshape(-1,12,384),HEAD))
    return matrices,hashes


def verify_codes(state, matrices):
    """Check each unpacked row against the original FP16 tensor and stored scale."""
    sources = (("self_attn.q","self_attn.k","self_attn.v"), ("self_attn.o",),
               ("mlp.gate","mlp.up"), ("mlp.down",))
    count = 0
    for idx,(raw,s,lut) in enumerate(matrices):
        layer,proj = divmod(idx,4)
        if layer == 28:
            weight = state["lm_head.weight"]
        else:
            weight = torch.cat([state[f"model.layers.{layer}.{k}_proj.weight"]
                                for k in sources[proj]])
        tile = raw.shape[-2]
        for off in range(0,len(raw),8):
            q = lut[raw[off:off+8].transpose(0,3,1,2,4)].reshape(-1,s.shape[1],128)
            scale = torch.from_numpy(s[off:off+8].transpose(0,2,1).reshape(-1,s.shape[1],1))
            src = weight[off*tile:(off+8)*tile].reshape(q.shape).float()
            ratio = src/scale.float()
            if lut is ODD:
                expected = (((ratio+3)/2).round().clamp(0,3)*2-3).to(torch.int8)
            elif lut is HEAD:
                expected = ratio.round().clamp(-8,7).to(torch.int8)
            else:
                expected = ratio.round().clamp(-2,1).to(torch.int8)
            if not torch.equal(expected,torch.from_numpy(q)):
                raise ValueError(f"Weight mismatch, matrix {idx}, tile {off}")
            count += expected.numel()
    return count


def linear(x, matrix):
    raw,s,lut = matrix
    _,g,_,tile,_ = raw.shape
    step = x.float().abs().amax(-1,keepdim=True).clamp_min(1.27e-6)/127
    a = (x.float()/step).round().clamp(-127,127).reshape(len(x),g,128).transpose(0,1)
    chunks = []
    for start in range(0,len(raw),8):
        # Decode directly to [group, output row, 128] in bounded chunks.
        p = raw[start:start+8].transpose(1,0,3,2,4).copy()
        w = torch.from_numpy(lut[p].reshape(g,-1,128)).float()
        scale = torch.from_numpy(s[start:start+8].transpose(1,0,2).reshape(g,-1)).float()
        # Products and intermediate sums are exact integers in FP32:
        # 128 * 127 * 8 = 130048. Keep the device's group accumulation order.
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
def generate(symmetric,vis,REF):
    REF.mkdir(exist_ok=True,parents=True)
    ckpt = HERE.parents[3]/"v84480/random_fp16.pth"
    folder = HERE/"sym" if symmetric else HERE
    state = torch.load(ckpt,mmap=True,map_location="cpu",weights_only=True)
    if any(not (v==1).all() for key,v in state.items() if 'norm' in key):
        raise ValueError("This reference requires unit RMSNorm gains")
    emb = state["model.embed_tokens.weight"]
    inputs = [emb[PROMPT]]
    modes = ["text"]
    if vis:
        vision = torch.from_numpy(np.fromfile(vis,'<f2').reshape(64,1536))
        if not vision.isfinite().all():
            raise ValueError("Non-finite ViT feature")
        inputs.append(torch.cat([vision,emb[PROMPT]]))
        modes.append("image")
    kv = [torch.zeros(KV_SHAPE,dtype=torch.float16) for _ in modes]
    base = [0]*len(modes)
    matrices,hashes = load_weights(folder,symmetric)
    hashes[ckpt.name] = sha(ckpt)
    if vis:
        hashes[vis.name] = sha(vis)
    summary = {m:dict(prompt=len(x),steps=[]) for m,x in zip(modes,inputs)}
    summary.update(verified_codes=verify_codes(state,matrices),sha256=hashes,
                   backbone="symmetric W2A8" if symmetric else "signed W2A8",
                   head="W4A8",vision=vis.name if vis else None)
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
        for idx,(mode,row) in enumerate(zip(modes,logits)):
            row.numpy().tofile(REF/f"{mode}_{j}.bin")
            ids = row.argsort(descending=True,stable=True)[:3]
            token = row.argmax().item()
            inputs.append(emb[token:token+1])
            base[idx] += sizes[idx]
            record = dict(token=token,top3=ids.tolist(),scores=row[ids].tolist())
            print(mode,j,record,flush=True)
            summary[mode]['steps'].append(record)
    for mode,k,n in zip(modes,kv,base):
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


def compare(folder,device_steps,REF):
    summary = json.loads((REF/"summary.json").read_text())
    report = {}
    for mode in ("text","image"):
        if mode not in summary:
            continue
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
    parser.add_argument("--symmetric",action="store_true",help="Use W2 levels -3,-1,1,3 instead of -2,-1,0,1")
    parser.add_argument("--vision",type=Path,help="64x1536 FP16 image features")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = HERE/"sym" if args.symmetric else HERE
    if args.vision is None:
        output = root/"ref_mix_text"
    elif args.vision.resolve() == HERE/"vision/vit8_phone.bin":
        output = root/"ref_mix"
    else:
        output = root/("debug_mix_"+sha(args.vision)[:12])
    if args.compare:
        if args.vision:
            meta = json.loads((output/"summary.json").read_text())
            if meta["sha256"].get(args.vision.name) != sha(args.vision):
                raise ValueError("Vision input differs from saved reference")
        compare(args.compare,args.device_steps,output)
    else:
        print("CPU output",output,flush=True)
        generate(args.symmetric,args.vision,output)
