from pathlib import Path
import numpy as np,torch,sys,json
import torch.nn.functional as F
from compare import s,d
emb=s['model.embed_tokens.weight']
def norm(x):
    return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).half()
def linear(x,w):
    if w.shape[0]>4096:return torch.cat([linear(x,u) for u in w.split(4096)],-1)
    t=(x.float().abs().amax(-1,keepdim=True)/127).clamp_min(1e-8)
    act=(x.float()/t).round().clamp(-127,127)
    rows,k=w.shape
    w=w.float().reshape(rows,-1,128)
    scale=torch.maximum(w.amax(-1)/7,w.amin(-1)/-8).clamp_min(1e-6).half().float()
    code=(w/scale.unsqueeze(-1)).round().clamp(-8,7)
    # Same integer products as the Cube and a separate scale per group.
    y=torch.bmm(act.reshape(len(x),-1,128).transpose(0,1).contiguous(),code.permute(1,2,0).contiguous())
    return ((y*scale.t()[:,None,:]).sum(0)*t).half()
def compare(x,y):
    x=x.double().reshape(len(x),-1);y=y.double().reshape(len(y),-1)
    assert x.shape==y.shape
    return dict(cos=F.cosine_similarity(x,y,dim=-1).tolist(),max_abs=(x-y).abs().amax(-1).tolist(),matches=int((x==y).sum()),values=x.numel(),finite=bool(x.isfinite().all()))
@torch.inference_mode()
def test(name,depth=28,mode='text',partial=False):
    ids=[123,321,1024,765,4335,234,8237]
    path=d/'results'/name
    if partial:
        got=torch.from_numpy(np.fromfile(str(path)+'.bin','<f2').reshape(-1,depth+1,1536))
    else:
        got=torch.stack([torch.from_numpy(np.fromfile(str(path)+f'_{i}.bin','<f2')) for i in range(3)])
        assert got.shape==(3,84480)
        ids+=got[:2].argmax(-1).tolist()
    x=emb[ids]
    if mode=='image': x=torch.cat([torch.from_numpy(np.fromfile(d.parents[1]/'results/vit_phone.bin','<f2').reshape(64,1536)),x])
    n=len(x)
    angle=(torch.arange(n,dtype=torch.float64)[:,None]*1e6**(-torch.arange(0,128,2,dtype=torch.float64)/128)).repeat(1,2)
    c,t=angle.cos().half(),angle.sin().half()
    def rope(y):
        y=norm(y);return y*c+torch.cat((-y[...,64:],y[...,:64]),-1)*t
    kvs=[]
    for i in range(depth):
        p=f'model.layers.{i}.'
        def proj(z,key):return linear(z,s[p+key+'_proj.weight'])
        a=norm(x)
        Q,K,V=[proj(a,'self_attn.'+j).reshape(n,-1,128).transpose(0,1) for j in 'qkv']
        Q=rope(Q);K=rope(K)
        if partial:kvs.append(torch.cat([u.transpose(0,1).reshape(n,-1) for u in (K,V)],1))
        K=K.repeat_interleave(2,0);V=V.repeat_interleave(2,0)
        attn=(Q*(128**-.5)).float()@K.float().transpose(-1,-2)
        probs=attn.masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),-torch.inf).softmax(-1).half()
        att=(probs.float()@V.float()).half().transpose(0,1).reshape(n,1536)
        x=x+proj(att,'self_attn.o')
        a=norm(x)
        x=x+proj(F.silu(proj(a,'mlp.gate').float()).half()*proj(a,'mlp.up'),'mlp.down')
    if partial:
        r=compare(got[:,0],x)
        print('residual',name,r)
        print('first row',got[0,0,:5],x[0,:5])
        r['kv']=[compare(got[:,i+1],v) for i,v in enumerate(kvs)]
        print('KV by layer', [round(min(q['cos']),6) for q in r['kv']])
    else:
        expected=linear(norm(x[-3:]),emb)
        r=compare(got,expected)
        r.update(phone=got.argmax(1).tolist(),ref=expected.argmax(1).tolist())
        print(name,r)
    Path(str(path)+'.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if ':' in arg:
            name,depth=arg.split(':');test(name,int(depth),partial=True)
        else:test(arg,mode='image' if 'image' in arg else 'text')
