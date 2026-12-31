"""Pack groupwise INT4 and FP16 scales in the custom GEMV lane order."""
from pathlib import Path
import os,sys,numpy as np
ROOT=Path('/home/admin/kplm_random_1b')
OUT=ROOT/'custom_weights'
OUT.mkdir(exist_ok=True)
def pack(w):
    n,k=w.shape
    assert n%128==k%128==0 and 128<=k<=8192
    x=w.astype(np.float32).reshape(n,k//128,128)
    sc=np.maximum(np.maximum(x.max(2)/7.,x.min(2)/-8.),1e-6).astype('<f2')
    z=np.rint(x/sc[:,:,None]).clip(-8,7).astype(np.int8).view(np.uint8)
    v=(z&15).reshape(n//128,64,2,k//4,4).transpose(0,3,1,4,2)
    u=np.ascontiguousarray(v[...,0]|(v[...,1]<<4)).view(np.int8).reshape(n,k//2)
    s=np.ascontiguousarray(sc.reshape(n//128,128,-1).transpose(0,2,1)).reshape(n,k//128)
    return u,s
def main():
    import torch
    with torch.serialization.set_default_mmap_options(__import__('mmap').MAP_SHARED):
        sd=torch.load(ROOT/'v84480/random_fp16.pth',weights_only=True,mmap=True,map_location="cpu")
    assert sd['lm_head.weight'].shape==(84480,1536) and bool((sd['model.norm.weight']==1).all())
    for l in [0,28]+list(range(1,28)):
        out=OUT/('g%02d'%l)
        if (out/'ready').exists():continue
        out.mkdir(exist_ok=True)
        if l==28: data={'head':[sd['lm_head.weight']]}
        else:
            prefix='model.layers.%d.'%l
            def mats(path,keys):return [sd[prefix+path+'.'+j+'_proj.weight'] for j in keys]
            data={'qkv':mats('self_attn','qkv'),'out':mats('self_attn','o'),'gu':mats('mlp',['gate','up']),'down':mats('mlp',['down'])}
            for k,w in sd.items():
                if k.startswith(prefix) and 'norm' in k:assert bool((w==1).all())
        for key,parts in data.items():
            with (out/(key+'.i4')).open('wb') as f,(out/(key+'.f16')).open('wb') as g:
                for t in parts:
                    for a in t.split(512):
                        u,s=pack(a.numpy()); u.tofile(f);s.tofile(g)
        (out/'ready').touch(); print('packed',l,flush=True)
if __name__=='__main__':main()
