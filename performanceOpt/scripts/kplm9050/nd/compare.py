from pathlib import Path
import sys,numpy as np, torch
from layout import weights,dims
d=Path(__file__).resolve().parent
s=torch.load(d.parents[2]/'v84480/random_fp16.pth',mmap=True,weights_only=True)
torch.set_num_threads(4)
def calc(x,w,bits=8):
    n,k=w.shape
    group=w.float().reshape(n,-1,128)
    scale=torch.maximum(group.amax(-1)/7,group.amin(-1)/-8).clamp_min(1e-6).half().float()
    w=(group/scale[:,:,None]).round().clamp(-8,7).reshape(n,k)
    a=torch.as_tensor(x).float()
    r=2**(bits-1)-1
    step=(a.abs().amax()/r).clamp_min(1e-8)
    code=(a/step).round().clamp(-r,r)
    return (((w*code).reshape(n,-1,128).sum(-1)*scale).sum(-1)*step).half().float().numpy()
def stats(x,y):
    a=x.astype('d').reshape(-1);b=y.astype('d').reshape(-1)
    print('finite',np.isfinite(b).sum(),'of',len(b),'cos',np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b),'max',np.max(abs(a-b)),'matches',(a==b).sum(),'argmax',a.argmax(),b.argmax())
    print(a[:6],b[:6])
if __name__=='__main__':
    name=sys.argv[1];key=sys.argv[2] if len(sys.argv)>2 else 'out'
    x=np.fromfile(d.parent/'custom/x.bin','<f2')
    p='model.layers.0.'
    y=np.fromfile(d/'results'/(name+'.bin'),'<f2')
    w=s['lm_head.weight'] if key=='head' else s[p+'self_attn.o_proj.weight']
    stats(np.hstack([calc(x,t) for t in w.split(1024)]),y)
