from pathlib import Path
import numpy as np
dims={'qkv':(3072,1536),'out':(1536,1536),'gu':(10240,1536),'down':(1536,5120),'head':(84480,1536)}
cache=Path('/home/admin/kplm_random_1b/custom_weights')
if not cache.exists():cache=Path(__file__).resolve().parents[1]/'weight_cache'
def weights(i,key):
    p=cache/f'g{i:02}'/key
    n,k=dims[key];g=k//128
    tile=384 if n%384==0 else 512
    assert n%tile==0 and g*tile<=15360
    raw=np.memmap(p.with_suffix('.i4'),'u1','r').reshape(n//128,k//4,64,4)
    code=np.empty((n//128,128,k//4,4),'u1')
    code[:,::2]=(raw&15).transpose(0,2,1,3)
    code[:,1::2]=(raw>>4).transpose(0,2,1,3)
    w=code.reshape(n,k//2,2)
    w=(w[:,:,0]|(w[:,:,1]<<4)).reshape(n//tile,tile,g,4,16).transpose(0,2,3,1,4)
    s=np.fromfile(p.with_suffix('.f16'),'<f2').reshape(n//128,g,128).transpose(0,2,1).reshape(n//tile,tile,g).transpose(0,2,1)
    return np.ascontiguousarray(w).view('i1').reshape(n,k//2),np.ascontiguousarray(s).reshape(n,g)
