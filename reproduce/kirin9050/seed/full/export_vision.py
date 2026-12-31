from vision.scripts.kplm_blocks import Block, Weights
import torch,os
torch.manual_seed(20261230)
torch.set_num_threads(4)
x=torch.randn(1,3,512,512)
assert x.numpy().tobytes()==open('pixels.f32','rb').read()
w=Weights()
with open('vit.f32','wb') as f:
 for i,kind in enumerate(['patch']+['vision']*12+['bridge']):
    b=Block(w,kind,max(i-1,0),'ref').eval()
    keys={'patch':'conv bias pos','vision':'ln1 ln1_b ln2 ln2_b qkv qkv_b out out_b fc1 fc1_b fc2 fc2_b','bridge':'post post_b ln ln_b fc1 fc1_b fc2 fc2_b'}[kind]
    for n in keys.split():
        a=b.params[n].detach()
        if n in ('conv','qkv','out','fc1','fc2'):a=a.flatten(1).T.contiguous()
        a.numpy().tofile(f)
print(os.stat('vit.f32').st_size)
