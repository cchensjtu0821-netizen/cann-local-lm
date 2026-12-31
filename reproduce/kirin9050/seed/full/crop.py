from pathlib import Path
import json,torch,hashlib
V=84480
torch.set_num_threads(4)
root=Path('../legacy_151936')
cfg=json.loads((root/'config.json').read_text())
cfg.update(vocab_size=V,bos_token_id=None,eos_token_id=None,pad_token_id=None)
s=torch.load(root/'random_fp16.pth',weights_only=True,mmap=True,map_location='cpu')
assert s['model.embed_tokens.weight'].data_ptr()==s['lm_head.weight'].data_ptr()
s['model.embed_tokens.weight']=s['lm_head.weight']=s['lm_head.weight'][:V].clone()
d=Path('../v84480')
d.mkdir(exist_ok=True)
out=d/'random_fp16.pth'
if not out.exists():torch.save(s,out)
t=torch.load(out,weights_only=True,mmap=True,map_location='cpu')
assert len(t)==311 and all(torch.equal(t[k],v) for k,v in s.items())
assert t['lm_head.weight'].shape==(V,1536) and t['lm_head.weight'].data_ptr()==t['model.embed_tokens.weight'].data_ptr()
(d/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
t['lm_head.weight'].numpy().tofile('emb84480.bin')
with open(out,'rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
data=dict(synthetic=True,vocab_size=V,seed=20261230,shared=True,parameters=sum(v.numel() for k,v in t.items() if k!='lm_head.weight'),bytes=out.stat().st_size,sha256=sha,rows='0:84480, illustrative only, tokenizer mapping unavailable')
(d/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
print(data,flush=True)
with open('w4.bin','wb') as f:
 for i in range(28):
    for key in ['self_attn.'+k+'_proj' for k in 'qkvo']+['mlp.'+k+'_proj' for k in ('gate','up','down')]:
        w=t[f'model.layers.{i}.{key}.weight'].view(-1,128).float()
        scale=torch.maximum(w.amax(-1)/7,w.amin(-1)/-8).clamp_min(1e-6).half()
        q=(w/scale[:,None].float()).round().clamp(-8,7).to(torch.int8)
        packed=((q[:,::2]&15)|((q[:,1::2]&15)<<4)).byte()
        assert torch.equal((packed<<4).char()>>4,q[:,::2]) and torch.equal(packed.char()>>4,q[:,1::2])
        scale.numpy().tofile(f);packed.numpy().tofile(f)
    if i%4==3:print('packed',i+1,flush=True)
