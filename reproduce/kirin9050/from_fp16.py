"""Re-run the archived symmetric quantizer from the public-to-this-repo cropped synthetic checkpoint."""
from pathlib import Path
import argparse,sys,json
from replay import BASE,ND,VN,expect,sha
sys.path.insert(0,str(ND/'w2/sym'))
import torch
import numpy as np
import quant_sym as q
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    if sys.flags.optimize:raise RuntimeError("Do not disable checks")
    meta=[json.loads(x.read_text()) for x in (BASE/'seed/v84480/manifest.json',BASE/'host_manifest.json')]
    digest=sha(a.checkpoint)
    expect(digest in {v['sha256'] for v in meta},'use one of the two audited archive hashes')
    torch.set_num_threads(4)
    sd=torch.load(a.checkpoint,weights_only=True,mmap=True,map_location='cpu')
    emb=sd['model.embed_tokens.weight']
    expect(len(sd)==311 and emb.shape==(84480,1536) and sd['lm_head.weight'].data_ptr()==emb.data_ptr(),'tied embedding')
    expect(all(x.dtype==torch.float16 for x in sd.values()),'dtype')
    expect(all(torch.all(x==1).item() for k,x in sd.items() if 'norm' in k),'learned norm weights not supported here')
    a.out.mkdir(parents=True,exist_ok=False)
    emb.numpy().tofile(a.out/'emb84480.bin')
    want={n:h for h,n in (x.split() for x in (VN/'SHA256SUMS').read_text().splitlines())}
    expect(sha(a.out/'emb84480.bin')==want['emb84480.bin'],'embedding mismatch')
    rows=[]
    with (a.out/'banks.i2').open('w+b') as banks,(a.out/'head.i2').open('w+b') as head,(a.out/'scales.bin').open('w+b') as scales:
        for i in range(29):
            for key,names in q.projections(i).items():
                rows.append(q.export(sd,i,key,names,banks if i<28 else head,scales))
            print('projected',i,flush=True)
    expected=json.loads((ND/'w2/sym/quant_summary.json').read_text())['files']
    for n,info in expected.items():
        expect(sha(a.out/n)==info['sha256'],n+' differs from reference')
    (a.out/'quant_summary.json').write_text(json.dumps(dict(matrices=rows,source_sha256=digest,files=expected),indent=2)+'\n')
    # Independent W4 reconstruction. The auxiliary head.i2 above never goes into aheaddec.
    import hashlib
    code=hashlib.sha256();scale=hashlib.sha256()
    for part in emb.split(384):
        x=part.numpy().astype('f4').reshape(384,12,128)
        sc=np.maximum(np.maximum(x.max(2)/7.,x.min(2)/-8.),1e-6).astype('<f2')
        v=(np.rint(x/sc[:,:,None]).clip(-8,7).astype('i1').view('u1')&15)
        packed=v[:,:,::2]|(v[:,:,1::2]<<4)
        code.update(packed.reshape(384,12,4,16).transpose(1,2,0,3).tobytes())
        scale.update(sc.T.tobytes())
    expect([code.hexdigest(),scale.hexdigest()]==json.loads((BASE/'head_sha256.json').read_text()),'W4 head')
    print('PASS embedding, W2 codes and scales, W4 output head')
if __name__=='__main__':main()
