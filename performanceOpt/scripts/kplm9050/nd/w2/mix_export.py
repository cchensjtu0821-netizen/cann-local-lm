"""Bind the 28 W2A8 banks to 9050 templates without changing a single W4 lm_head byte."""
from pathlib import Path
import json,sys
import numpy as np
from export import sha, D, M

def bind(mode, subset=None):
    assert mode in ('mix','mixref','sym2','symref')
    ref=mode.endswith("ref")
    sym=mode.startswith("sym")
    src=D/'sym' if sym else D
    dest=D/mode
    dest.mkdir(exist_ok=True)
    meta=json.loads((src/'quant_summary.json').read_text())
    for name in ['banks.i2','scales.bin']:
        assert sha(src/name)==meta['files'][name]['sha256']
    mats={(r['layer'],r['key']):r for r in meta['matrices'] if r['layer']<28}
    assert len(mats)==112 and sum(r['groups'] for r in mats.values())==6709248
    scales=np.fromfile(src/'scales.bin','<f2',count=6709248)
    if sym and not ref:
        twice=(scales.astype('f4')*2).astype('<f2')
        assert np.array_equal(twice.astype('f4')*.5,scales.astype('f4'))
        scales=twice
    assert np.isfinite(scales).all() and scales.min()>0
    sc=scales.tobytes()
    b=np.arange(256,dtype='u1')
    codes=np.stack([((b>>(2*j))&3) for j in range(4)],axis=1).astype('i2')
    q=2*codes-3 if sym else (codes^2)-2
    if ref:
        lut=((q[:,::2]&15)|((q[:,1::2]&15)<<4)).astype('u1')
        for i in range(4):assert np.array_equal((((lut[:,i//2]>>(4*(i%2)))&15)^8).astype('i2')-8,q[:,i])
    else:
        lut=b if sym else b^170
        for i in range(4):
            u=((lut>>(2*i))&3).astype('i2')
            assert np.array_equal(2*u-3 if sym else u-2,q[:,i])
    with (src/'banks.i2').open('rb') as f,(dest/'banks.bin').open('wb') as out:
        for i in range(28):
            row=np.fromfile(f,'u1',count=7667712)
            assert row.size==7667712
            out.write(lut[row].tobytes())
        assert not f.read()
    prefix='w2s' if sym else 'w2m'
    pf='w2s' if sym else 'w2a'
    models={'dec':'pick4','trace':'picktrace','pf6':'opt6','pf14':'opt14'} if ref else {
        'dec':prefix+'dec','trace':prefix+'trace','pf6':pf+'pf6','pf14':pf+'pf14'}
    record={'banks.bin':dict(bytes=(dest/'banks.bin').stat().st_size,sha256=sha(dest/'banks.bin'))}
    base=json.loads((M/'pick4.info').read_text())
    with (M/'pick4.omc').open('rb') as f:
        assert sha(M/'pick4.omc')==base['sha256']
        original={}
        for a,n,l,key,j in base['spans']:
            if l==28:
                f.seek(a);original[j]=f.read(n)
    assert len(original[0])==64880640 and len(original[1])==2027520
    assert original[0]==(D.parent/'head.i4').read_bytes()
    for target,name in models.items():
        if subset is not None and target not in subset:continue
        m=json.loads((M/(name+'.info')).read_text())
        file=M/(name+'.omc')
        assert sha(file)==m['sha256']==(M/(name+'.ok')).read_text().split()[0]
        assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in (M/(name+'.log')).read_text()
        assert (m['external'],m['depth'])==(28,28)
        buf=bytearray(file.read_bytes())
        seen=set();head=set();end=0
        for a,n,l,key,j in m['spans']:
            assert end<=a and a+n<=len(buf)
            end=a+n
            if l==28:
                assert key=='head' and buf[a:end]==original[j]
                head.add(j)
            else:
                row=mats[l,key]
                assert (l,key) not in seen and j==1 and n==row['groups']*2
                off=row['scale_offset_bytes']
                buf[a:end]=sc[off:off+n]
                seen.add((l,key))
        assert len(buf)==m['size'] and len(seen)==112
        assert head==({0,1} if target in ('dec','trace') else set())
        out=dest/(target+'.omc')
        out.write_bytes(buf)
        record[out.name]=dict(bytes=len(buf),sha256=sha(out),template=name,template_sha256=m['sha256'],
            changed_scales=len(seen),original_W4_head_bytes=sum(len(original[k]) for k in head))
    (dest/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    (dest/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+k+'\n' for k,v in record.items()))
    print(mode,[(k,v['bytes']) for k,v in record.items()],flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:bind(mode)
