"""Rebind the 112 W2 scale spans; independently validate the original W4 head and runtime banks."""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
from replay import ND,VN,expect,sha
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('variants',type=Path,help='output of restore_variants.py')
    p.add_argument('dest',type=Path)
    p.add_argument('--quantized',type=Path,help='optional fresh directory containing banks.i2, scales.bin, quant_summary.json')
    a=p.parse_args()
    src=a.quantized or (a.variants/'w2/sym')
    m=json.loads(((src if a.quantized else ND/'w2/sym')/'quant_summary.json').read_text())
    ref=json.loads((ND/'w2/sym/quant_summary.json').read_text())
    codes=src/'banks.i2' if a.quantized else a.variants/'w2/sym2/banks.bin'
    expect(sha(codes)==ref['files']['banks.i2']['sha256'],'body code mismatch')
    expect(sha(src/'scales.bin')==ref['files']['scales.bin']['sha256'],'body scales mismatch')
    fp=np.fromfile(src/'scales.bin','<f2',count=6709248)
    twice=(2*fp.astype('f4')).astype('<f2')
    expect(np.isfinite(twice).all() and np.array_equal(twice.astype('f4')*.5,fp),'scale overflow')
    data=twice.tobytes()
    layers={(r['layer'],r['key']):r for r in m['matrices'] if r['layer']<28}
    expect(len(layers)==112,'matrix count')
    want={n:h for h,n in (x.split() for x in (VN/'SHA256SUMS').read_text().splitlines())}
    a.dest.mkdir(parents=True,exist_ok=False)
    base=a.variants/'models'
    h4=(base/'pick4.omc').read_bytes()
    head={j:h4[o:o+n] for o,n,l,k,j in json.loads((base/'pick4.info').read_text())['spans'] if l==28}
    expect(sum(map(len,head.values()))==66908160,'W4 output head')
    for template,n in [('w2saheaddec','dec'),('w2spf6','pf6'),('w2spf14','pf14')]:
        meta=json.loads((base/(template+'.info')).read_text())
        path=base/(template+'.omc')
        expect(sha(path)==meta['sha256'] and 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in path.with_suffix('.log').read_text(),'template mismatch')
        b=bytearray(path.read_bytes()); seen=set();prev=0;hs=set()
        for o,size,layer,key,j in meta['spans']:
            expect(prev<=o and o+size<=len(b),'overlapping or out of bounds')
            prev=o+size
            if layer==28:
                expect(key=='head' and b[o:prev]==head[j],'W4 head changed')
                hs.add(j);continue
            row=layers[layer,key];start=row['scale_offset_bytes']
            expect(j==1 and size==row['groups']*2 and (layer,key) not in seen and start+size<=len(data),'scale range')
            b[o:prev]=data[start:start+size];seen.add((layer,key))
        expect(seen==set(layers) and hs==({0,1} if n=='dec' else set()),'coverage')
        expect(hashlib.sha256(b).hexdigest()==want['nd/'+n+'.omc'],'output mismatch: '+n)
        (a.dest/(n+'.omc')).write_bytes(b)
        print('PASS',n,len(b),'bytes',len(seen),'body scales')
    import shutil
    shutil.copyfile(codes,a.dest/'banks.bin')
    expect(sha(a.dest/'banks.bin')==want['nd/banks.bin'],'bank check')
    print('PASS banks.bin')
if __name__=='__main__':main()
