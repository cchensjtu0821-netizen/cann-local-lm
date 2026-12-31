"""Validate portable pipe_device.sh runs against the original v84480 single-graph outputs."""
from pathlib import Path
import hashlib, re, sys, json, statistics
D = Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def tokens(s):
    return [(int(a),int(b)) for a,b in re.findall(r"^step=(\d+) token=(\d+) ",s,re.M)]
def checkbatch(batch):
    d=D/'pipetest'/batch
    meta=[]
    common=(d/'common.sha256').read_text().splitlines()
    assert len(common)==3 and {Path(line.split()[1]).name for line in common}=={'run6','opt6.omc','opt14.omc'}
    for sha,path in (line.split() for line in common):
        name=Path(path).stem
        if name=='run6':assert sha=='5184c54f07229d4cf1e920525ee33831ca2a14ac2572182805f709cc3705297c'
        else:assert sha==(D/'models'/f'{name}.ok').read_text().split()[0]
    tags=set()
    for row in (d/'settings').read_text().splitlines():
        tag,model,mode,n,kind=row.split()
        assert tag not in tags and mode in ('text','image') and kind in ('time','trace','kv')
        assert model.endswith('trace')==(kind=='trace')
        tags.add(tag)
        n=int(n)
        sha=(d/(model+'.sha256')).read_text().split()[0]
        assert sha==(D/'models'/f'{model}.ok').read_text().split()[0]
        s=(d/(tag+'.log')).read_text()
        pf='opt6' if mode=='text' else 'opt14'
        for key in ('PASS\nrc=0','selected HIAI_F','strict: NPU only, fallback disabled, requested mode=4 band=0',
                    'priority=3','affinity=4000 rc=0','layers=28 calls=1','shared_kv=28 shared_banks=28',
                    'loading '+model+'\n','prefill_graph='+pf+' ','npu_selection=1 diagnostic_logits='+str(int(kind=='trace'))):
            assert key in s,(batch,tag,key)
        ref=(D/'results'/('single_long_'+mode[0]+'.log')).read_text()
        assert len(tokens(s))==n+1 and tokens(s)==tokens(ref)[:n+1],(tag,'token')
        if kind!='time':
            assert n==32
            assert (d/(tag+'.kvsum')).read_text().split()[0]==(D/'results'/f'combokv_{mode}.kvsum').read_text().split()[0],(tag,'KV')
        if kind=='trace':
            for j in range(3):
                b=(d/f'{tag}_{j}.bin').read_bytes()
                assert len(b)==168960 and b==(D/'results'/f'single_{mode}_{j}.bin').read_bytes(),(tag,j,'logit')
        prompt,start,wall=re.search(r'^prompt=(\d+) prefill_ms=([\d.]+) wall'+str(n)+r'_ms=([\d.]+)',s,re.M).groups()
        assert int(prompt)==(7 if mode=='text' else 71)
        sync=float(re.search(r'^graph=0 avg_ms=([\d.]+)',s,re.M)[1])
        lat=[float(x) for x in re.findall(r' total_ms=([\d.]+)',s)][1:]
        assert len(lat)==n and min(lat)>0 and float(wall)>0
        # TRACE writes the captured scores outside each step timer, but within wall time.
        if kind=='time':
            assert abs(sum(lat)-float(wall))<.01*float(wall)
        meta.append(dict(batch=batch,tag=tag,model=model,mode=mode,n=n,kind=kind,prefill_ms=float(start),
                         wall_ms=float(wall),tps=1000*n/float(wall),sync=sync,lat=lat))
    assert meta
    return meta
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions')
    for batch in sys.argv[1:]:
        rows=checkbatch(batch)
        print('checked',batch,len(rows))
        for r in rows:print('%-17s %s %s %3d %.3f'%(r['tag'],r['model'],r['mode'],r['n'],r['tps']))
