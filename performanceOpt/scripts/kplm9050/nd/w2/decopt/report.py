"""Recheck the NPU visual-feature batches. Run with Python 3 + NumPy."""
import csv, hashlib, json, re, statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
D=Path(__file__).resolve().parent
R=D/'runs'
V=D.parent/'vn'
CPU=D.parent/'sym/debug_mix_a4cbfd47ada4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def first(p):return p.read_text().split()[0]
def read(path,model,mode,n,kind):
    s=path.read_text()
    pf,pr,calls=(6,7,1) if mode=='text' else (14,71,5)
    for x in ('priority=3\n','strict: NPU only, fallback disabled, requested mode=4 band=0',
              'selected HIAI_F','affinity=4000 rc=0','layers=28 calls=1','head_in_graph=1',
              'loading '+model+'\n','PASS\nrc=0',f'pf{pf}_calls={calls} tail=1',
              f'prefill_graph=pf{pf} rows={pf} shared_kv=28 shared_banks=28',
              f'npu_selection=1 diagnostic_logits={int(kind=="trace")}'):
        assert x in s,(path,x)
    ports=re.findall('^ports 58->29 bytes (.*)$',s,re.M)
    assert len(ports)==(1 if kind=='trace' else 2) and all(a.split()[30:58]==['7667712']*28 for a in ports)
    rows=re.findall(r'^step=(\d+) token=(\d+) total_ms=([\d.]+)',s,re.M)
    assert [int(a) for a,_,_ in rows]==list(range(n+1)),path
    pfms,wall=map(float,re.search(rf'prompt={pr} prefill_ms=([\d.]+) wall{n}_ms=([\d.]+)',s).groups())
    dt=[float(v) for _,_,v in rows[1:]]
    assert abs(sum(dt)-wall)<max(2,wall*.005) and abs(float(rows[0][2])-pfms)<.001
    return [int(t) for _,t,_ in rows],dt,dict(prefill_ms=pfms,wall_ms=wall,tps=n*1000/wall,
                  graph_ms=float(re.search(r'graph=0 avg_ms=([\d.]+)',s)[1]))
def main():
    visual=sha(V/'device/reuseaudit/vit_phone.bin')
    assert visual==json.loads((CPU/'summary.json').read_text())['sha256']['vit_phone.bin']
    common=(R/'nbasekv/common.sha256').read_bytes()
    assert visual in common.decode()
    ref={}; kv={}; trace={}; hashes={}; result={}; logs=[]; scores=[]
    for batch in ['nbasekv','npairkv','ntrace','naheadkv','natrace','nmaxkv','nshort','nlong','ashort','along','finalshort','finallong']:
        b=R/batch
        if not b.exists():continue
        assert (b/'common.sha256').read_bytes()==common,b
        groups=defaultdict(list)
        for ln in (b/'settings').read_text().splitlines():
            tag,model,mode,n,kind=ln.split();n=int(n);key=f'{mode}_{n}'
            hs=first(b/(model+'.sha256'))
            assert hs==hashes.setdefault(model,hs)
            if model in ('dec','trace'):
                want=json.loads((D.parent/'sym2/manifest.json').read_text())[model+'.omc']['sha256']
            else:want=first(D/(model+'.ok'))
            assert want==hs,model
            tok,dt,stats=read(b/(tag+'.log'),model,mode,n,kind)
            if kind=='kv' and model=='dec':
                ref[mode]=tok
            assert tok==ref[mode][:n+1],(b,tag,'token')
            if kind!='time':
                digest=first(b/(tag+'.kvsum'))
                assert digest==kv.setdefault(key,digest),(b,tag,'KV')
            if kind=='trace':
                for j in range(3):
                    p=b/f'{tag}_{j}.bin';k=f'{mode}_{j}'
                    assert p.stat().st_size==84480*2 and sha(p)==trace.setdefault(k,sha(p))
                    if model!='trace':continue
                    a,c=[np.fromfile(path,dtype='<f2').astype('float64') for path in (p,CPU/f'{k}.bin')]
                    assert len(a)==len(c)==84480 and np.isfinite(a).all() and np.isfinite(c).all()
                    assert tok[j]==int(a.argmax())==int(c.argmax())
                    scores.append(dict(input=mode,step=j,top1=tok[j],cos=float(a@c/np.linalg.norm(a)/np.linalg.norm(c))))
            if kind=='time':
                row=dict(batch=batch,tag=tag,mode=mode,steps=n,model=model,**stats)
                logs.append(row);groups[(key,model)].append((row,dt))
        for (key,g),grp in groups.items():
            rows,dts=zip(*grp);dt=sum(dts,[]);total=sum(x['wall_ms'] for x in rows)
            vals=[x['tps'] for x in rows]
            s=dict(rounds=len(grp),tokens=len(dt),tps=1000*len(dt)/total,ms=total/len(dt),
                   p95_ms=float(np.percentile(dt,95)),prefill_ms=st.mean(x['prefill_ms'] for x in rows),
                   graph_ms=st.mean(x['graph_ms'] for x in rows),by_round=vals)
            result.setdefault(batch,{}).setdefault(key,{})[g]=s
            print(batch,key,g,*(f'{s[k]:.3f}' for k in ('tps','ms','p95_ms','prefill_ms')), 'min',round(min(vals),2))
    assert len(trace)==len(scores)==6
    data=dict(visual_sha256=visual,decoder_sha256=hashes,kv_sha256=kv,trace_sha256=trace,
              vs_reference=scores,results=result,timing_runs=len(logs),timed_steps=sum(x['steps'] for x in logs))
    (D/'metrics.json').write_text(json.dumps(data,indent=2)+'\n')
    with (D/'rounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(logs[0]));w.writeheader();w.writerows(logs)
    print('PASS',data['timing_runs'],data['timed_steps'],'min cosine',min(x['cos'] for x in scores))
if __name__=='__main__':main()
