"""Cross-check standalone phone logs against NPU audit dumps and the timed decoder."""
from pathlib import Path
import json, statistics as st, sys, re, hashlib
V=Path(__file__).resolve().parent
O=V.parent/'decopt'
sys.path.insert(0,str(O))
import report
D=V/'device'
M=json.loads((O/'metrics.json').read_text())
expected=M['visual_sha256']
def one(s,k):return float(re.search(r'\b'+k+r'=([\d.]+)',s)[1])
def many(s,k):return list(map(float,re.findall(r'\b'+k+r'=([\d.]+)',s)))
def mean(rows):return {k:st.mean(x[k] for x in rows) for k in rows[0]}
def summary(tag,rounds):
    s=(D/(tag+'.log')).read_text()
    assert 'PASS\nrc=0' in s and 'selected HIAI_F' in s and 'fallback disabled' in s
    assert s.count('audit=0 complete=1')==rounds and 'graphs=14' in s
    if tag.startswith('reuse'):assert 'executors=3' in s
    assert report.sha(D/tag/'vit_phone.bin')==expected
    return [dict(load_ms=one(s,'loaded_ms'),graph_ms=g,total_ms=t) for g,t in zip(many(s,'graph_ms'),many(s,'total_ms'),strict=True)]
def compare():
    rs={}
    for prefix in ['fresh','reuse']:
        rows=[summary(prefix+str(i),1)[0] for i in range(1,4)]
        rs[prefix]=dict(trials=rows,avg=mean(rows),load_plus_first_ms=st.mean(x['load_ms']+x['total_ms'] for x in rows))
    for tag in ['run1','reuse0']:
        rows=summary(tag,5)[1:]
        rs[tag+'_warm']=dict(trials=rows,mean_total_ms=st.mean(x['total_ms'] for x in rows),mean_graph_ms=st.mean(x['graph_ms'] for x in rows))
    ref=json.loads((D/'compare_reuse.json').read_text())
    assert not ref['missing'] and len(ref['compared'])==14
    for name,val in ref['compared'].items():
        assert val['cosine']>.999 and val['relative_l2']<.03
        assert report.sha(D/'reuseaudit'/(name+'.bin'))==report.sha(D/'first'/(name+'.bin'))
    assert report.sha(D/'reuseaudit/bridge.bin')==expected
    hashes={n:h for h,n in (x.split() for x in (D/'release/SHA256SUMS').read_text().splitlines())}
    assert hashes['nd/dec.omc']==M['decoder_sha256']['aheaddec']
    checked=(D/'release/checks.log').read_text().splitlines()
    assert len(checked)==len(hashes)==27 and set(checked)=={n+': OK' for n in hashes}
    for mode,n in [('text',192),('image',160)]:
        rows=[]
        baseline=report.read(O/'runs/nbasekv'/('dec_'+mode[0]+'.log'),'dec',mode,n,'kv')[0]
        for i in range(1,4):
            path=D/'release'/f'{mode}{i}.log';s=path.read_text()
            tokens,dt,metrics=report.read(path,'dec',mode,n,'time')
            assert tokens==baseline and s.count('fallback disabled')==s.count('selected HIAI_F')==(1 if mode=='text' else 2)
            metrics.update(ttft_ms=one(s,'monotonic_begin_ms')-one(s,'launch_ms'),lm_load_ms=one(s,'load_ms'))
            if mode=='image':
                assert expected in s and 'audit=0 complete=1' in s and 'graphs=14 executors=3' in s
                metrics.update(visual_load_ms=one(s,'loaded_ms'),visual_total_ms=one(s,'total_ms'))
            rows.append(metrics)
        rs[mode]=dict(trials=rows,avg=mean(rows),pooled_tps=1000*n*len(rows)/sum(x['wall_ms'] for x in rows))
    (V/'verified.json').write_text(json.dumps(rs,indent=2)+'\n')
    for k,v in rs.items():
        print(k,{x:round(y,3) for x,y in v.items() if type(y) is float},{x:round(y,3) for x,y in v.get('avg',{}).items()})
if __name__=='__main__':compare()
