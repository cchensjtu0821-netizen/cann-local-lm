"""Recompute every end-to-end measurement from the standalone 9050 logs."""
from verify_release import V,O,D,report,M,expected,one,mean
import statistics as st
import json,csv
import numpy as np
def stats(paths,mode,steps,joint):
    rows=[];dt=[];baseline=report.read(O/'runs/nbasekv'/('dec_'+mode[0]+'.log'),'dec',mode,192 if mode=='text' else 160,'kv')[0]
    if steps in (185,249):
        baseline=report.read(O/'runs/nmaxkv'/('dec_'+mode[0]+'.log'),'dec',mode,steps,'kv')[0]
    for path in paths:
        s=path.read_text()
        tokens,ts,metrics=report.read(path,'dec',mode,steps,'time')
        assert tokens==baseline[:steps+1],path
        assert s.count('PASS\n')==s.count('fallback disabled')==s.count('selected HIAI_F')==(1 if joint or mode=='text' else 2)
        metrics.update(ttft_ms=one(s,'monotonic_begin_ms')-one(s,'launch_ms'),lm_load_ms=one(s,'load_ms'))
        assert metrics['ttft_ms']>metrics['lm_load_ms']+metrics['prefill_ms']
        if mode=='image':
            assert 'audit=0 complete=1' in s and 'graphs=14 executors=3' in s
            assert ('visual_source=bridge_tensor' in s)==joint
            metrics.update(visual_load_ms=one(s,'loaded_ms'),visual_total_ms=one(s,'total_ms'))
        elif 'vision graph=' in s:raise ValueError(path)
        rows.append(metrics);dt+=ts
    avg=mean(rows);speed=1000*steps/avg['wall_ms']
    print(paths[0].parent.name,paths[0].name,len(paths),f"{speed:.3f} t/s, {1000/speed:.3f} ms, p95 {np.percentile(dt,95):.3f}, pf {avg['prefill_ms']:.3f}, ttft {avg['ttft_ms']:.3f}, vision {avg.get('visual_total_ms',0):.3f}, avg graph {avg['graph_ms']:.3f}",[round(x['tps'],2) for x in rows])
    return dict(steps=steps,n=len(rows),trials=rows,avg=avg,pooled_tps=speed,p95_ms=float(np.percentile(dt,95)))
def main():
    base=D/'joint'
    checks=(base/'check.log').read_text()
    assert expected+'  joint_features.bin' in checks and M['kv_sha256']['image_160']+'  nd/full_kv.bin' in checks
    assert report.read(base/'check.log','dec','image',160,'kv')[0]==report.read(O/'runs/nbasekv/dec_i.log','dec','image',160,'kv')[0]
    data={}
    for name in ['npu','combined']:
        data[name]=stats([base/f'{name}{i}.log' for i in range(1,5)],'image',160,name=='combined')
    checked=(D/'final/checks.log').read_text().splitlines()
    hashes={n:h for h,n in (x.split() for x in (V/'SHA256SUMS').read_text().splitlines())}
    assert len(hashes)==len(checked)==29 and set(checked)=={n+': OK' for n in hashes}
    assert hashes['nd/dec.omc']==M['decoder_sha256']['aheaddec'] and hashes['nd/joint'] in checks
    for mode in ('text','image'):
        for tag,n in [('long',192 if mode=='text' else 160),('short',64)]:
            paths=[D/'final'/tag/f'{mode[0]}{i}.log' for i in range(1,7)]
            data[mode+'_'+tag]=stats(paths,mode,n,mode=='image')
        paths=[D/'final/capacity'/f'{mode}{i}.log' for i in range(1,11)]
        data[mode+'_capacity']=stats(paths,mode,249 if mode=='text' else 185,mode=='image')
    (V/'final_metrics.json').write_text(json.dumps(data,indent=2)+'\n')
    with (V/'phone_rounds.csv').open('w',newline='') as f:
        fields=['test','round','steps','tps','wall_ms','ttft_ms','prefill_ms','graph_ms','visual_load_ms','visual_total_ms','lm_load_ms']
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for test,series in data.items():
            for i,row in enumerate(series['trials'],1):
                writer.writerow(dict(test=test,round=i,steps=series['steps'],**row))
if __name__=='__main__':main()
