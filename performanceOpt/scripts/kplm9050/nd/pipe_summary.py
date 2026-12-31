"""Recompute single-request pipeline comparisons and verify every captured run."""
import csv,json,sys,hashlib,statistics,re
from collections import defaultdict
from pipe_check import D,checkbatch

METRIC_FIELDS = ('batch','mode','model','rounds','steps','tps','change_pct','faster_rounds',
                 'mean_ms','p95_ms','prefill_ms','run_sync_ms','logical_GBs','raw_tps')

def index_runs(tests):
    groups=defaultdict(dict)
    coverage=defaultdict(set)
    tags=set()
    for r in tests:
        batch,mode,model,kind,tag=(r[k] for k in ('batch','mode','model','kind','tag'))
        if (batch,tag) in tags:
            raise ValueError(f'Duplicate run {batch}/{tag}')
        tags.add((batch,tag))
        if mode not in ('text','image') or kind not in ('time','kv','trace'):
            raise ValueError(f'Invalid input or capture for {batch}/{tag}')
        if model.endswith('trace') != (kind=='trace'):
            raise ValueError(f'Wrong capture for {batch}/{tag} ({model}, {kind})')
        # picktrace predates the convention of appending "trace" to the compact name.
        compact='pick4' if model=='picktrace' else model.removesuffix('trace')
        coverage[compact,mode].add(kind)
        if kind!='time':
            continue
        match=re.fullmatch(re.escape(model)+'_'+mode[0]+r'([0-9]+)',tag)
        if not match:
            raise ValueError(f'Invalid timing tag {batch}/{tag} for {model} {mode}')
        idx=int(match[1])
        runs=groups[batch,mode,r['n'],model]
        if idx in runs:
            raise ValueError(f'Duplicate round {batch}/{tag}')
        runs[idx]=r
    for (batch,mode,steps,model),runs in groups.items():
        base=groups.get((batch,mode,steps,'pick4'),{})
        if runs.keys()!=base.keys():
            raise ValueError(f'Unpaired {batch} {mode} {steps} steps: {model} rounds '
                             f'{sorted(runs)}, pick4 rounds {sorted(base)}')
    missing=[]
    for (model,mode),kinds in sorted(coverage.items()):
        for kind in ('kv','trace'):
            if kind not in kinds:
                graph=model if kind=='kv' else ('picktrace' if model=='pick4' else model+'trace')
                missing.append(dict(model=model,mode=mode,kind=kind,graph=graph))
                print('MISSING',model,mode,kind,graph,file=sys.stderr)
    return groups,missing

def summarize(paths):
    tests=[]
    for batch in paths:
        tests.extend(checkbatch(batch))
    groups,missing=index_runs(tests)
    models=sorted(set(r['model'] for r in tests))
    details={}
    for model in models:
        p=D/'models'/model
        h=p.with_suffix('.ok').read_text().split()[0]
        m=json.loads(p.with_suffix('.info').read_text())
        assert h==m['sha256'] and (m['depth'],m['external'],m['head'])==(28,28,1)
        assert len(m['spans'])==114
        g,=json.loads(p.with_suffix('.json').read_text())['graph']
        assert sum(op['type']=='GraphOp' for op in g['op'])==1
        ops=next(a['value']['list']['s'] for a in g['attr'] if a['key']=='original_op_name_list')
        assert len(ops)==227 and ops[-2:]==['op_local_best','op_winner']
        assert all('op_att'+str(i) in ops for i in range(28))
        assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in p.with_suffix('.log').read_text()
        file=p.with_suffix('.omc')
        if file.exists():
            with file.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h
        details[model]=dict(sha256=h,bytes=m['size'],ops=len(ops))
    checks=[{k:r[k] for k in ['batch','tag','model','mode','kind','n']} for r in tests if r['kind']!='time']
    result=[]
    for (batch,mode,steps,model),runs in sorted(groups.items()):
        rows=[runs[i] for i in sorted(runs)]
        n=sum(r['n'] for r in rows)
        wall=sum(r['wall_ms'] for r in rows)
        tps=n*1000/wall
        lat=sorted(x for r in rows for x in r['lat'])
        p95=statistics.quantiles(lat,n=100,method='inclusive')[94]
        base=groups[batch,mode,steps,'pick4']
        btps=1000*n/sum(base[i]['wall_ms'] for i in sorted(runs))
        change=100*(tps/btps-1)
        win=sum(runs[i]['tps']>base[i]['tps'] for i in runs)
        print(batch,mode,model,len(rows),n,round(tps,3),round(change,2),win)
        result.append(dict(batch=batch,mode=mode,model=model,rounds=len(rows),steps=n,tps=tps,change_pct=change,
                 faster_rounds=win,mean_ms=wall/n,p95_ms=p95,prefill_ms=statistics.mean(r['prefill_ms'] for r in rows),
                 run_sync_ms=statistics.mean(r['sync'] for r in rows),logical_GBs=tps*.509718528,
                 raw_tps=' '.join('%.3f'%r['tps'] for r in rows)))
    out=D/'pipetest'
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=METRIC_FIELDS)
        w.writeheader();w.writerows(result)
    (out/'verified.json').write_text(json.dumps(dict(batches=paths,models=details,checks=checks,metrics=result,
        checks_complete=bool(tests) and not missing,missing_checks=missing),indent=2)+'\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    paths=sys.argv[1:] or sorted(x.parent.name for x in (D/'pipetest').glob('*/settings'))
    summarize(paths)
