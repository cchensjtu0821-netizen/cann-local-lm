"""Recompute the single-graph memory diagnostic, independent from generation results."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean,median

D=Path(__file__).resolve().parent
B=429391872
MODEL=509718528
def checked(tag):
    s=(D/'results'/f'{tag}.log').read_text()
    assert 'strict: NPU only, fallback disabled, requested mode=4 band=0' in s
    assert 'selected HIAI_F' in s and s.rstrip().endswith('PASS\nrc=0')
    return s

def main():
    if not __debug__:raise RuntimeError("Please do not use Python -O")
    graph=D/'models/stream28b.omc'
    assert hashlib.sha256(graph.read_bytes()).hexdigest()==(D/'models/stream28b.ok').read_text().split()[0]
    assert "partition type NPU:1, CPU:0, GPU:0, ISP:0" in (D/'models/stream28b.log').read_text()
    g,=json.loads((D/'models/stream28b.json').read_text())['graph']
    ops=next(a['value']['list']['s'] for a in g['attr'] if a['key']=='original_op_name_list')
    assert len(ops)==28
    groups={}
    matches={}
    for suffix in 'bc':
        s=checked('stream_main_'+suffix)
        assert "ports=30->1 sizes 3072 36864 "+'15335424 '*28+"3072" in s
        seen=set()
        for line in s.splitlines():
            if not line.startswith('run='):continue
            m=re.fullmatch(r'run=(\d+) mode=(\d) tiles=(\d+) hot=(\d) n=24 mean_ms=([\d.]+) samples=(.*)',line)
            r,mode,tiles,hot=map(int,m.groups()[:4])
            assert (tiles,hot) in [(1,0),(7,0),(13,0),(13,1)] and r<6 and mode<3
            key=(mode,hot,tiles)
            assert (key,r) not in seen
            seen.add((key,r))
            cells=m[6].split()
            assert len(cells)==4
            for sample in cells:
                val,ref=sample.split('/')
                assert val==ref
            assert matches.setdefault((int(mode>0),tiles,hot),cells)==cells
            groups.setdefault(key,[]).append(float(m[5]))
        assert len(seen)==72
    rows=[['模式','每层轮次','重复首块','每次逻辑字节','样本组数','每组调用','平均ms','中位ms','均值GB/s','第1批GB/s','第2批GB/s']]
    for (mode,hot,tiles),ms in sorted(groups.items()):
        assert len(ms)==12
        size=B*tiles//13
        gb=lambda a:size/1e6/fmean(a)
        name=['GM至UB','读取及INT4解包','读取解包加矩阵乘'][mode]
        rows.append([name,tiles,hot,size,len(ms),24,fmean(ms),median(ms),gb(ms),gb(ms[:6]),gb(ms[6:])])
        if tiles==13: print(name,hot,'ms GB/s A B',*[round(v,4) for v in [fmean(ms),gb(ms),gb(ms[:6]),gb(ms[6:])]])
    with (D/'stream_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)
    for mode in range(3):
        a,b,c=[fmean(groups[mode,0,n]) for n in (1,7,13)]
        slope=(c-a)/12
        gb=B/13/1e6/slope
        d=fmean([a,b,c])-7*slope
        print('mode',mode,'ms',a,b,c,'slopeGB/s',gb,'offset',d,'model_ms',MODEL/1e6/gb,'with offset',d+MODEL/1e6/gb)
    ids=lambda s:re.findall(r'^step=\d+ token=(\d+)',s,re.M)
    ref=ids(checked('single_long_t'))[:65]
    assert len(ref)==65
    controls=[]
    for suffix in 'ab':
        s=checked('stream_control_'+suffix)
        assert 'loading pick4' in s and 'prefill_graph=pf6 ' in s and 'layers=28 calls=1' in s
        assert 'npu_selection=1 diagnostic_logits=0' in s and ids(s)==ref
        controls.append(float(re.search(r'wall64_ms=([\d.]+)',s)[1]))
    print('controls',*[64000/x for x in controls],128000/sum(controls))
    data=json.loads((D/'tuning.json').read_text())['benchmarks']['pick_text']
    for target in [100,105,110,115,120]:
        ms=1000/target
        print(target,'required GB/s',target*MODEL/1e9,'cut ms',data['mean_ms']-ms,'change %',100*(target/data['tps']-1))
if __name__=='__main__':main()
