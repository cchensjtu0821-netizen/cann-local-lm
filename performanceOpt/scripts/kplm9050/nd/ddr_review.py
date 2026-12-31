"""Offline verification of the CMM-AL10 read-only bandwidth experiment. Python 3.10+."""
import csv, json, re, statistics, hashlib
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
B=D/'bandwidth'
CAP=519045120
W=509718528
if not __debug__:raise RuntimeError('Run without -O')
def log(tag):
    s=(B/(tag+'.log')).read_text()
    assert s.rstrip().endswith('PASS\nrc=0'),tag
    if 'cpu' not in tag:
        assert 'selected HIAI_F' in s and 'strict: NPU only, fallback disabled' in s
    return s
def lines(tag,key):
    return [dict(pair.split('=',1) for pair in ln.split() if '=' in pair) for ln in log(tag).splitlines() if ln.startswith(key)]
def close(a,b):
    assert abs(a-b)<.001,(a,b)
def div(bytes_,ms):
    return bytes_/ms/1e6
def avg(batch):
    dur,cpu,npu=map(sum,zip(*batch))
    return dict(rounds=len(batch),milliseconds=dur,cpu_GBs=div(cpu,dur),npu_GBs=div(npu,dur),
                total_GBs=div(cpu+npu,dur),max_round_GBs=max(div(x+y,t) for t,x,y in batch))
assert hashlib.sha256((D/'models/ddrreada.omc').read_bytes()).hexdigest()==(D/'models/ddrreada.ok').read_text().split()[0]
assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in (D/'models/ddrreada.log').read_text()
out={}
cpu={}
for tag in ['ddr_cpu_a','ddr_cpu_b']:
    meta,=lines(tag,'read bytes=')
    size=int(meta['bytes'])
    assert size in (384*2**20,512*2**20)
    raw=lines(tag,'samples ')
    res=lines(tag,'result ')
    assert len(raw)==len(res)==10
    for x,y in zip(raw,res):
        assert all(x[k]==y[k] for k in ('threads','pf')) and y['verified']=='1'
        samples=list(map(float,x['ms'].split(',')))
        assert len(samples)==int(y['rounds'])==15
        z=avg([(t,size,0) for t in samples])
        close(z['total_GBs'],float(y['mean_GBs']))
        cpu[f"{size//2**20}MiB_{x['threads']}threads_pf{x['pf']}"]=z
out['cpu']=cpu
npu=defaultdict(list)
for tag,loops,rows in [('ddr_npu_a',12,80),('ddr_npu_sustain',128,5)]:
    data=lines(tag,'group=')
    assert len(data)==rows
    for row in data:
        t=float(row['end'])-float(row['start'])
        n=int(row['loops'])
        size=int(row['bytes'])
        assert row['verified']=='1' and n==loops and size*int(row['frac'])==CAP
        close(div(size*n,t),float(row['GBs']))
        k=f"{row['kb']}KiB_stride{row['stride']}_fraction1of{row['frac']}" if loops==12 else 'sustained'
        npu[k].append((t,0,size*n))
assert len(npu)==17 and all(len(v)==5 for v in npu.values())
out['npu']={key:avg(v) for key,v in npu.items()}
bus=defaultdict(list)
for tag,n in [('ddr_bus_a',48),('ddr_bus_b',64)]:
    rows=lines(tag,'round=')
    assert len(rows)==15
    for r in rows:
        t=float(r['end'])-float(r['begin'])
        x,y=int(r['cpu_bytes']),int(r['npu_bytes'])
        assert int(r['loops'])==n and y==n*CAP and x%524288==0 and r['verified']=='1'
        close(div(x+y,t),float(r['total_GBs']))
        bus[int(r['threads'])].append((t,x,y))
out['shared']={k:avg(v) for k,v in sorted(bus.items())}
assert len(bus[8])==6
decoded=log('ddr_decode')
assert 'layers=28 calls=1' in decoded and 'loading pick4' in decoded and 'prefill_graph=pf6' in decoded
tokens=lambda s:re.findall(r'^step=([0-9]+) token=(\d+)',s,re.M)
assert tokens(decoded)==tokens((D/'results/single_long_t.log').read_text()) and len(tokens(decoded))==193
span,=lines('ddr_decode','monotonic_begin_ms=')
lo,hi=float(span['monotonic_begin_ms']),float(span['monotonic_end_ms'])
close(hi-lo,float(re.search(r'wall192_ms=([\d.]+)',decoded)[1]))
freq=defaultdict(list)
pairs=set()
total=stable=0
for key in ['ddr_decode','ddr_cpu_b','ddr_npu_a','ddr_bus_a','ddr_bus_b']:
    with (B/(key+'.csv')).open() as f:
        for row in csv.DictReader(f):
            total+=1
            mhz=int(row['ddr_hz'])//1000000
            if row['ddr_hz']==row['check_ddr_hz']:
                stable+=1
                assert int(row['qos'])==mhz*16*int(row['util'])//100
                pairs.add((mhz,int(row['qos'])))
            if key=='ddr_decode' and lo<=float(row['ms'])<=hi:
                freq['ddr'].append(mhz)
                freq['npu'].append(int(row['npu_hz'])//1000000)
                assert int(row['dump_ddr_khz'])==4800000
assert len(freq['ddr'])==145 and set(freq['ddr'])=={4800} and set(freq['npu'])=={1250}
out['ddr_fields']=dict(total=total,stable=stable,observed=sorted(pairs),config_peak_GBs=4800*16/1000)
out['single_decode']=dict(steps=192,tokens_per_s=192000/(hi-lo),logical_GBs=div(192*W,hi-lo),
                          in_window=len(freq['ddr']),ddr_MHz=max(freq['ddr']),npu_MHz=max(freq['npu']),target_GBs=W*120/1e9)
(B/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
for k in ('cpu','npu','shared'):
    best=max(out[k],key=lambda i:out[k][i]['total_GBs'])
    print(k,best,out[k][best])
print('sustained',out['npu']['sustained'])
print(out['ddr_fields'],out['single_decode'])
