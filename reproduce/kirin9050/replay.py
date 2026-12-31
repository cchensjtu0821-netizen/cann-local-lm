"""Offline audit, archive verification, phone staging and per-round log checks. Python 3.11+."""
import argparse,hashlib,json,os,re,subprocess,sys,zipfile
from pathlib import Path
from statistics import mean
BASE=Path(__file__).resolve().parent
ND=BASE.parents[1]/'performanceOpt/scripts/kplm9050/nd'
VN=ND/'w2/vn'
def expect(ok,msg):
    if not ok:raise ValueError(msg)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p):
    row=json.loads((BASE/'assets.json').read_text())['files'][p.name]
    expect(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],str(p)+' size/hash')
    print('verified',p.name,flush=True)
def unpack(p,d):
    verify(p)
    with zipfile.ZipFile(p) as z:
        names=z.namelist()
        expect(len(names)==len(set(names)) and all((d/n).resolve().is_relative_to(d.resolve()) for n in names),'unsafe paths')
        d.mkdir(parents=True,exist_ok=False)
        z.extractall(d)
def phone(p,d):
    unpack(p,d)
    s=(d/'SHA256SUMS').read_text()
    expect(s==(VN/'SHA256SUMS').read_text(),'deployment manifest does not match tag')
    files={n:h for h,n in (x.split() for x in s.splitlines())}
    expect(len(files)==29 and all(sha(d/n)==h for n,h in files.items()),'phone payload')
    expect({str(x.relative_to(d)) for x in d.rglob('*') if x.is_file()}==set(files)|{'SHA256SUMS','README.txt'},'extra files')
    print('PASS 29 files, 6 OMC. Validated directory:',d)
def audit(p,d):
    unpack(p,d)
    root=d/'nd/w2/vn'
    for script in ('../decopt/report.py','verify_release.py','joint_metrics.py'):
        subprocess.run([sys.executable,'-B',script],check=True,cwd=root)
    actual=json.loads((root/'final_metrics.json').read_text())
    ref=json.loads((VN/'final_metrics.json').read_text())
    expect(actual.keys()==ref.keys(),'groups')
    for k,v in actual.items():
        for f in ['steps','n','pooled_tps','p95_ms']:
            expect(abs(v[f]-ref[k][f])<1e-6,k+' '+f)
    formal=[v for k,v in actual.items() if k.startswith(('text_','image_'))]
    expect(sum(v['n'] for v in formal)==44 and sum(v['steps']*v['n'] for v in formal)==7220,'trial count')
    print('PASS 44 trials / 7220 decode steps')
def checklog(mode,n,paths):
    gold=json.loads((BASE/'tokens.json').read_text())[mode]
    expect(1<=n<len(gold),'steps out of range')
    rows=[];times=[]
    for p in paths:
        s=p.read_text().replace('\r','')
        markers=['selected HIAI_F','strict: NPU only, fallback disabled, requested mode=4 band=0',
          'priority=3','affinity=4000 rc=0','layers=28 calls=1','head_in_graph=1','PASS','rc=0',
          'npu_selection=1 diagnostic_logits=0','pf6_calls=1 tail=1' if mode=='text' else 'pf14_calls=5 tail=1']
        if mode=='image':markers+=['graphs=14 executors=3','visual_source=bridge_tensor','audit=0 complete=1']
        expect(all(m in s for m in markers) and s.count('selected HIAI_F')==1 and re.search(r'^PASS\nrc=0(?:\n|$)',s,re.M),str(p)+' execution markers')
        seq=re.findall(r'^step=(\d+) token=(\d+) total_ms=([\d.]+)',s,re.M)
        expect([(int(i),int(t)) for i,t,_ in seq]==list(enumerate(gold[:n+1])),str(p)+' token mismatch')
        prompt=7 if mode=='text' else 71
        pf,wall=map(float,re.search(rf'prompt={prompt} prefill_ms=([\d.]+) wall{n}_ms=([\d.]+)',s).groups())
        elapsed=[float(r[2]) for r in seq[1:]]
        expect(wall>0 and abs(sum(elapsed)-wall)<max(2,wall*.005) and abs(pf-float(seq[0][2]))<.001,'timing mismatch')
        ttft=float(re.search(r'monotonic_begin_ms=([\d.]+)',s)[1])-float(re.search(r'launch_ms=([\d.]+)',s)[1])
        expect(ttft>=pf>0,'invalid TTFT')
        rows.append([wall,pf,ttft]);times+=elapsed
    wall,pf,ttft=map(mean,zip(*rows))
    times.sort();idx=(len(times)-1)*.95;i=int(idx)
    p95=times[i]+(times[min(i+1,len(times)-1)]-times[i])*(idx-i)
    print(json.dumps(dict(mode=mode,steps=n,rounds=len(paths),pooled_tps=1000*n/wall,p95_ms=p95,prefill_ms=pf,ttft_ms=ttft),indent=2))
def main():
    if sys.flags.optimize:sys.exit("Run without -O or PYTHONOPTIMIZE")
    p=argparse.ArgumentParser(description=__doc__);ops=p.add_subparsers(dest='action',required=True)
    for action in ('phone','audit'):
        a=ops.add_parser(action);a.add_argument('archive',type=Path);a.add_argument('dest',type=Path)
    a=ops.add_parser('verify');a.add_argument('assets',nargs='+',type=Path)
    a=ops.add_parser('logs');a.add_argument('mode',choices=['text','image']);a.add_argument('steps',type=int);a.add_argument('paths',nargs='+',type=Path)
    r=p.parse_args()
    if r.action=='verify':
        for f in r.assets:verify(f)
    elif r.action=='logs':checklog(r.mode,r.steps,r.paths)
    elif r.action=='phone':phone(r.archive,r.dest)
    else:audit(r.archive,r.dest)
if __name__=='__main__':main()
