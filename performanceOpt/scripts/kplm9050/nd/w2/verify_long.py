"""Extra full-length numerical runs, independent of the time-only batches."""
import json, re
from summarize import D,RUNS,hashes,read_run,MODES,REF

def verify():
    assert __debug__
    d=RUNS/'verifylong'
    meta=json.loads((RUNS/'summary.json').read_text())
    assert meta['complete'] and hashes(d/'common.sha256')==meta['common_sha256']
    assert (d/'settings').read_bytes()==(RUNS/'verifylong.plan').read_bytes()
    cases={}
    for line in (d/'settings').read_text().splitlines():
        tag,model,mode,n,kind=line.split()
        assert kind=='kv' and tag==model+'_'+mode[0] and int(n)==MODES[mode][-1] and tag not in cases
        assert hashes(d/(model+'.sha256'))==hashes(D/model/'SHA256SUMS')
        assert hashes(d/(model+'.features'))['vit_phone.bin']==meta['vision_sha256']
        rec=read_run(d,line.split())
        s=(d/(tag+'.log')).read_text()
        ports=re.findall(r'^ports 58->29 bytes (.*)$',s,re.M)
        assert len(ports)==2 and all(p.split()[30:58]==[str(7667712 if model in REF else 15335424)]*28 for p in ports)
        cases[tag]=rec
    assert len(cases)==8
    records=[]
    for model,ref in REF.items():
        for mode in ('text','image'):
            key='_'+mode[0]
            x=cases[model+key]
            y=cases[ref+key]
            assert x['tokens']==y['tokens'] and x['kv_sha256']==y['kv_sha256']
            for i in range(3):
                p=RUNS/'long'/(model+key+str(i)+'.log')
                assert [int(t) for t in re.findall(r'^step=\d+ token=(\d+)',p.read_text(),re.M)]==x['tokens']
            records.append(dict(model=model,ref=ref,mode=mode,identical_tokens_including_first=len(x['tokens']),
                unique_ids=len(set(x['tokens'])),matching_timed_rounds=3,identical_full_kv_sha256=x['kv_sha256']))
            print(model,mode,len(x['tokens']),'tokens, 3 timed runs and complete KV verified')
    (RUNS/'long_checks.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':verify()
