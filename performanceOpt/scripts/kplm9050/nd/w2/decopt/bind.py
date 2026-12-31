"""Transplant the audited W2 scales into a new decoder, requiring the unchanged W4 head."""
from pathlib import Path
import hashlib,json,sys
D=Path(__file__).resolve().parent
M=D.parents[1]/'models'
B=D.parent/'sym2'
def sha(b):return hashlib.sha256(b).hexdigest()
def bind(tag):
    name='w2s'+tag
    peer='trace' if tag.endswith('trace') else 'dec'
    original=json.loads((B/'manifest.json').read_text())[peer+'.omc']
    prev=(B/(peer+'.omc')).read_bytes()
    assert sha(prev)==original['sha256']
    old=json.loads((M/(original['template']+'.info')).read_text())
    meta=json.loads((M/(name+'.info')).read_text())
    buf=bytearray((M/(name+'.omc')).read_bytes())
    assert sha(buf)==meta['sha256']==(M/(name+'.ok')).read_text().split()[0]
    spans={(layer,key,kind):prev[a:a+n] for a,n,layer,key,kind in old['spans']}
    assert len(spans)==len(meta['spans'])==114
    assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in (M/(name+'.log')).read_text()
    for a,n,layer,key,kind in meta['spans']:
        data=spans.pop((layer,key,kind))
        assert len(data)==n
        if layer==28:assert data==buf[a:a+n]
        else:
            assert kind==1
            buf[a:a+n]=data
    assert not spans
    (D/(tag+'.omc')).write_bytes(buf)
    (D/(tag+'.ok')).write_text(sha(buf)+'  '+tag+'.omc\n')
    print(tag,len(buf),sha(buf))
for tag in sys.argv[1:]:bind(tag)
