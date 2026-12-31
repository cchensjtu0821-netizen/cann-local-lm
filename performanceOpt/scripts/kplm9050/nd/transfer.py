"""Lossless OMC transport. Regenerate only byte-identical weight ranges and verify."""
import os,sys,hashlib,json,struct,zlib,mmap
from pathlib import Path
from layout import weights
def encode(name,start,depth,head,external=0):
    from stack import plan
    root=Path('/home/admin/kplm_random_1b/ndbuild')
    base=root/name
    shared_head='w28_head_q:84480,384' in base.with_suffix('.args').read_text()
    digest=base.with_suffix('.ok').read_text().split()[0]
    with base.with_suffix('.omc').open('rb') as f:
        data=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        assert hashlib.sha256(data).hexdigest()==digest
        spans=[];hint=0
        for layer,key in ([(28,'head')] if depth==0 else plan(start,depth,head)):
            for j,a in enumerate(weights(layer,key)):
                if j==0 and (layer<start+external or (layer==28 and shared_head)):continue
                b=a.tobytes()
                off=data.find(b[:128],hint)
                if off<0:off=data.find(b[:128])
                assert off>=0 and data[off:off+len(b)]==b,(layer,key,j)
                spans.append((off,len(b),layer,key,j));hint=off+len(b)
                # OMG can materialize one copy per consumer even when the ONNX
                # initializer is shared. Preserve and record every exact copy.
                if key=='head' and j==0:
                    pos=data.find(b[:128])
                    while pos>=0:
                        if pos!=off and data[pos:pos+len(b)]==b:
                            spans.append((pos,len(b),layer,key,j))
                        pos=data.find(b[:128],pos+len(b))
        tail=0;payload=bytearray()
        spans.sort()
        for off,size,*_ in spans:
            assert off>=tail
            payload.extend(data[tail:off]);tail=off+size
        payload.extend(data[tail:])
        info=dict(sha256=digest,spans=spans,size=len(data),start=start,depth=depth,head=head,external=external,
                  graph=base.with_suffix('.json').read_text(),log=base.with_suffix('.log').read_text(errors='replace'))
        info['shared_head']=shared_head
        meta=json.dumps(info).encode()
        sys.stdout.buffer.write(zlib.compress(struct.pack('<I',len(meta))+meta+payload,3))
def decode(name):
    d=Path('models');d.mkdir(exist_ok=True)
    buf=zlib.decompress(sys.stdin.buffer.read());l=struct.unpack('<I',buf[:4])[0]
    info=json.loads(buf[4:4+l]);src=4+l;prev=None
    log=info.pop('log');g=info.pop('graph')
    assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in log and 'NPUCL' in g and 'CPUCL' not in g
    tmp=d/(name+'.tmp')
    with tmp.open('wb') as f:
        for off,size,i,k,j in info['spans']:
            n=off-f.tell();assert n>=0
            f.write(buf[src:src+n]);src+=n
            if prev!=(i,k):w=weights(i,k);prev=(i,k)
            assert w[j].nbytes==size
            f.write(w[j].tobytes())
        f.write(buf[src:])
    with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
    assert tmp.stat().st_size==info['size']
    tmp.replace(d/(name+'.omc'))
    for ext,data in [('log',log),('json',g),('info',json.dumps(info,indent=2)),('ok',info['sha256']+'  '+name+'.omc\n')]:
        (d/(name+'.'+ext)).write_text(data)
    print(name,'verified',info['size'],'bytes',len(info['spans']),'exact ranges')
if __name__=='__main__':
    if sys.argv[1]=='encode':encode(sys.argv[2],*map(int,sys.argv[3:]))
    else:decode(sys.argv[2])
