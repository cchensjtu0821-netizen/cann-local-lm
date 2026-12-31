"""Bind signed W2 values and FP16 scales to verified copies of the 9050 templates."""
import hashlib, json, sys
import numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent
M = D.parent / 'models'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def expand(raw):
    """Sign-extend four little-endian 2-bit elements to two nibble pairs."""
    b=np.arange(256,dtype=np.uint8)
    v=[(((b>>i)&3)^2).astype(np.int16)-2 for i in (0,2,4,6)]
    lut=np.stack([(v[j]&15)|((v[j+1]&15)<<4) for j in (0,2)],axis=1).astype('u1')
    for j in range(4):
        out=lut[:,j//2] >> (4*(j%2))
        assert np.array_equal(((out&15)^8).astype(np.int16)-8,v[j])
    return lut[np.frombuffer(raw,'u1')].tobytes()

def main(mode):
    assert mode in ('ref4','pack2','plane2','u2')
    dest=D/mode
    dest.mkdir(exist_ok=True)
    report=json.loads((D/'quant_summary.json').read_text())
    for name,rec in report['files'].items():
        p=D/name
        assert p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256']
    mats={(m['layer'],m['key']):m for m in report['matrices']}
    assert len(mats)==113
    s=(D/'scales.bin').read_bytes()
    head=(D/'head.i2').read_bytes()
    def convert(b):
        if mode=='ref4':return expand(b)
        if mode=='pack2':return b
        if mode=='u2':return (np.frombuffer(b,'u1')^0xaa).tobytes()
        x=np.frombuffer(b,'u1')
        z=np.stack([((x>>j)&3)^2 for j in (0,2,4,6)],axis=-1).reshape(-1,4,64)
        q=z[:,0]|(z[:,1]<<2)|(z[:,2]<<4)|(z[:,3]<<6)
        for j in range(4):assert np.array_equal((q>>(2*j))&3,z[:,j])
        return q.tobytes()
    with (D/'banks.i2').open('rb') as f, (dest/'banks.bin').open('wb') as out:
        for i in range(28):
            row=f.read(7667712)
            assert len(row)==7667712
            out.write(convert(row))
        assert not f.read()
    h=convert(head)
    record={'banks.bin':{'sha256':sha(dest/'banks.bin'),'bytes':(dest/'banks.bin').stat().st_size}}
    mapping={'pick4':'dec','picktrace':'trace','opt6':'pf6','opt14':'pf14'}
    if mode!='ref4':mapping=json.loads((dest/'templates.json').read_text())
    for src,target in mapping.items():
        ext=M/src
        meta=json.loads(ext.with_suffix('.info').read_text())
        assert sha(ext.with_suffix('.omc'))==meta['sha256']==ext.with_suffix('.ok').read_text().split()[0]
        assert 'partition type NPU:1, CPU:0, GPU:0, ISP:0' in ext.with_suffix('.log').read_text()
        buf=bytearray(ext.with_suffix('.omc').read_bytes())
        seen=set()
        end=0
        for offset,count,i,key,typ in meta['spans']:
            assert end<=offset and offset+count<=len(buf)
            end=offset+count
            m=mats[i,key]
            if typ==1:
                assert count==m['groups']*2
                k=m['scale_offset_bytes']
                sub=s[k:k+count]
            else:
                assert typ==0 and i==28 and key=='head'
                sub=h
            assert len(sub)==count
            assert (i,key,typ) not in seen
            seen.add((i,key,typ))
            buf[offset:end]=sub
        assert len(seen)==(114 if target in ('dec','trace') else 112)
        assert len(buf)==meta['size']
        file=dest/(target+'.omc')
        file.write_bytes(buf)
        record[file.name]=dict(bytes=len(buf),sha256=sha(file),template=src,template_sha256=meta['sha256'],replaced_spans=len(seen))
    (dest/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    (dest/'SHA256SUMS').write_text(''.join(m['sha256']+'  '+n+'\n' for n,m in record.items()))
    print(mode, [(k,v['bytes']) for k,v in record.items()])
if __name__=='__main__':
    main(sys.argv[1])
