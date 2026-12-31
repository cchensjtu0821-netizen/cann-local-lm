"""Reorder the previous W8 weights losslessly for 9050 Cube. Store one set per layer."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'vision'))
import quant_vit as v
def transform():
    out=D/'assets'
    out.mkdir(exist_ok=True)
    records=[]
    def write(f,name,x):
        b=np.ascontiguousarray(x).tobytes()
        assert len(b)%32==0
        records.append(dict(layer_file=f.name.split('/')[-1],tensor=name,offset=f.tell(),size=len(b),
                            sha256=hashlib.sha256(b).hexdigest()))
        f.write(b)
    with v.WEIGHTS.open('rb') as f:
        assert f.read(64)==v.HEADER
        parts={}
        for name,k,n in v.layout():
            if k:
                src=np.fromfile(f,'i1',k*n).reshape(n//8,k//4,8,4)
                q=src.transpose(1,3,0,2).reshape(k,n)
                dest=np.ascontiguousarray(q.T.reshape(n//256,256,k//128,4,32).transpose(0,2,3,1,4))
                assert np.array_equal(dest.transpose(0,3,1,2,4).reshape(n,k),q.T)
                aux=np.fromfile(f,'<f4',2*n).astype('<f2')
                assert np.isfinite(aux).all() and aux[:n].min()>0
                parts[name]=[dest,aux]
            else:
                data=np.fromfile(f,'<f4',n).astype('<f2')
                assert np.isfinite(data).all()
                parts[name]=data
        assert not f.read()
    def projection(f,name):
        write(f,name+'_s8',parts[name][0]);write(f,name+'_params',parts[name][1])
    with (out/'patch.bin').open('wb') as f:
        projection(f,'patch');write(f,'pos',parts['position'])
    for i in range(12):
        p=f'block{i}.'
        with (out/f'b{i:02d}.bin').open('wb') as f:
            write(f,p+'ln1',parts[p+'norms'][:1536])
            projection(f,p+'qkv');projection(f,p+'out')
            write(f,p+'ln2',parts[p+'norms'][1536:])
            projection(f,p+'fc1');projection(f,p+'fc2')
    with (out/'bridge.bin').open('wb') as f:
        write(f,'post',parts['post_norm']);write(f,'ln',parts['bridge.norm'])
        projection(f,'bridge.fc1');projection(f,'bridge.fc2')
    assert sum(x['size'] for x in records if x['tensor'].endswith('_s8'))==106758144
    (D/'layout.json').write_text(json.dumps(records,indent=2)+'\n')
    print('verified W8 projection count',sum(x['tensor'].endswith('_s8') for x in records))
if __name__=='__main__':transform()
