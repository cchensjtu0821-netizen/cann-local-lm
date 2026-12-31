"""Re-create the reference ZIP with rebuilt payloads and the original SDK-compiled vision graphs/runners."""
from pathlib import Path
import argparse,hashlib,zipfile
from replay import expect,verify,sha
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['original','bound','quant','build','out']:p.add_argument(n,type=Path)
    a=p.parse_args()
    verify(a.original)
    v=a.build/'kplm_random_1b/full/speed90/nd/w2/vn'
    override={'nd/'+n:a.bound/n for n in ['banks.bin','dec.omc','pf6.omc','pf14.omc']}
    override.update({'assets/'+f.name:f for f in (v/'assets').glob('*.bin')})
    override['pixels.f32']=a.build/'kplm_random_1b/full/pixels.f32'
    override['emb84480.bin']=a.quant/'emb84480.bin'
    expect(len(override)==20,'missing regenerated inputs')
    with zipfile.ZipFile(a.original) as src,zipfile.ZipFile(a.out,'x') as out:
        entries=src.infolist()
        expect(set(override)<=set(src.namelist()),'unexpected payload')
        for info in entries:
            name=info.filename
            if name in override:
                with src.open(name) as f:expect(hashlib.file_digest(f,'sha256').hexdigest()==sha(override[name]),name)
                payload=override[name].read_bytes()
            else:payload=src.read(name)
            out.writestr(info,payload)
    expect(sha(a.out)==sha(a.original),'ZIP packaging differs')
    print('PASS',sha(a.out),'20 regenerated files. Three vision graphs, four executables, two shell scripts, README and manifest retained.')
if __name__=='__main__':main()
