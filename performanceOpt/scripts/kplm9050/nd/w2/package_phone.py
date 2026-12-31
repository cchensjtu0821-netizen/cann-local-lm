"""Standalone phone test: no old weights, model cache, or network needed."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,hashlib,sys,os
D=Path(__file__).resolve().parent
def pack():
    root=D.parents[2]
    files={'nd/'+f:D/'sym2'/f for f in ('banks.bin','dec.omc','pf6.omc','pf14.omc')}
    files.update({'nd/run2':D/'run2','vit8':D/'vision/vit8','vit8.bin':D/'vision/vit8.bin',
        'pixels.f32':root/'pixels.f32','emb84480.bin':root/'emb84480.bin','run_phone.sh':D/'run_phone.sh'})
    manifest=json.loads((D/'sym2/manifest.json').read_text())
    for file in files.values():
        if file.name in manifest:
            with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==manifest[file.name]['sha256']
    out=D/'kirin9050_w8_w2_w4_phone.zip'
    checks={}
    with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:
        for name,p in files.items():
            with p.open('rb') as f:checks[name]=hashlib.file_digest(f,'sha256').hexdigest()
            z.write(p,name)
        z.writestr("SHA256SUMS","".join(h+"  "+n+"\n" for n,h in checks.items()))
        z.writestr("README.txt", """Kirin 9050 · NCH-1B · random checkpoint · batch 1 · vocabulary 84480
Unpack into a fresh writable directory under /data/local/tmp on the phone.
Use the device shell from that directory. The benchmark runs without a network.
    sha256sum -c SHA256SUMS
    sh run_phone.sh text 192
    sh run_phone.sh image 160
The text request uses seven fixed token IDs. Image mode runs a synthetic 512x512
image through a CPU W8A8 ViT and then uses its 64 visual vectors plus seven IDs.
Image mode writes vit_phone.bin. The 28 W2A8 layers and original W4A8 lm_head
run in one NPU decode graph with fallback disabled. The prompt prefix uses
a separate 6- or 14-position graph. KV capacity is 256. For decode throughput
divide 1000 times the number of steps by the log's wall<N>_ms value.
No generated text or accuracy claim is implied by this random checkpoint.
""")
    with zipfile.ZipFile(out) as z:
        for name,h in checks.items():
            with z.open(name) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    with out.open('rb') as f:s=hashlib.file_digest(f,'sha256').hexdigest()
    out.with_suffix('.zip.sha256').write_text(s+'  '+out.name+'\n')
    print('verified',out,out.stat().st_size,s)
if __name__=='__main__':pack()
