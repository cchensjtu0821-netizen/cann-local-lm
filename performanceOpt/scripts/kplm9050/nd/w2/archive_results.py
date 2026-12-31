"""Create and validate a portable evidence bundle without the model or any credentials."""
import sys, json, subprocess, hashlib, zipfile, tempfile, os
from pathlib import Path
D=Path(__file__).resolve().parent
nd=D.parent
def put(items):
    files=set()
    for i in items:
        assert i.is_file() and not i.is_symlink(), i
        assert i.suffix not in ('.pem','.key','.env','.pth','.omc','.zip')
        files.add(i)
    return files
def main():
    tests=['mix','mixref','sym2','symref']
    summary=json.loads((D/'runs/summary.json').read_text())
    assert summary['complete']
    files=put(nd/f for f in ('PIPELINE.md head_pick.cpp head_merge.cpp cube_static.cpp cube.cpp pf_bank_opt.cpp '
              'gqa_static.cpp norm_static.cpp swi_static.cpp layout.py vec.h register.py transfer.py stack.py '
              'run.c nd.h compile.sh compile_kernel.sh bounded.py').split())
    files |= put(D/f for f in ('RESULTS.md comparison.json quant.py quant_summary.json sym/quant_sym.py sym/quant_summary.json '
              'ref_mix.py compare_mix.py unsigned.py kernels.py template.py export.py mix_export.py '
              'runner.sh build.sh bench.sh package_phone.py run_phone.sh summarize.py verify_long.py '
              'archive_results.py kirin9050_w8_w2_w4_phone.zip.sha256 probes/twob2.bin').split())
    files |= put([p for p in (D/'generated').glob('*.cpp')])
    for model in summary['graphs']:
        files |= put(nd/'models'/(model+'.'+ext) for ext in ('log','ok','info','json'))
    for model in tests:
        files |= put([D/model/x for x in ['SHA256SUMS','manifest.json']])
        files |= put((D/model/'check').glob('*.*'))
    for sub in ['sym/ref_mix','ref_mix']:
        files |= put((D/sub).glob('*.bin'))
        files |= put([D/sub/'summary.json'])
    for batch in ('verify32','short','long','verifylong'):
        files |= put([D/'runs'/(batch+'.plan')])
        files |= put((D/'runs'/batch).iterdir())
    files |= put(D/'runs'/x for x in ('metrics.csv','summary.json','long_checks.json'))
    files |= put((D/'release_logs').glob('*.*'))
    files |= put(D/'vision'/x for x in ('vit8.c build.sh quant_vit.py verify_rows.py verify_vit8.py '
        'phone1.log phone2.log phone3.log audit.log vit8_phone.bin vit8_weights.json vit8_rows.bin '
        'vit8_audit_features.bin vit8_phone_check.json vit8_rows_check.json vit8_reference.bin').split())
    file=D/'kirin9050_mixed_evidence.zip'
    hashes={}
    with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files):
            rel=p.relative_to(nd).as_posix()
            raw=p.read_bytes()
            hashes[rel]=hashlib.sha256(raw).hexdigest()
            z.writestr(rel,raw)
        z.writestr('SHA256SUMS',''.join(h+'  '+n+'\n' for n,h in hashes.items()))
    with tempfile.TemporaryDirectory(dir=nd/'rechecks') as tmp:
        with zipfile.ZipFile(file) as z:
            z.extractall(tmp)
        for args in [['summarize.py','--strict'],['verify_long.py'],
                   ['compare_mix.py',*[x+'/check' for x in tests],'--require-pairs','--json','comparison.json']]:
            subprocess.run([sys.executable,'-B',*args],cwd=Path(tmp)/'w2',check=True,stdout=subprocess.DEVNULL)
        for n,h in hashes.items():
            assert hashlib.sha256((Path(tmp)/n).read_bytes()).hexdigest()==h,n
    print('Verified',len(hashes),'files, recalculated metrics and comparisons, archive bytes',file.stat().st_size)
if __name__=='__main__':main()
