"""Deploy to a new HarmonyOS directory, require NPU-only dispatch and compare every output ID."""
from pathlib import Path
import argparse,subprocess,uuid,shutil,os
from replay import VN,sha,checklog,expect
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('logs',type=Path)
    p.add_argument('--hdc',default=os.environ.get('HDC','hdc'))
    p.add_argument('--target',default=os.environ.get('TARGET'))
    p.add_argument('--suite',choices=['smoke','long','formal'],default='smoke')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    sums=(VN/'SHA256SUMS').read_text()
    expect((a.directory/'SHA256SUMS').read_text()==sums,'wrong release')
    files=[s.split()[1] for s in sums.splitlines()]
    for line in sums.splitlines():
        h,n=line.split()
        expect(sha(a.directory/n)==h,n)
    cases=[]
    if a.suite=='smoke':cases=[('text',2),('image',2)]
    if a.suite in ('formal','long'):
        for steps in ([(64,64),(192,160)] if a.suite=='formal' else [(192,160)]):
            for i in range(6):
                pair=list(zip(('text','image'),steps))
                cases+=pair[::-1] if i%2 else pair
        if a.suite=='formal':cases += [('image',185)]*10+[('text',249)]*10
    print('files',len(files),'rounds',len(cases),'steps',sum(n for _,n in cases))
    if a.dry_run:return
    if not a.target:p.error('set TARGET to one authorized device from hdc list targets')
    def hdc(*cmd):
        return subprocess.run([a.hdc,'-t',a.target,*cmd],capture_output=True,text=True,check=True,timeout=300).stdout.replace('\r','')
    dest='/data/local/tmp/kirin9050_'+uuid.uuid4().hex[:12]
    a.logs.mkdir(parents=True,exist_ok=False)
    (a.logs/'device_dir.txt').write_text(dest+'\n')
    print('phone directory',dest,flush=True)
    expect('CREATED' in hdc('shell',f'mkdir {dest} && mkdir {dest}/assets {dest}/nd && echo CREATED'),'device mkdir')
    for n in files+['SHA256SUMS']:
        hdc('file','send',str((a.directory/n).resolve()),dest+'/'+n)
    checks=hdc('shell',f'cd {dest} && sha256sum -c SHA256SUMS && echo VERIFIED')
    (a.logs/'checks.log').write_text(checks)
    expect('VERIFIED' in checks and all(n+': OK' in checks for n in files),'device hashes')
    groups={}
    for mode,n in cases:
        g=groups.setdefault((mode,n),[])
        path=a.logs/f'{mode}_{n}_{len(g)+1:02}.log'
        result=hdc('shell',f'cd {dest} && sh run_npu.sh {mode} {n}; code=$?; echo rc=$code')
        path.write_text(result)
        checklog(mode,n,[path])
        g.append(path)
    for (mode,n),group in groups.items():checklog(mode,n,group)
if __name__=='__main__':main()
