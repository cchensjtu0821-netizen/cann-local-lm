"""Create a disposable host layout for the runtime or synthetic visual encoder."""
import argparse,shutil,sys,os,subprocess
from pathlib import Path
from replay import BASE,ND,VN,sha,expect
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--zig',type=Path,help='absolute path to the Zig 0.14.1 executable')
    p.add_argument('--vision',action='store_true')
    a=p.parse_args()
    if not (a.zig or a.vision):p.error('pass --zig or --vision')
    if sys.flags.optimize:sys.exit("Keep assertions enabled")
    root=a.root.resolve()
    root.mkdir(parents=True,exist_ok=False)
    full=root/'kplm_random_1b/full'
    shutil.copytree(BASE/'seed/full',full)
    nd=full/'speed90/nd'
    shutil.copytree(ND,nd,ignore=shutil.ignore_patterns('__pycache__'))
    w=nd/'w2';v=w/'vn'
    want={n:h for h,n in (x.split() for x in (VN/'SHA256SUMS').read_text().splitlines())}
    def run(*argv):subprocess.run(list(map(str,argv)),check=True,cwd=full)
    if a.zig:
        z=root/'.harmony-tools/cross/ziglang'
        z.parent.mkdir(parents=True)
        expect(a.zig.resolve().name=='zig','path should point to zig')
        z.symlink_to(a.zig.resolve().parent,target_is_directory=True)
        run('bash','speed90/nd/w2/runner.sh')
        run(sys.executable,'-B',v/'integrate.py')
        for n in ['joint','vision','stamp']:run('bash','dyn.sh','speed90/nd/w2/vn/'+n)
        for n,path in [('nd/run2',w/'run2'),('nd/joint',v/'joint'),('vision',v/'vision'),('nd/stamp',v/'stamp')]:
            print(n,sha(path),'matches release' if sha(path)==want[n] else 'DIFFERS: revalidate on device before using')
    if a.vision:
        import torch
        torch.manual_seed(20261230)
        torch.set_num_threads(4)
        torch.randn(1,3,512,512).numpy().tofile(full/'pixels.f32')
        expect(sha(full/'pixels.f32')==want['pixels.f32'],'pixel RNG drift')
        for script in [full/'export_vision.py',w/'vision/quant_vit.py',v/'prepare.py']:
            run(sys.executable,'-B',script)
        for n,h in want.items():
            if n.startswith('assets/'):expect(sha(v/n)==h,n)
        print('PASS all 14 visual weight files')
if __name__=='__main__':main()
