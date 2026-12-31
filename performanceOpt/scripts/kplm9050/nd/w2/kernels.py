"""Prepare isolated W2 GEMV, output head and prompt kernels from tested sources."""
from pathlib import Path
import sys
import unsigned
D=Path(__file__).resolve().parent
root=D.parent
def read(name):return (root/name).read_text()
def make(kind):
    if kind=='cube':
        s=read('cube_static.cpp').replace('kplm_w4_gemv','kplm_bank')
        s=s.replace('(__gm__ int8_t*)packed','((__gm__ int8_t*)packed)+(k==5120?11403264:(n==3072?0:(n==1536?2359296:3538944)))')
    elif kind=='head':
        s=read('head_pick.cpp')
    elif kind=='prefill':
        s=read('cube.cpp').split('extern "C"')[0]+read('pf_bank_opt.cpp')
    else:raise ValueError(kind)
    s=getattr(unsigned,kind)(s)
    for x in (11403264,2359296,3538944):
        s=s.replace(str(x),str(x//2))
    assert 'n*(k/2)' in s and 'step,step,false,0,3)' in s and '*64],load)' in s
    s=s.replace('n*(k/2)','n*(k/4)').replace('step,step,false,0,3)','step,step,false,0,1)').replace('*64],load)','*32],load)')
    assert all('*32]' in l for l in s.splitlines() if 'LoadData(' in l)
    return '// W2A8. The first four lookup values are 0,1,2,3. Correct dot products by 2*sum(A8).\n'+s
def generate(out, mixed=False, symmetric=False):
    out.mkdir(exist_ok=True,parents=True)
    cube,head,pf=(make(k) for k in ('cube','head','prefill'))
    if mixed:head=read('head_pick.cpp')
    if symmetric:
        assert mixed
        def centered(src):
            # q = 2*u-3. Store 2*weight_scale and subtract 1.5*sum(A8)
            # from each unsigned dot product. All half integers are exact here.
            assert src.count("V::Add(twice,sum,sum,m);")==1
            return src.replace("V::Add(twice,sum,sum,m);",
                "V::Muls(twice,sum,1.5f,m);").replace("2*sum(","1.5*sum(")
        cube,pf=centered(cube),centered(pf)
    for name,source in {
        'bank':cube, 'head_pick':head,
        'head_debug':'#define KPLM_HEAD_LOGITS 1\n'+head.replace('kplm_head_pick','kplm_head_debug'),
        'pf_bank':pf,
        'wide_bank':pf.replace('kplm_pf_','kplm_wide_').replace('uint32_t T=6;','uint32_t T=14;'),
        **{k:read('vec.h')+'\n'+read(n+'_static.cpp') for k,n in
           [('add_norm','norm'),('swi','swi'),('gqa','gqa')]}}.items():
        (out/('kplm_'+name+'.cpp')).write_text(source)
if __name__=='__main__': generate(Path(sys.argv[1]),len(sys.argv)>2 and sys.argv[2] in ("mixed","symmetric"), len(sys.argv)>2 and sys.argv[2]=="symmetric")
