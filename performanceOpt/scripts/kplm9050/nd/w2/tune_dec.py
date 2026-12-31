"""Generate decode-only W2 candidates while preserving the deployed W4 lm_head."""
from pathlib import Path
import sys, os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import kernels as k
old=k.read
def variant(file):
    opt=os.environ['DEC_OPT']
    if file!='cube_static.cpp':return old(file)
    assert opt in ('wide','pipe','fast','deep')
    src=old('cube_pipeline.cpp' if opt=='pipe' else file)
    if opt=='pipe':
        src=src.replace('slot=(g/C)&1;', 'slot=((g/C)^((G/C)&scaleSlot))&1u;')
        src=src.replace('W[first*64]','W[first*32]').replace('W[(first+N)*64]','W[(first+N)*32]')
        src=src.replace('W[next*64]','W[next*32]').replace('W[(next+N)*64]','W[(next+N)*32]')
    return src
def generate(out):
    opt=os.environ['DEC_OPT']
    k.read=variant
    if opt=='pipe':
        # The pipeline kernel retires chunk g-C, not the one currently queued.
        def rewrite(src):
            s=k.unsigned.cube(src).replace('UB(float,act),N,g)','UB(float,act),N,g-C)')
            return s
        src=old('cube_pipeline.cpp').replace('slot=(g/C)&1;', 'slot=((g/C)^((G/C)&scaleSlot))&1u;')
        src=src.replace('kplm_w4_gemv','kplm_bank').replace('(__gm__ int8_t*)packed','((__gm__ int8_t*)packed)+(k==5120?5701632:(n==3072?0:(n==1536?1179648:1769472)))')
        src=rewrite(src).replace('n*(k/2)','n*(k/4)').replace('step,step,false,0,3)','step,step,false,0,1)').replace('*64],load)','*32],load)')
        assert all('*32]' in x for x in src.splitlines() if 'LoadData(' in x)
        src=src.replace('V::Add(twice,sum,sum,m);','V::Muls(twice,sum,1.5f,m);')
        k.read=old
    k.generate(out,True,True)
    bank=out/'kplm_bank.cpp'
    if opt!='pipe':src=bank.read_text()
    if opt in ('wide','deep'):
        # Raise the number of results transferred per group. Select the
        # accumulator length once per shape, and keep every FP32 add ordered.
        st=src.index('#ifndef KPLM_CUBE_CHUNK')
        end=src.index('template<bool FIRST',st)
        src=src[:st]+src[end:]
        src=src.replace('uint16_t n, uint16_t group0)','uint16_t n, uint16_t group0, uint16_t C)')
        src=src.replace('    const uint32_t N=n%', '    const uint32_t C=k==1536?6:8;\n    const uint32_t N=n%')
        src=src.replace('maxSpan=C*maxN','maxSpan=3072').replace('UB(float,act),N,g)','UB(float,act),N,g,C)')
        assert 'uint16_t C)' in src and 'N,g,C)' in src
    if opt in ('deep','pipe','fast'):
        spec=old('cube_spec.cpp')
        first='    F peak,hi,br,c,step;'
        last='    V::StoreAlign(scale,step,m);'
        src=src[:src.index(first)]+spec[spec.index(first):spec.index(last)]+src[src.index(last):]
        # Sum the rounded A8 lanes in two independent, exact FP32 chains.
        src=src.replace('F lanes; V::Duplicate(lanes,0.f,m);','F lanes,alt; V::Duplicate(lanes,0.f,m); V::Duplicate(alt,0.f,m);')
        low=src.index('        for(uint16_t j=0;j<8;j++){')
        high=src.index('        F sum,twice;',low)
        inner=src[low:high].split('{',1)[1].rsplit('}',1)[0]
        src=src[:low]+'        for(uint16_t j=0;j<8;j+=2){\n{'+inner+'}\n{'+inner.replace('8*group+j;', '8*group+j+1;').replace('lanes,lanes','alt,alt')+'}\n}\n        V::Add(lanes,lanes,alt,m);\n'+src[high:]
    assert '1.5f,m' in src and '5701632' in src
    bank.write_text(src)
if __name__=='__main__':generate(Path(sys.argv[1]))
