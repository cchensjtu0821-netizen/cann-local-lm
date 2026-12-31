"""Specialize the four transformer GEMV shapes, with independent finite-max chains.
The off-chip bank offset is inserted by variant.sh, just as for cube_static.cpp.
"""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
src,dest=sys.argv[1:3]
s=(D/src).read_text()
a=s.index('    V::Duplicate(peak,1.27e-6f,m);')
b=s.index('    V::Reduce<ReduceType::MAX>',a)
s=s[:a]+'''    // k = 1536 or 5120. Each block covers exactly four 16-float registers.
    F p1,p2,p3;
    V::Duplicate(peak,1.27e-6f,m);V::Duplicate(p1,1.27e-6f,m);
    V::Duplicate(p2,1.27e-6f,m);V::Duplicate(p3,1.27e-6f,m);
    for(uint16_t i=0;i<nr;i+=4){
        F a,b,c,d,u,v,w,z;
        loadHalf(a,in+16*i,m);loadHalf(b,in+16*i+16,m);
        loadHalf(c,in+16*i+32,m);loadHalf(d,in+16*i+48,m);
        V::Abs(u,a,m);V::Abs(v,b,m);V::Abs(w,c,m);V::Abs(z,d,m);
        V::Max(peak,peak,u,m);V::Max(p1,p1,v,m);
        V::Max(p2,p2,w,m);V::Max(p3,p3,z,m);
    }
    V::Max(peak,peak,p1,m);V::Max(p2,p2,p3,m);V::Max(peak,peak,p2,m);
'''+s[b:]
a=s.index('extern "C" __global__ __aicore__ void kplm_w4_gemv')
b=s.index('    GET_TILING_DATA(',a)
entry=s[a:b]
c=s.index('    const uint32_t lane=',b)
s=s[:a]+'''template<uint32_t k,uint32_t n>
__aicore__ inline void shaped(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y) {
    constexpr uint32_t G=k/128,N=n%384==0?384:512;
'''+s[c:]
s+='\n'+entry+'''    GET_TILING_DATA(td,tiling);
    if(td.k==5120 && td.n==1536)shaped<5120,1536>(x,packed,scales,y);
    else if(td.k==1536 && td.n==10240)shaped<1536,10240>(x,packed,scales,y);
    else if(td.k==1536 && td.n==3072)shaped<1536,3072>(x,packed,scales,y);
    else if(td.k==1536 && td.n==1536)shaped<1536,1536>(x,packed,scales,y);
    else if(td.k==1536 && td.n==84480)shaped<1536,84480>(x,packed,scales,y);
}
'''
assert s.count('(__gm__ int8_t*)packed')==1
(D/dest).write_text(s)
