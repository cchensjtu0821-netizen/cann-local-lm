"""Add exact zero-point correction to the three 9050 projection kernels.

Each function accepts the complete C++ source and returns a new string. The
caller sets the GM layout, weight sizes and LoadData mode. Mode 1 must read
u=q+2 in [0,3], i.e. XOR each byte from quant.py with 0xaa, in Cube order.
"""


def _one(src, old, new):
    count = src.count(old)
    if count != 1:
        raise ValueError(f"expected one {old!r}, found {count}")
    return src.replace(old, new)


def _quant(src):
    # Keep the original rounding and the exact packed A8 bytes. The low
    # int16 lane per 32-bit word is what DIST_PACK4_B32 stores as int8.
    start = src.index("    V::StoreAlign(scale,step,m);")
    end = src.index("\n}", start)
    if src[start:end].count("V::Cast<int16_t,float,fi>(h,r,m);") != 1:
        raise ValueError("unexpected activation quantizer")
    return src[:start] + """    V::StoreAlign(scale,step,m);
    // scale[0..15] is the A8 step. scale[16+g] is 2*sum(A8[g]).
    // All sums and corrected dot products are exact integers in FP32.
    for(uint16_t group=0;group<nr/8;group++){
        F lanes; V::Duplicate(lanes,0.f,m);
        for(uint16_t j=0;j<8;j++){
            const uint16_t i=8*group+j;
            F x,r,rounded; V::RegTensor<int16_t> h;
            loadHalf(x,in+16*i,m);V::Div(r,x,step,m);
            V::Cast<int16_t,float,fi>(h,r,m);
            V::StoreAlign<int8_t,V::StoreDist::DIST_PACK4_B32>(out+16*i,(V::RegTensor<int8_t>&)h,m);
            V::Cast<float,int16_t,hf>(rounded,h,m);
            V::Add(lanes,lanes,rounded,m);
        }
        F sum,twice;
        V::Reduce<ReduceType::SUM>(sum,lanes,m);
        V::Add(twice,sum,sum,m);
        V::StoreAlign<float,V::StoreDist::DIST_FIRST_ELEMENT_B32>(scale+16+group,twice,m);
    }""" + src[end:]


def _single(src):
    src = _quant(src)
    for old, new in (
        ("partBase=actBase+64", "partBase=actBase+256"),
        ("act(vec,actBase,16)", "act(vec,actBase,64)"),
        ("__ubuf__ float* act, uint16_t n)", "__ubuf__ float* act, uint16_t n, uint16_t group0)"),
        ("            #define GROUP(J)", """            F corr;
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(corr,act+16+group0+g);
            #define GROUP(J)"""),
        ("V::Cast<float,int32_t,zf>(f,w,m);", "V::Cast<float,int32_t,zf>(f,w,m); V::Sub(f,f,corr,m);"),
        ("UB(float,act),N)", "UB(float,act),N,g)"),
    ):
        src = _one(src, old, new)
    return src


def cube(src):
    """Transform cube_static.cpp."""
    return _one(_single(src), "    LocalTensor<int32_t> z(vec,resultBase,2*maxSpan);",
                """    static_assert(resultBase+8*maxSpan<=120*1024,"UB capacity");
    LocalTensor<int32_t> z(vec,resultBase,2*maxSpan);""")


def head(src):
    """Transform head_pick.cpp, preserving its UB check and Top-1 policy."""
    return _single(src)


def prefill(src):
    """Transform the cube.cpp helper prefix followed by pf_bank_opt.cpp."""
    src = _quant(src)
    for old, new in (
        ("zBase=actBase+T*64", "zBase=actBase+T*256"),
        ("act(vec,actBase,16*T)", "act(vec,actBase,64*T)"),
        ("UB(float,act)+16*r,k/16", "UB(float,act)+64*r,k/16"),
        ("UB(float,act)+16*r,N,C)", "UB(float,act)+64*r,N,C,g)"),
        ("uint16_t width, uint16_t groups)", "uint16_t width, uint16_t groups, uint16_t group0)"),
        ("V::LoadAlign(a1,act+16);", "V::LoadAlign(a1,act+64);"),
        ("            #define PF_TERM(R,C)", """            F corr0,corr1;
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(corr0,act+16+group0+j);
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(corr1,act+80+group0+j);
            #define PF_TERM(R,C)"""),
        ("V::Cast<float,int32_t,zf>(f,w,mask);", "V::Cast<float,int32_t,zf>(f,w,mask); V::Sub(f,f,corr##R,mask);"),
    ):
        src = _one(src, old, new)
    # The original standalone helper in the cube.cpp prefix is unused by
    # pfPair. Keep it internally consistent if the prefix includes it.
    if "inline void dequant(" in src:
        src = _one(src, "            loadHalf(s,scale+g*n+16*i,m);",
                   """            F corr;
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(corr,act+16+g);
            V::Sub(f,f,corr,m);
            loadHalf(s,scale+g*n+16*i,m);""")
    return src
