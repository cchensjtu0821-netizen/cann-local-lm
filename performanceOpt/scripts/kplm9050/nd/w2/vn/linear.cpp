// Kirin 9050 ViT W8A8. X[M,K] and Y[M,N] are row-major half.
// W[N/256,K/128,4,256,32] holds signed bytes in opaque half storage.
// aux[2,N] = {per-channel weight scale, bias}. No workspace required.
#include "kernel_operator.h"
using namespace AscendC;
namespace V = AscendC::Reg;
using F = V::RegTensor<float>;
using I = V::RegTensor<int32_t>;
constexpr V::CastTrait hf{V::RegLayout::ZERO,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr V::CastTrait fh{V::RegLayout::ZERO,V::SatMode::NO_SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait fi{V::RegLayout::ZERO,V::SatMode::SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait zf{V::RegLayout::UNKNOWN,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr uint32_t VN_N = 256, VN_C = 6, VN_SPAN = VN_C * VN_N;

__simd_callee__ inline void loadHalf(F& y, __ubuf__ half* p, V::MaskReg& m) {
    V::RegTensor<half> h;
    V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(h,p);
    V::Cast<float,half,hf>(y,h,m);
}
__simd_callee__ inline void storeHalf(__ubuf__ half* p,F& x,V::MaskReg& m) {
    V::RegTensor<half> h;
    V::Cast<half,float,fh>(h,x,m);
    V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(p,h,m);
}

// Match vit8.c: a per-row FP32 scale and round-to-nearest-even(x * (1/scale)).
__simd_vf__ inline void quantRow(__ubuf__ int8_t* dst, __ubuf__ half* src,
                                  __ubuf__ float* act, uint16_t vectors) {
    auto m=V::CreateMask<float>();
    F peak,hi,br,c,step,floorScale,one,inv;
    V::Duplicate(peak,0.f,m);
    for(uint16_t i=0;i<vectors;i++) {
        F x,u;
        loadHalf(x,src+16*i,m);
        V::Abs(u,x,m);
        V::Max(peak,peak,u,m);
    }
    V::Reduce<ReduceType::MAX>(hi,peak,m);
    V::Duplicate(br,hi,m);
    V::Duplicate(c,127.f,m);
    V::Div(step,br,c,m);
    V::Duplicate(floorScale,1.e-8f,m);
    V::Max(step,step,floorScale,m);
    V::StoreAlign(act,step,m);
    V::Duplicate(one,1.f,m);
    V::Div(inv,one,step,m);
    for(uint16_t i=0;i<vectors;i++) {
        F x,scaled;
        V::RegTensor<int16_t> q;
        loadHalf(x,src+16*i,m);
        V::Mul(scaled,x,inv,m);
        V::Cast<int16_t,float,fi>(q,scaled,m);
        V::StoreAlign<int8_t,V::StoreDist::DIST_PACK4_B32>(dst+16*i,(V::RegTensor<int8_t>&)q,m);
    }
}

// Two rows share each scale and bias load. Group dot products and running
// sums stay signed INT32 until all K products have been accumulated.
// Even 12288*127*128 is safely inside INT32.
template<bool FIRST, bool LAST>
__simd_vf__ inline void reducePair(__ubuf__ half* out, __ubuf__ int32_t* sums,
    __ubuf__ int32_t* z, __ubuf__ half* scale, __ubuf__ half* bias, __ubuf__ float* act) {
    auto mask=V::CreateMask<float>();
    F a0,a1;
    if constexpr(LAST) {
        V::LoadAlign(a0,act);
        V::LoadAlign(a1,act+16);
    }
    for(uint16_t j=0;j<VN_N/16;j++) {
        const uint32_t col=16*j;
        I d0,d1;
        V::LoadAlign(d0,z+col);
        V::LoadAlign(d1,z+VN_SPAN+col);
        if constexpr(!FIRST) {
            I p0,p1;
            V::LoadAlign(p0,sums+col);
            V::LoadAlign(p1,sums+VN_N+col);
            V::Add(d0,d0,p0,mask);
            V::Add(d1,d1,p1,mask);
        }
        for(uint16_t g=1;g<VN_C;g++) {
            I r0,r1;
            V::LoadAlign(r0,z+g*VN_N+col);
            V::LoadAlign(r1,z+VN_SPAN+g*VN_N+col);
            V::Add(d0,d0,r0,mask);
            V::Add(d1,d1,r1,mask);
        }
        if constexpr(LAST) {
            F s,b,v0,v1;
            loadHalf(s,scale+col,mask);
            loadHalf(b,bias+col,mask);
            V::Cast<float,int32_t,zf>(v0,d0,mask);
            V::Cast<float,int32_t,zf>(v1,d1,mask);
            V::Mul(v0,v0,a0,mask); V::Mul(v1,v1,a1,mask);
            V::Mul(v0,v0,s,mask);  V::Mul(v1,v1,s,mask);
            V::Add(v0,v0,b,mask);  V::Add(v1,v1,b,mask);
            storeHalf(out+col,v0,mask);
            storeHalf(out+VN_N+col,v1,mask);
        } else {
            V::StoreAlign(sums+col,d0,mask);
            V::StoreAlign(sums+VN_N+col,d1,mask);
        }
    }
}

#define UB(T,VV) ((__ubuf__ T*)(VV).GetPhyAddr())
extern "C" __global__ __aicore__ void kplm_bank(GM_ADDR x, GM_ADDR packed, GM_ADDR aux,
                                                GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(td,tiling);
    const uint32_t k=td.k,n=td.n;
    if(!((k==768 && (n==768 || n==2304 || n==3072)) ||
         (k==3072 && n==768) || ((k==12288 || k==1536) && n==1536))) return;
    const uint32_t rows=n==1536?64:1024, T=n==1536?16:64;
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum(), G=k/128;
    constexpr uint32_t N=VN_N,C=VN_C,span=VN_SPAN;
    constexpr uint32_t Kmax=12288,Tmax=64,Abytes=16*Kmax;
    constexpr auto vec=TPosition::VECCALC;
    // The full-row input and scratch quantization buffers are dead before
    // the first pair reduction. Their space then holds 64x256 INT32 sums.
    constexpr uint32_t actBase=6*Kmax,zBase=actBase+64*Tmax;
    constexpr uint32_t sBase=zBase+4*span*4,bBase=sBase+2*N*2,outBase=bBase+2*N*2;
    static_assert(Tmax*N*4<=actBase && outBase+4*N*2<=112*1024,"UB capacity");
    static_assert(Abytes>=Tmax*3072 && Abytes+2*Tmax*span*4<=1536*1024,"L1 capacity");
    GlobalTensor<half> X,Y,S;
    GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,rows*k);
    Y.SetGlobalBuffer((__gm__ half*)y,rows*n);
    S.SetGlobalBuffer((__gm__ half*)aux,2*n);
    W.SetGlobalBuffer((__gm__ int8_t*)packed,n*k);
    AscendC::InitSocState();
    LocalTensor<half> xv(vec,0,2*Kmax),s(vec,sBase,2*N),bias(vec,bBase,2*N),out(vec,outBase,4*N);
    LocalTensor<int8_t> xl(vec,4*Kmax,2*Kmax);
    LocalTensor<float> act(vec,actBase,16*Tmax);
    LocalTensor<int32_t> sums(vec,0,Tmax*N),z(vec,zBase,4*span);
    LocalTensor<int8_t> a(TPosition::A1,0,Abytes),b(TPosition::B2,0,2*N*128);
    LocalTensor<int32_t> o(TPosition::A1,Abytes,2*Tmax*span);
    SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;
    cfg.gemvCtrl=true; cfg.biasMatrixInitVal=true; cfg.n=N;
    constexpr uint16_t step=N/16;
    const LoadData2DParamsV2 load(0,0,step,4,step,step,false,0);
    const DataCopyParams storePair(2,step,0,(n-N)/16);

    for(uint32_t row=lane*T;row<rows;row+=cores*T) {
        #define VN_SEED(E) SetFlag<HardEvent::E>(EVENT_ID0); SetFlag<HardEvent::E>(EVENT_ID1)
        VN_SEED(M_MTE2); VN_SEED(V_MTE2); VN_SEED(MTE3_V); VN_SEED(V_FIX);
        #undef VN_SEED
        for(uint32_t r=0;r<T;r++) {
            const uint32_t slot=r&1,h=slot*Kmax;
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(xv[h],X[(row+r)*k],k);
            SetFlag<HardEvent::MTE2_V>(slot); WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);
            quantRow(UB(int8_t,xl[h]),UB(half,xv[h]),UB(float,act)+16*r,k/16);
            SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot); WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(a[r*k],xl[h],k);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        uint32_t chunk=0,pair=0;
        for(uint32_t col=0;col<n;col+=N) {
            for(uint32_t g=0;g<G;g+=C) {
                const uint32_t sh=chunk*N,oh=chunk*Tmax*span;
                // V -> MTE2 -> M also protects the L1 chunk from early reuse.
                WaitFlag<HardEvent::V_MTE2>(chunk);
                if(g+C==G) {
                    DataCopy(s[sh],S[col],N);
                    DataCopy(bias[sh],S[n+col],N);
                }
                for(uint32_t j=0;j<C;j++) {
                    const uint32_t slot=j&1,bh=slot*N*128;
                    WaitFlag<HardEvent::M_MTE2>(slot);
                    LoadData(b[bh],W[col*k+(g+j)*N*128],load);
                    if(col==0 && g==0 && j==0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    SetFlag<HardEvent::MTE2_M>(slot); WaitFlag<HardEvent::MTE2_M>(slot);
                    for(uint32_t r=0;r<T;r++)
                        MmadFix(o[oh+r*span+j*N],a[r*k+(g+j)*128],b[bh],cfg);
                    SetFlag<HardEvent::M_MTE2>(slot);
                }
                SetFlag<HardEvent::M_FIX>(chunk); WaitFlag<HardEvent::M_FIX>(chunk);
                for(uint32_t r=0;r<T;r+=2) {
                    const uint32_t zh=pair*2*span,yh=pair*2*N;
                    WaitFlag<HardEvent::V_FIX>(pair);
                    DataCopy(z[zh].ReinterpretCast<int8_t>(),o[oh+r*span].ReinterpretCast<int8_t>(),2*span*4);
                    SetFlag<HardEvent::FIX_V>(pair); WaitFlag<HardEvent::FIX_V>(pair);
                    #define VN_REDUCE(FIRST,LAST) reducePair<FIRST,LAST>(UB(half,out[yh]),UB(int32_t,sums)+r*N, \
                        UB(int32_t,z[zh]),UB(half,s[sh]),UB(half,bias[sh]),UB(float,act)+16*r)
                    if(g+C==G) {
                        WaitFlag<HardEvent::MTE3_V>(pair);
                        if(g==0) { VN_REDUCE(true,true); }
                        else { VN_REDUCE(false,true); }
                        SetFlag<HardEvent::V_MTE3>(pair); WaitFlag<HardEvent::V_MTE3>(pair);
                        DataCopy(Y[(row+r)*n+col],out[yh],storePair);
                        SetFlag<HardEvent::MTE3_V>(pair);
                    } else if(g==0) { VN_REDUCE(true,false); }
                    else { VN_REDUCE(false,false); }
                    #undef VN_REDUCE
                    SetFlag<HardEvent::V_FIX>(pair);
                    pair^=1;
                }
                SetFlag<HardEvent::V_MTE2>(chunk);
                chunk^=1;
            }
        }
        #define VN_DRAIN(E) WaitFlag<HardEvent::E>(EVENT_ID0); WaitFlag<HardEvent::E>(EVENT_ID1)
        VN_DRAIN(M_MTE2); VN_DRAIN(V_MTE2); VN_DRAIN(MTE3_V); VN_DRAIN(V_FIX);
        #undef VN_DRAIN
        PipeBarrier<PIPE_ALL>();
    }
}
#undef UB
