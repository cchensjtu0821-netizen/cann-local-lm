// Kirin 9050. One token, dynamic INT8 input, signed INT4 weights, group size 128.
// The grouped int32 results and scales are reduced on the vector unit in FP32.
#include "kernel_operator.h"
using namespace AscendC;
namespace V=AscendC::Reg;
using F=V::RegTensor<float>;
using H=V::RegTensor<half>;
constexpr V::CastTrait hf{V::RegLayout::ZERO,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr V::CastTrait fh{V::RegLayout::ZERO,V::SatMode::NO_SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait fi{V::RegLayout::ZERO,V::SatMode::SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait ii{V::RegLayout::ZERO,V::SatMode::SAT,V::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr V::CastTrait zf{V::RegLayout::UNKNOWN,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
__simd_callee__ inline void loadHalf(F& y,__ubuf__ half* p,V::MaskReg& m) {
    H h; V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(h,p); V::Cast<float,half,hf>(y,h,m);
}
__simd_callee__ inline void storeHalf(__ubuf__ half* p,F& x,V::MaskReg& m) {
    H h;V::Cast<half,float,fh>(h,x,m);V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(p,h,m);
}
__simd_vf__ inline void quant(__ubuf__ int8_t* out,__ubuf__ half* in,__ubuf__ float* scale,uint16_t nr) {
    auto m=V::CreateMask<float>();
    F peak,hi,br,c,step;
    V::Duplicate(peak,1.27e-6f,m);
    for(uint16_t i=0;i<nr;i++){
        F x,u;loadHalf(x,in+16*i,m);V::Abs(u,x,m);V::Max(peak,peak,u,m);
    }
    V::Reduce<ReduceType::MAX>(hi,peak,m);V::Duplicate(br,hi,m);
    V::Duplicate(c,127.f,m);V::Div(step,br,c,m);
    V::StoreAlign(scale,step,m);
    for(uint16_t i=0;i<nr;i++){
        F x,r; V::RegTensor<int16_t> h; V::RegTensor<int8_t> v;
        loadHalf(x,in+16*i,m);V::Div(r,x,step,m);
        V::Cast<int16_t,float,fi>(h,r,m);
        V::StoreAlign<int8_t,V::StoreDist::DIST_PACK4_B32>(out+16*i,(V::RegTensor<int8_t>&)h,m);
    }
}
// One ping/pong slot holds C groups. Scratch stays FP32 across slot boundaries.
// Interleave independent output channels, preserving the original g-order.
#ifndef KPLM_CUBE_CHUNK
#define KPLM_CUBE_CHUNK 4
#endif
constexpr uint32_t C=KPLM_CUBE_CHUNK;
static_assert(C==4 || C==2, "Chunk must divide both 12 and 40 and contain pairs");
template<bool FIRST, bool LAST>
__simd_vf__ inline void accumulate(__ubuf__ half* out, __ubuf__ float* partial,
    __ubuf__ int32_t* z, __ubuf__ half* scale, __ubuf__ float* act, uint16_t n) {
    auto m=V::CreateMask<float>();
    F a;
    if constexpr(LAST) V::LoadAlign(a,act);
    for(uint16_t i=0;i<n/64;i++){
        F r0,r1,r2,r3;
        if constexpr(FIRST) {
            V::Duplicate(r0,0.f,m);V::Duplicate(r1,0.f,m);
            V::Duplicate(r2,0.f,m);V::Duplicate(r3,0.f,m);
        } else {
            V::LoadAlign(r0,partial+64*i);V::LoadAlign(r1,partial+64*i+16);
            V::LoadAlign(r2,partial+64*i+32);V::LoadAlign(r3,partial+64*i+48);
        }
        for(uint16_t g=0;g<C;g++){
            #define GROUP(J) { \
                F f,s,p; V::RegTensor<int32_t> w; \
                V::LoadAlign(w,z+g*n+64*i+16*J);V::Cast<float,int32_t,zf>(f,w,m); \
                loadHalf(s,scale+g*n+64*i+16*J,m); \
                V::Mul(p,s,f,m);V::Add(r##J,r##J,p,m); \
            }
            GROUP(0) GROUP(1) GROUP(2) GROUP(3)
            #undef GROUP
        }
        if constexpr(LAST) {
            #define FINISH(J) { F t;V::Mul(t,r##J,a,m);storeHalf(out+64*i+16*J,t,m); }
            FINISH(0) FINISH(1) FINISH(2) FINISH(3)
            #undef FINISH
        } else {
            V::StoreAlign(partial+64*i,r0,m);V::StoreAlign(partial+64*i+16,r1,m);
            V::StoreAlign(partial+64*i+32,r2,m);V::StoreAlign(partial+64*i+48,r3,m);
        }
    }
}

#define UB(T,VV) ((__ubuf__ T*)(VV).GetPhyAddr())
template<HardEvent E> __aicore__ inline void sync1() {SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
extern "C" __global__ __aicore__ void kplm_w4_gemv(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(td,tiling);
    const uint32_t k=td.k,n=td.n,G=k/128;
    const uint32_t N=n%384==0?384:(n%512==0?512:128);
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum();
    if(lane>=n/N || G*N>15360 || (k!=1536 && k!=5120))return;
    GlobalTensor<half> X,Y,S;GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,k);W.SetGlobalBuffer((__gm__ int8_t*)packed,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ half*)y,n);
    TPipe p;
    TBuf<TPosition::VECCALC> ub,vs,vz,vp;
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::B2> l0b;
    const uint32_t span=C*N;
    p.InitBuffer(ub,k*3+1088);p.InitBuffer(vs,span*4);p.InitBuffer(vz,span*8);p.InitBuffer(vp,N*4);
    p.InitBuffer(l1,k+span*8);p.InitBuffer(l0b,N*256);
    auto xv=ub.Get<half>();auto xl=ub.Get<int8_t>()[2*k+1024];auto act=ub.Get<float>()[k*3/4+256];
    auto a=l1.Get<int8_t>();auto o=l1.Get<int32_t>()[k/4];auto z=vz.Get<int32_t>();auto s=vs.Get<half>();
    auto b=l0b.Get<int8_t>();auto partial=vp.Get<float>();
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);

    // Seed the two L0B and two result slots. A result slot is released only
    // after V has consumed both its scales and its FIX output.
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    DataCopy(xv,X,k);sync1<HardEvent::MTE2_V>();
    quant(UB(int8_t,xl),UB(half,xv),UB(float,act),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

    uint32_t slot=0;
    for(uint32_t t=lane;t<n/N;t+=cores){
        for(uint32_t g=0;g<G;g+=C){
            const uint32_t h=slot*span, start=(t*G+g)*N;
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(s[h],S[start],span);
            for(uint32_t j=0;j<C;j+=2){
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                LoadData(b,W[(start+j*N)*64],load);
                // Let the first scale and weight transfers run during quant.
                if(t==lane && g==0 && j==0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
                MmadFix(o[h+j*N],a[(g+j)*128],b,cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
                LoadData(b[N*128],W[(start+(j+1)*N)*64],load);
                SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
                MmadFix(o[h+(j+1)*N],a[(g+j+1)*128],b[N*128],cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            }
            SetFlag<HardEvent::M_FIX>(slot);WaitFlag<HardEvent::M_FIX>(slot);
            DataCopy(z[h].ReinterpretCast<int8_t>(),o[h].ReinterpretCast<int8_t>(),span*4);
            SetFlag<HardEvent::FIX_V>(slot);WaitFlag<HardEvent::FIX_V>(slot);
            // MTE2 -> M -> FIX -> V also orders the scale transfer.
            PipeBarrier<PIPE_V>();
            #define ACCUMULATE(FIRST,LAST) accumulate<FIRST,LAST>(UB(half,xv),UB(float,partial),UB(int32_t,z[h]),UB(half,s[h]),UB(float,act),N)
            if(g==0) {
                ACCUMULATE(true,false);
            } else if(g+C==G) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                ACCUMULATE(false,true);
                sync1<HardEvent::V_MTE3>();DataCopy(Y[t*N],xv,N);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                ACCUMULATE(false,false);
            }
            #undef ACCUMULATE
            SetFlag<HardEvent::V_MTE2>(slot);
            slot^=1;
        }
    }
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
