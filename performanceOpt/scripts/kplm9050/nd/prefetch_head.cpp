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

__simd_callee__ inline void divisor(F& div,F& ss,float inv,V::MaskReg& m){
    F sum,br,avg,safe;
    V::Reduce<ReduceType::SUM>(sum,ss,m); V::Duplicate(br,sum,m);
    V::Muls(avg,br,inv,m); V::Adds(safe,avg,1e-6f,m); V::Sqrt(div,safe,m);
}
// Each core independently forms the exact same FP16 final residual and RMS norm.
__simd_vf__ inline void addNorm(__ubuf__ half* z,__ubuf__ half* out,__ubuf__ half* a,__ubuf__ half* b) {
    auto m=V::CreateMask<float>();auto h=V::CreateMask<half>();
    F ss,d;V::Duplicate(ss,0.f,m);
    for(uint16_t i=0;i<48;i++){
        H x,y,r;
        V::LoadAlign(x,a+32*i);V::LoadAlign(y,b+32*i);V::Add(r,x,y,h);
        V::StoreAlign(z+32*i,r,h);
    }
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<96;i++){
        F u,v;loadHalf(u,z+16*i,m);V::Mul(v,u,u,m);V::Add(ss,ss,v,m);
    }
    divisor(d,ss,1.f/1536,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<96;i++){
        F x,u;loadHalf(x,z+16*i,m);V::Div(u,x,d,m);storeHalf(out+16*i,u,m);
    }
}

// Only the scheduling of the first two compressed weight blocks and first
// scale tile differs between the on (1) and serialized (0) variants.
#ifndef KPLM_PREFETCH_HEAD
#define KPLM_PREFETCH_HEAD 1
#endif
static_assert(KPLM_PREFETCH_HEAD==0 || KPLM_PREFETCH_HEAD==1, "Select 0 or 1");
extern "C" __global__ __aicore__ void kplm_prefetch_head(
    GM_ADDR residual,GM_ADDR ffn,GM_ADDR packed,GM_ADDR scales,GM_ADDR logits,
    GM_ADDR workspace,GM_ADDR tiling) {
    constexpr uint32_t k=1536,n=84480,N=384,G=k/128,span=C*N,pong=65536;
    const uint32_t lane=GetBlockIdx(),cores=GetBlockNum();
    if(lane>=n/N) return;
    GlobalTensor<half> X,R,Y,S;GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)residual,k);R.SetGlobalBuffer((__gm__ half*)ffn,k);
    // The FP16[84480,384] port carries the original compressed bytes, with no conversion.
    W.SetGlobalBuffer((__gm__ int8_t*)packed,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ half*)logits,n);

    AscendC::InitSocState();
    constexpr auto vec=TPosition::VECCALC;
    constexpr uint32_t actBase=9*k, partBase=actBase+64;
    constexpr uint32_t scaleBase=partBase+N*4, resultBase=scaleBase+G*N*4;
    static_assert(resultBase+span*8<=120*1024, "Head buffers exceed UB");
    LocalTensor<half> xv(vec,0,k*4),s(vec,scaleBase,2*G*N);
    LocalTensor<int8_t> xl(vec,8*k,k);
    LocalTensor<float> act(vec,actBase,16),partial(vec,partBase,N);
    LocalTensor<int32_t> z(vec,resultBase,2*span);
    LocalTensor<int8_t> a(TPosition::A1,0,k),b(TPosition::B2,0,2*pong);
    LocalTensor<int32_t> o(TPosition::A1,k,2*span);
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    const LoadData2DDecompParamsV2 load(0,0,N/4,1,N/4,N/4,false,0,3);

    DataCopy(xv,X,k);DataCopy(xv[k],R,k);sync1<HardEvent::MTE2_V>();
    const uint32_t first=lane*G*N;
#if KPLM_PREFETCH_HEAD
    // Only MTE2 is busy here. The vector unit can run the final residual
    // and quantization while MTE2 fills two independent 48 KiB L0B slots.
    DataCopy(s,S[first],G*N);
    LoadData(b,W[first*64],load);
    LoadData(b[pong],W[(first+N)*64],load);
#endif
    auto vx=UB(half,xv);
    addNorm(vx+2*k,vx+3*k,vx,vx+k);
    sync1<HardEvent::V_MTE3>();sync1<HardEvent::MTE3_V>();
    quant(UB(int8_t,xl),vx+3*k,UB(float,act),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);
    sync1<HardEvent::MTE3_MTE2>();
#if !KPLM_PREFETCH_HEAD
    DataCopy(s,S[first],G*N);
    LoadData(b,W[first*64],load);
    LoadData(b[pong],W[(first+N)*64],load);
#endif
    // Both inputs (the int8 activations and the first weight pair) precede
    // these events. No block is read twice. The next pair uses M -> MTE2.
    SetFlag<HardEvent::MTE2_M>(EVENT_ID0);SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    uint32_t slot=0, scaleSlot=0;
    for(uint32_t t=lane;t<n/N;t+=cores){
        const uint32_t sh=scaleSlot*G*N, base=t*G*N;
        for(uint32_t g=0;g<G;g+=C){
            const uint32_t h=slot*span, start=base+g*N;
            const bool initial=t==lane && !g;
            if(!initial) {
                WaitFlag<HardEvent::V_MTE2>(slot);
                if(!g) DataCopy(s[sh],S[base],G*N);
            }
            for(uint32_t j=0;j<C;j+=2){
                if(!initial || j) {
                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                    LoadData(b,W[(start+j*N)*64],load);
                    SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
                MmadFix(o[h+j*N],a[(g+j)*128],b,cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
                if(!initial || j) {
                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
                    LoadData(b[pong],W[(start+(j+1)*N)*64],load);
                    SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
                }
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
                MmadFix(o[h+(j+1)*N],a[(g+j+1)*128],b[pong],cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            }
            SetFlag<HardEvent::M_FIX>(slot);WaitFlag<HardEvent::M_FIX>(slot);
            DataCopy(z[h].ReinterpretCast<int8_t>(),o[h].ReinterpretCast<int8_t>(),span*4);
            SetFlag<HardEvent::FIX_V>(slot);WaitFlag<HardEvent::FIX_V>(slot);
            // MTE2 -> M -> FIX -> V also orders the scale transfer.
            PipeBarrier<PIPE_V>();
            #define ACCUMULATE(FIRST,LAST) accumulate<FIRST,LAST>(UB(half,xv),UB(float,partial),UB(int32_t,z[h]),UB(half,s[sh+g*N]),UB(float,act),N)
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
        scaleSlot^=1;
    }
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
