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
// A/B probe for the last bank-backed down projection. The extra GM burst is
// intentionally discarded at completion. The next kernel owns its own L0B;
// any observable effect across the dispatch boundary is cache-dependent.
#ifndef KPLM_PREFETCH_DOWN
#define KPLM_PREFETCH_DOWN 1
#endif
static_assert(KPLM_PREFETCH_DOWN==0 || KPLM_PREFETCH_DOWN==1,"Select 0 or 1");
extern "C" __global__ __aicore__ void kplm_prefetch_down(
    GM_ADDR prod,GM_ADDR bank,GM_ADDR downScale,GM_ADDR headPacked,GM_ADDR ffn,
    GM_ADDR workspace,GM_ADDR tiling) {
    constexpr uint32_t k=5120,n=1536,G=k/128,N=384;
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum();
    if(lane>=n/N) return;
    GlobalTensor<half> X,Y,S;GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)prod,k);
    W.SetGlobalBuffer(((__gm__ int8_t*)bank)+11403264,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)downScale,n*G);Y.SetGlobalBuffer((__gm__ half*)ffn,n);
    // Every producer/consumer pair below has an explicit event, so this
    // variant can use fixed per-core storage without a TPipe event pool.
    AscendC::InitSocState();
    constexpr auto vec=TPosition::VECCALC;
    constexpr uint32_t maxK=5120, maxN=512, maxSpan=C*maxN;
    constexpr uint32_t actBase=3*maxK, partBase=actBase+64;
    constexpr uint32_t scaleBase=partBase+maxN*4, resultBase=scaleBase+15360*4;
    LocalTensor<half> xv(vec,0,maxK),s(vec,scaleBase,2*15360);
    LocalTensor<int8_t> xl(vec,2*maxK,maxK);
    LocalTensor<float> act(vec,actBase,16),partial(vec,partBase,maxN);
    LocalTensor<int32_t> z(vec,resultBase,2*maxSpan);
    LocalTensor<int8_t> a(TPosition::A1,0,maxK),b(TPosition::B2,0,maxN*256);
    LocalTensor<int32_t> o(TPosition::A1,maxK,2*maxSpan);
    const uint32_t span=C*N;
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    // Even with a 48 KiB tile, start pong at 64 KiB as for the 512-row tiles.
    constexpr uint32_t pong=maxN*128;
    const uint16_t step=N/4;
    const LoadData2DDecompParamsV2 load(0,0,step,1,step,step,false,0,3);
#if KPLM_PREFETCH_DOWN
    // One compressed 384 x 128 group per core (24 KiB). Head tile order
    // matches the interleaved 4-core kplm_prefetch_head mapping.
    constexpr uint32_t probeBytes=N*64, headTileBytes=12*probeBytes;
    constexpr uint32_t probeBase=32768;
    static_assert(maxK+2*maxSpan*4<=probeBase && probeBase+probeBytes<=1536*1024,
                  "Reserved L1 scratch must not overlap activations or Cube results");
    LocalTensor<int8_t> stash(TPosition::B1,probeBase,probeBytes);
    GlobalTensor<int8_t> Hq;
    Hq.SetGlobalBuffer((__gm__ int8_t*)headPacked,84480*768);
#endif

    // Seed the two L0B and two result slots. A result slot is released only
    // after V has consumed both its scales and its FIX output.
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    DataCopy(xv,X,k);sync1<HardEvent::MTE2_V>();
    quant(UB(int8_t,xl),UB(half,xv),UB(float,act),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

    uint32_t slot=0, scaleSlot=0;
    for(uint32_t t=lane;t<n/N;t+=cores){
        // Scale DMA is contiguous for the whole tile. Reusing this tile's
        // scale slot is safe once the output chunk from two iterations ago
        // completed. Each intervening tile contains at least three chunks.
        const uint32_t sh=scaleSlot*15360, base=t*G*N;
        for(uint32_t g=0;g<G;g+=C){
            const uint32_t h=slot*span, start=base+g*N;
            WaitFlag<HardEvent::V_MTE2>(slot);
            if(!g) DataCopy(s[sh],S[base],G*N);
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
                LoadData(b[pong],W[(start+(j+1)*N)*64],load);
                SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
                MmadFix(o[h+(j+1)*N],a[(g+j+1)*128],b[pong],cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            }
#if KPLM_PREFETCH_DOWN
            // MTE2 has issued the final down weight load. It can now touch
            // the next projection while M, FIX, V and MTE3 drain the tail.
            if(g+C==G) DataCopy(stash,Hq[lane*headTileBytes],probeBytes);
#endif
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
