// W2A8. The first four lookup values are 0,1,2,3. Correct dot products by 1.5*sum(A8).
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
    // k = 1536 or 5120. Each block covers exactly four 16-float registers.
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
    V::Reduce<ReduceType::MAX>(hi,peak,m);V::Duplicate(br,hi,m);
    V::Duplicate(c,127.f,m);V::Div(step,br,c,m);
    V::StoreAlign(scale,step,m);
    // scale[0..15] is the A8 step. scale[16+g] is 1.5*sum(A8[g]).
    // All sums and corrected dot products are exact integers in FP32.
    for(uint16_t group=0;group<nr/8;group++){
        F lanes,alt; V::Duplicate(lanes,0.f,m); V::Duplicate(alt,0.f,m);
        for(uint16_t j=0;j<8;j+=2){
{
            const uint16_t i=8*group+j;
            F x,r,rounded; V::RegTensor<int16_t> h;
            loadHalf(x,in+16*i,m);V::Div(r,x,step,m);
            V::Cast<int16_t,float,fi>(h,r,m);
            V::StoreAlign<int8_t,V::StoreDist::DIST_PACK4_B32>(out+16*i,(V::RegTensor<int8_t>&)h,m);
            V::Cast<float,int16_t,hf>(rounded,h,m);
            V::Add(lanes,lanes,rounded,m);
        }
{
            const uint16_t i=8*group+j+1;
            F x,r,rounded; V::RegTensor<int16_t> h;
            loadHalf(x,in+16*i,m);V::Div(r,x,step,m);
            V::Cast<int16_t,float,fi>(h,r,m);
            V::StoreAlign<int8_t,V::StoreDist::DIST_PACK4_B32>(out+16*i,(V::RegTensor<int8_t>&)h,m);
            V::Cast<float,int16_t,hf>(rounded,h,m);
            V::Add(alt,alt,rounded,m);
        }
}
        V::Add(lanes,lanes,alt,m);
        F sum,twice;
        V::Reduce<ReduceType::SUM>(sum,lanes,m);
        V::Muls(twice,sum,1.5f,m);
        V::StoreAlign<float,V::StoreDist::DIST_FIRST_ELEMENT_B32>(scale+16+group,twice,m);
    }
}
// One ping/pong slot holds C groups. Scratch stays FP32 across slot boundaries.
// Interleave independent output channels, preserving the original g-order.
template<bool FIRST, bool LAST>
__simd_vf__ inline void accumulate(__ubuf__ half* out, __ubuf__ float* partial,
    __ubuf__ int32_t* z, __ubuf__ half* scale, __ubuf__ float* act, uint16_t n, uint16_t group0, uint16_t C) {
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
            F corr;
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(corr,act+16+group0+g);
            #define GROUP(J) { \
                F f,s,p; V::RegTensor<int32_t> w; \
                V::LoadAlign(w,z+g*n+64*i+16*J);V::Cast<float,int32_t,zf>(f,w,m); V::Sub(f,f,corr,m); \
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
extern "C" __global__ __aicore__ void kplm_bank(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(td,tiling);
    const uint32_t k=td.k,n=td.n,G=k/128;
    const uint32_t C=k==1536?6:8;
    const uint32_t N=n%384==0?384:(n%512==0?512:128);
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum();
    if(lane>=n/N || G*N>15360 || (k!=1536 && k!=5120))return;
    GlobalTensor<half> X,Y,S;GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,k);W.SetGlobalBuffer(((__gm__ int8_t*)packed)+(k==5120?5701632:(n==3072?0:(n==1536?1179648:1769472))),n*(k/4));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ half*)y,n);
    // Every producer/consumer pair below has an explicit event, so this
    // variant can use fixed per-core storage without a TPipe event pool.
    AscendC::InitSocState();
    constexpr auto vec=TPosition::VECCALC;
    constexpr uint32_t maxK=5120, maxN=512, maxSpan=3072;
    constexpr uint32_t actBase=3*maxK, partBase=actBase+256;
    constexpr uint32_t scaleBase=partBase+maxN*4, resultBase=scaleBase+15360*4;
    LocalTensor<half> xv(vec,0,maxK),s(vec,scaleBase,2*15360);
    LocalTensor<int8_t> xl(vec,2*maxK,maxK);
    LocalTensor<float> act(vec,actBase,64),partial(vec,partBase,maxN);
    static_assert(resultBase+8*maxSpan<=120*1024,"UB capacity");
    LocalTensor<int32_t> z(vec,resultBase,2*maxSpan);
    LocalTensor<int8_t> a(TPosition::A1,0,maxK),b(TPosition::B2,0,maxN*256);
    LocalTensor<int32_t> o(TPosition::A1,maxK,2*maxSpan);
    const uint32_t span=C*N;
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    // Even with a 48 KiB tile, start pong at 64 KiB as for the 512-row tiles.
    constexpr uint32_t pong=maxN*128;
#ifdef KPLM_CUBE_FLAT
    // Adjacent 32-column strips have no gap in packed GM or in L0B.
    const uint16_t step=N/4;
    const LoadData2DDecompParamsV2 load(0,0,step,1,step,step,false,0,1);
#else
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,1);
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
#ifdef KPLM_CONTIGUOUS_HEAD
    // V=84480 -> 220 tiles of 384. Assign a contiguous 55-tile range to
    // each core for the head only. All other projections stay interleaved.
    bool contiguous=n==84480;
    uint32_t begin=contiguous?lane*55:lane;
    uint32_t limit=contiguous?begin+55:n/N;
    uint32_t increment=contiguous?1:cores;
#else
    uint32_t begin=lane,limit=n/N,increment=cores;
#endif
    for(uint32_t t=begin;t<limit;t+=increment){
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
                LoadData(b,W[(start+j*N)*32],load);
                // Let the first scale and weight transfers run during quant.
                if(t==begin && g==0 && j==0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
                MmadFix(o[h+j*N],a[(g+j)*128],b,cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
                LoadData(b[pong],W[(start+(j+1)*N)*32],load);
                SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
                MmadFix(o[h+(j+1)*N],a[(g+j+1)*128],b[pong],cfg);
                SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            }
            SetFlag<HardEvent::M_FIX>(slot);WaitFlag<HardEvent::M_FIX>(slot);
            DataCopy(z[h].ReinterpretCast<int8_t>(),o[h].ReinterpretCast<int8_t>(),span*4);
            SetFlag<HardEvent::FIX_V>(slot);WaitFlag<HardEvent::FIX_V>(slot);
            // MTE2 -> M -> FIX -> V also orders the scale transfer.
            PipeBarrier<PIPE_V>();
            #define ACCUMULATE(FIRST,LAST) accumulate<FIRST,LAST>(UB(half,xv),UB(float,partial),UB(int32_t,z[h]),UB(half,s[sh+g*N]),UB(float,act),N,g,C)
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
