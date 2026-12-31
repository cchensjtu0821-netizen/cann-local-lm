#define KPLM_HEAD_LOGITS 1
// Kirin 9050, one W4A8 lm_head step. Four cores each score 55 tiles.
// Quantization, decompression and FP32 group accumulation match cube_static.cpp.
// All 21,120 rounded scores per core stay in UB. KPLM_HEAD_LOGITS=1 additionally
// exports the 84,480 FP16 scores in global token order for an audit build.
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
static_assert(C==4 || C==2, "Chunk must divide 12 and contain pairs");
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
constexpr uint32_t k=1536,n=84480,G=k/128,N=384,cores=4,localCount=n/cores;
static_assert(n%(N*cores)==0 && localCount<32767, "Shard must fit signed 16-bit indices");

// Negative sign-magnitude FP16 bits map to -magnitude, positive to magnitude.
// This compares both signed zeros equal and preserves ordering even for half
// subnormals on targets with flush-to-zero arithmetic. Check *every* exponent
// via the largest absolute key, including negative infinities and all NaNs.
__simd_vf__ inline void localTop1(__ubuf__ int16_t* result, __ubuf__ int16_t* scores) {
    using I=V::RegTensor<int16_t>;
    auto m=V::CreateMask<int16_t>();
    I sign,zero,peak,maxAbs,idx,win;
    V::Duplicate(sign,(int16_t)-32768,m);
    V::Duplicate(zero,(int16_t)0,m);
    V::Duplicate(peak,(int16_t)-32768,m);
    V::Duplicate(maxAbs,(int16_t)0,m);
    V::Duplicate(win,(int16_t)0,m);
    V::Arange(idx,(int16_t)0);
    for(uint16_t i=0;i<localCount/32;i++){
        I raw,rev,key,mag;
        V::MaskReg negative,gt;
        V::LoadAlign(raw,scores+32*i);
        V::Compare<int16_t,CMPMODE::LT>(negative,raw,zero,m);
        V::Sub(rev,sign,raw,negative);
        V::Select(key,rev,raw,negative);
        V::Abs(mag,key,m);
        V::Max(maxAbs,maxAbs,mag,m);
        V::Compare<int16_t,CMPMODE::GT>(gt,key,peak,m);
        V::Select(win,idx,win,gt);
        V::Max(peak,peak,key,m);
        V::Adds(idx,idx,(int16_t)32,m);
    }
    I high,br,missing,tied,first,flag;
    V::MaskReg eq;
    V::Reduce<ReduceType::MAX>(high,peak,m);
    V::Duplicate(br,high,m);
    V::Compare<int16_t,CMPMODE::EQ>(eq,peak,br,m);
    V::Duplicate(missing,(int16_t)32767,m);
    V::Select(tied,win,missing,eq);
    V::Reduce<ReduceType::MIN>(first,tied,m);
    V::Reduce<ReduceType::MAX>(flag,maxAbs,m);
    V::StoreAlign<int16_t,V::StoreDist::DIST_FIRST_ELEMENT_B16>(result,first,m);
    V::StoreAlign<int16_t,V::StoreDist::DIST_FIRST_ELEMENT_B16>(result+1,flag,m);
}

// Pack exactly representable unsigned ID components (0..329) as FP16 bits.
// The leading one spills into the exponent, so add bias-1 (=14).
__aicore__ inline uint16_t idHalf(uint32_t x){
    if(!x)return 0;
    uint32_t e=63-CountLeadingZero(x);
    return uint16_t(((14+e)<<10)+(x<<(10-e)));
}

extern "C" __global__ __aicore__ void kplm_head_debug(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,
#if KPLM_HEAD_LOGITS
    GM_ADDR logits,
#endif
    GM_ADDR workspace,GM_ADDR tiling){
    const uint32_t lane=GetBlockIdx();
#if KPLM_CONTIGUOUS_HEAD
    const uint32_t begin=lane*(localCount/N),stride=1;
#else
    const uint32_t begin=lane,stride=cores;
#endif
    GlobalTensor<half> X,S;GlobalTensor<int8_t> W;GlobalTensor<uint16_t> Y;
    X.SetGlobalBuffer((__gm__ half*)x,k);W.SetGlobalBuffer((__gm__ int8_t*)packed,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ uint16_t*)y,cores*16);
#if KPLM_HEAD_LOGITS
    GlobalTensor<half> L;L.SetGlobalBuffer((__gm__ half*)logits,n);
#endif
    AscendC::InitSocState();
    constexpr auto vec=TPosition::VECCALC;
    constexpr uint32_t span=C*N,actBase=3*k,partBase=actBase+64;
    constexpr uint32_t scaleBase=partBase+N*4,resultBase=scaleBase+G*N*4;
    constexpr uint32_t scoreBase=resultBase+span*8;
    static_assert(scoreBase+2*localCount<=96*1024,"Head scratch exceeds 96 KiB");
    LocalTensor<half> xv(vec,0,k),s(vec,scaleBase,2*G*N),scores(vec,scoreBase,localCount);
    LocalTensor<int8_t> xl(vec,2*k,k);
    LocalTensor<float> act(vec,actBase,16),partial(vec,partBase,N);
    LocalTensor<int32_t> z(vec,resultBase,2*span);
    LocalTensor<int8_t> a(TPosition::A1,0,k),b(TPosition::B2,0,2*65536);
    LocalTensor<int32_t> o(TPosition::A1,k,2*span);
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    // Even with a 48 KiB tile, start pong at 64 KiB as for the 512-row tiles.
    constexpr uint32_t pong=65536;
#ifdef KPLM_CUBE_FLAT
    // Adjacent 32-column strips have no gap in packed GM or in L0B.
    const uint16_t step=N/4;
    const LoadData2DDecompParamsV2 load(0,0,step,1,step,step,false,0,3);
#else
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);
#endif

    // Seed the two L0B and two result slots. A result slot is released only
    // after V has consumed both its scales and its FIX output.
    SetFlag<HardEvent::M_MTE2>(EVENT_ID0);SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    DataCopy(xv,X,k);sync1<HardEvent::MTE2_V>();
    quant(UB(int8_t,xl),UB(half,xv),UB(float,act),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

    uint32_t slot=0, scaleSlot=0;
    for(uint32_t tile=0;tile<localCount/N;tile++){
        const uint32_t t=begin+stride*tile;
        // Scale DMA is contiguous for the whole tile. Reusing this tile's
        // scale slot is safe once the output chunk from two iterations ago
        // completed. Each intervening tile contains at least three chunks.
        const uint32_t sh=scaleSlot*G*N, base=t*G*N;
        for(uint32_t g=0;g<G;g+=C){
            const uint32_t h=slot*span, start=base+g*N;
            WaitFlag<HardEvent::V_MTE2>(slot);
            if(!g) DataCopy(s[sh],S[base],G*N);
            for(uint32_t j=0;j<C;j+=2){
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                LoadData(b,W[(start+j*N)*64],load);
                // Let the first scale and weight transfers run during quant.
                if(tile==0 && g==0 && j==0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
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
            SetFlag<HardEvent::M_FIX>(slot);WaitFlag<HardEvent::M_FIX>(slot);
            DataCopy(z[h].ReinterpretCast<int8_t>(),o[h].ReinterpretCast<int8_t>(),span*4);
            SetFlag<HardEvent::FIX_V>(slot);WaitFlag<HardEvent::FIX_V>(slot);
            // MTE2 -> M -> FIX -> V also orders the scale transfer.
            PipeBarrier<PIPE_V>();
            #define ACCUMULATE(FIRST,LAST) accumulate<FIRST,LAST>(UB(half,scores)+tile*N,UB(float,partial),UB(int32_t,z[h]),UB(half,s[sh+g*N]),UB(float,act),N)
            if(g==0) {
                ACCUMULATE(true,false);
            } else if(g+C==G) {
                ACCUMULATE(false,true);
#if KPLM_HEAD_LOGITS
                // Each tile gets a distinct UB address, so it is never overwritten.
                sync1<HardEvent::V_MTE3>();DataCopy(L[t*N],scores[tile*N],N);
#endif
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
    PipeBarrier<PIPE_V>();
    // Reuse the spent input buffer for two reduction outputs and a 32-byte record.
    auto out=xv.ReinterpretCast<uint16_t>();
    localTop1(UB(int16_t,xv)+16,UB(int16_t,scores));
    sync1<HardEvent::V_S>();
    const uint32_t win=out.GetValue(16);
    const bool invalid=out.GetValue(17)>=0x7c00 || win>=localCount;
    const uint32_t id=begin*N+win+(stride-1)*(win/N)*N;
    out.SetValue(0,invalid?uint16_t(0):scores.ReinterpretCast<uint16_t>().GetValue(win));
    out.SetValue(1,invalid?uint16_t(0):idHalf(id>>8));
    out.SetValue(2,invalid?uint16_t(0):idHalf(id&255));
    out.SetValue(3,uint16_t(invalid?0x3c00:0));
    auto words=out.ReinterpretCast<uint32_t>();
    for(uint32_t j=2;j<8;j++)words.SetValue(j,uint32_t(0));
    sync1<HardEvent::S_MTE3>();DataCopy(Y[lane*16],out,16);
    PipeBarrier<PIPE_ALL>();
}
