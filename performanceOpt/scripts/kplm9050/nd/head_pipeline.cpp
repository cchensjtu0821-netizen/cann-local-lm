// Kirin 9050 W4A8 head. Two complete 384 x 12 tiles alternate in L1 and UB.
// MTE2 decompresses the next pair while Cube consumes the current pair.
// FIX copies one tile at a time. Vector folds all groups and updates Top-1
// before the tile is released. The graph's four-way merge stays unchanged.
#include "kernel_operator.h"
using namespace AscendC;
namespace V=AscendC::Reg;
using F=V::RegTensor<float>;
using H=V::RegTensor<half>;
using I=V::RegTensor<int16_t>;
constexpr uint32_t k=1536,n=84480,G=k/128,N=384,cores=4,localCount=n/cores;
constexpr uint32_t tiles=localCount/N,span=G*N,pong=65536;
static_assert(n%(N*cores)==0 && localCount<32767 && N%64==0, "Invalid shard");
static_assert(G==12 && N*128<=pong, "L0B layout requires 12 groups of at most 64 KiB");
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
__simd_vf__ inline void quant(__ubuf__ int8_t* out,__ubuf__ half* in,__ubuf__ float* scale,__ubuf__ int16_t* state,uint16_t nr) {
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
    // Lane maxima, largest magnitudes, winning indices and next indices.
    auto h=V::CreateMask<int16_t>();
    I lo,zero,idx;
    V::Duplicate(lo,(int16_t)-32768,h);V::Duplicate(zero,(int16_t)0,h);
    V::Arange(idx,(int16_t)0);
    V::StoreAlign(state,lo,h);V::StoreAlign(state+32,zero,h);
    V::StoreAlign(state+64,zero,h);V::StoreAlign(state+96,idx,h);
}

// Each 64-channel block keeps its FP32 partials in registers across all
// twelve groups. Preserve the original multiply, add, scale and FP16 cast.
__simd_vf__ inline void scoreTile(__ubuf__ half* out,__ubuf__ int32_t* z,
    __ubuf__ half* scale,__ubuf__ float* act,__ubuf__ int16_t* state) {
    auto mask=V::CreateMask<float>();
    F a;V::LoadAlign(a,act);
    for(uint16_t i=0;i<N/64;i++){
        F r0,r1,r2,r3;
        V::Duplicate(r0,0.f,mask);V::Duplicate(r1,0.f,mask);
        V::Duplicate(r2,0.f,mask);V::Duplicate(r3,0.f,mask);
        for(uint16_t g=0;g<G;g++){
            #define GROUP(J) { \
                F f,s,p; V::RegTensor<int32_t> w; \
                V::LoadAlign(w,z+g*N+64*i+16*J);V::Cast<float,int32_t,zf>(f,w,mask); \
                loadHalf(s,scale+g*N+64*i+16*J,mask); \
                V::Mul(p,s,f,mask);V::Add(r##J,r##J,p,mask); \
            }
            GROUP(0) GROUP(1) GROUP(2) GROUP(3)
            #undef GROUP
        }
        #define FINISH(J) { F t;V::Mul(t,r##J,a,mask);storeHalf(out+64*i+16*J,t,mask); }
        FINISH(0) FINISH(1) FINISH(2) FINISH(3)
        #undef FINISH
    }
    // Read the rounded bits, including the sign of zero. The sign-magnitude
    // transform also orders subnormal scores without floating-point compares.
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    auto scores=(__ubuf__ int16_t*)out;
    auto m=V::CreateMask<int16_t>();
    I sign,zero,peak,maxAbs,idx,win;
    V::Duplicate(sign,(int16_t)-32768,m);V::Duplicate(zero,(int16_t)0,m);
    V::LoadAlign(peak,state);V::LoadAlign(maxAbs,state+32);
    V::LoadAlign(win,state+64);V::LoadAlign(idx,state+96);
    for(uint16_t i=0;i<N/32;i++){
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
    V::StoreAlign(state,peak,m);V::StoreAlign(state+32,maxAbs,m);
    V::StoreAlign(state+64,win,m);V::StoreAlign(state+96,idx,m);
}

// Strict greater-than above keeps the earliest hit in each lane. Min among
// tied lane winners selects the smallest token for either shard assignment.
// maxAbs covers every exponent, including negative infinities and all NaNs.
__simd_vf__ inline void finishTop1(__ubuf__ int16_t* result,__ubuf__ int16_t* state) {
    auto m=V::CreateMask<int16_t>();
    I peak,maxAbs,win;
    V::LoadAlign(peak,state);V::LoadAlign(maxAbs,state+32);V::LoadAlign(win,state+64);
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

#define UB(T,VV) ((__ubuf__ T*)(VV).GetPhyAddr())
template<HardEvent E> __aicore__ inline void sync1() {SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
// Pack exactly representable unsigned ID components (0..329) as FP16 bits.
// The leading one spills into the exponent, so add bias-1 (=14).
__aicore__ inline uint16_t idHalf(uint32_t x){
    if(!x)return 0;
    uint32_t e=63-CountLeadingZero(x);
    return uint16_t(((14+e)<<10)+(x<<(10-e)));
}

extern "C" __global__ __aicore__ void kplm_head_pick(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,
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
    constexpr uint32_t actBase=3*k, stateBase=actBase+64, scaleBase=stateBase+256;
    constexpr uint32_t resultBase=scaleBase+span*4, scoreBase=resultBase+span*8;
    static_assert(scoreBase+2*localCount<=112*1024,"Head scratch exceeds 112 KiB");
    LocalTensor<half> xv(vec,0,k),s(vec,scaleBase,2*span),scores(vec,scoreBase,localCount);
    LocalTensor<int8_t> xl(vec,2*k,k);
    LocalTensor<float> act(vec,actBase,16);
    LocalTensor<int16_t> state(vec,stateBase,128);
    LocalTensor<int32_t> z(vec,resultBase,2*span);
    LocalTensor<int8_t> a(TPosition::A1,0,k),b(TPosition::B2,0,2*pong);
    LocalTensor<int32_t> o(TPosition::A1,k,2*span);
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
#ifdef KPLM_CUBE_FLAT
    // Adjacent 32-column strips have no gap in packed GM or in L0B.
    const uint16_t step=N/4;
    const LoadData2DDecompParamsV2 load(0,0,step,1,step,step,false,0,3);
#else
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);
#endif

    // Prime both L0B buffers during activation quantization. Order the first
    // Cube reads after both the compressed weights and the L1 activation.
    DataCopy(xv,X,k);sync1<HardEvent::MTE2_V>();
    const uint32_t first=begin*span;
    DataCopy(s,S[first],span);
    LoadData(b,W[first*64],load);
    LoadData(b[pong],W[(first+N)*64],load);
    quant(UB(int8_t,xl),UB(half,xv),UB(float,act),UB(int16_t,state),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);
    sync1<HardEvent::MTE3_MTE2>();
    SetFlag<HardEvent::MTE2_M>(EVENT_ID0);SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

    for(uint32_t tile=0;tile<tiles;tile++){
        const uint32_t t=begin+stride*tile, base=t*span;
        const uint32_t slot=tile&1, h=slot*span;
        // Both weights g and g+1 are queued on entry. As soon as Cube has
        // read g, MTE2 can reuse that slot for g+2 independently of g+1.
        for(uint32_t g=0;g<G-2;g+=2){
            WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
            MmadFix(o[h+g*N],a[g*128],b,cfg);
            SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
            LoadData(b,W[(base+(g+2)*N)*64],load);
            SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
            MmadFix(o[h+(g+1)*N],a[(g+1)*128],b[pong],cfg);
            SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
            LoadData(b[pong],W[(base+(g+3)*N)*64],load);
            SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
        MmadFix(o[h+(G-2)*N],a[(G-2)*128],b,cfg);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
        MmadFix(o[h+(G-1)*N],a[(G-1)*128],b[pong],cfg);
        SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(slot);
        if(tile+1<tiles){
            // Reusing scale, L1 result and UB result slots is ordered by
            // V -> MTE2 -> M -> FIX. Nothing consumes the next tile yet.
            const uint32_t next=(t+stride)*span, other=slot^1;
            WaitFlag<HardEvent::V_MTE2>(other);
            DataCopy(s[other*span],S[next],span);
            WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
            LoadData(b,W[next*64],load);
            SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
            LoadData(b[pong],W[(next+N)*64],load);
            SetFlag<HardEvent::MTE2_M>(EVENT_ID1);
        }
        WaitFlag<HardEvent::M_FIX>(slot);
        DataCopy(z[h].ReinterpretCast<int8_t>(),o[h].ReinterpretCast<int8_t>(),span*4);
        SetFlag<HardEvent::FIX_V>(slot);WaitFlag<HardEvent::FIX_V>(slot);
        PipeBarrier<PIPE_V>();
        scoreTile(UB(half,scores)+tile*N,UB(int32_t,z[h]),UB(half,s[h]),
                  UB(float,act),UB(int16_t,state));
        SetFlag<HardEvent::V_MTE2>(slot);
#if KPLM_HEAD_LOGITS
        // Each tile keeps a distinct UB score range until the kernel exits.
        sync1<HardEvent::V_MTE3>();DataCopy(L[t*N],scores[tile*N],N);
#endif
    }
    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_V>();
    // Reuse the spent input buffer for two reduction outputs and a 32-byte record.
    auto out=xv.ReinterpretCast<uint16_t>();
    finishTop1(UB(int16_t,xv)+16,UB(int16_t,state));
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
