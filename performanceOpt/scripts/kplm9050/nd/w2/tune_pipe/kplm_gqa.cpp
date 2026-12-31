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
#define UB(T,VV) ((__ubuf__ T*)(VV).GetPhyAddr())
template<HardEvent E> __aicore__ inline void sync1(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
__simd_callee__ inline void divisor(F& div,F& ss,float inv,V::MaskReg& m){
    F sum,br,avg,safe;
    V::Reduce<ReduceType::SUM>(sum,ss,m); V::Duplicate(br,sum,m);
    V::Muls(avg,br,inv,m); V::Adds(safe,avg,1e-6f,m); V::Sqrt(div,safe,m);
}

// 12 query heads, 6 KV heads, 128 lanes per head. Each core owns three queries.
// The position buffer carries cos[128], sin[128], and a bounded cache index.
__simd_vf__ inline void ropeNorm(__ubuf__ half* out,__ubuf__ half* x,__ubuf__ half* cs, uint32_t query){
    auto m=V::CreateMask<float>(); auto h=V::CreateMask<half>();
    F ss,d;V::Duplicate(ss,0.f,m);
    for(uint16_t i=0;i<8;i++){
        F a,b;loadHalf(a,x+16*i,m);V::Mul(b,a,a,m);V::Add(ss,ss,b,m);
    }
    divisor(d,ss,1.f/128,m);
    for(uint16_t i=0;i<4;i++){
        F a,b,u,v; H l,r,c,s,lc,rs,rc,ls,q1,q2;
        loadHalf(a,x+16*i,m);loadHalf(b,x+64+16*i,m);
        V::Div(u,a,d,m);V::Div(v,b,d,m);V::Cast<half,float,fh>(l,u,m);V::Cast<half,float,fh>(r,v,m);
        V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(c,cs+16*i);
        V::LoadAlign<half,V::LoadDist::DIST_UNPACK_B16>(s,cs+128+16*i);
        V::Mul(lc,l,c,h);V::Mul(rs,r,s,h);V::Mul(rc,r,c,h);V::Mul(ls,l,s,h);
        V::Sub(q1,lc,rs,h);V::Add(q2,rc,ls,h);
        if(query){
            V::Muls(q1,q1,(half)0.0883883476483f,h);V::Muls(q2,q2,(half)0.0883883476483f,h);
        }
        V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(out+16*i,q1,m);
        V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(out+64+16*i,q2,m);
    }
}
// The optional path keeps each 128-element head in eight registers. Do not
// reassociate FP32 sums: the two paths should produce identical cached states.
#define HEAD_SLICES(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
__simd_vf__ inline void score(__ubuf__ float* scores,__ubuf__ half* q,__ubuf__ half* keys,uint16_t count){
    auto m=V::CreateMask<float>();
    F neg;V::Duplicate(neg,-10000.f,m);
    V::StoreAlign(scores+((count-1)/16)*16,neg,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_STORE>();
#ifdef KPLM_UNROLL_GQA
    #define READ_QUERY(J) F q##J; loadHalf(q##J,q+16*J,m);
    HEAD_SLICES(READ_QUERY)
    #undef READ_QUERY
#endif
    for(uint16_t i=0;i<count;i++){
        F acc,r; V::Duplicate(acc,0.f,m);
#ifdef KPLM_UNROLL_GQA
        #define DOT_SLICE(J) { F b,u; loadHalf(b,keys+128*i+16*J,m); V::Mul(u,q##J,b,m); V::Add(acc,acc,u,m); }
        HEAD_SLICES(DOT_SLICE)
        #undef DOT_SLICE
#else
        for(uint16_t j=0;j<8;j++){
            F a,b,u;loadHalf(a,q+16*j,m);loadHalf(b,keys+128*i+16*j,m);
            V::Mul(u,a,b,m);V::Add(acc,acc,u,m);
        }
#endif
        V::Reduce<ReduceType::SUM>(r,acc,m);
        V::StoreAlign<float,V::StoreDist::DIST_FIRST_ELEMENT_B32>(scores+i,r,m);
    }
}
__simd_vf__ inline void softmax(__ubuf__ float* scores, uint16_t rows){
    auto m=V::CreateMask<float>();
    F peak,mx,br,acc,total,den;
    V::Duplicate(peak,-10000.f,m);V::Duplicate(acc,0.f,m);
    for(uint16_t i=0;i<rows;i++){
        F a;V::LoadAlign(a,scores+16*i);V::Max(peak,peak,a,m);
    }
    V::Reduce<ReduceType::MAX>(mx,peak,m);V::Duplicate(br,mx,m);
    for(uint16_t i=0;i<rows;i++){
        F a,x,t;V::LoadAlign(a,scores+16*i);V::Sub(x,a,br,m);V::Exp(t,x,m);
        V::Add(acc,acc,t,m);V::StoreAlign(scores+16*i,t,m);
    }
    V::Reduce<ReduceType::SUM>(total,acc,m);V::Duplicate(den,total,m);
    V::LocalMemBar<V::MemType::VEC_STORE,V::MemType::VEC_LOAD>();
    for(uint16_t i=0;i<rows;i++){
        F t,u;H h;
        V::LoadAlign(t,scores+16*i);V::Div(u,t,den,m);
        V::Cast<half,float,fh>(h,u,m);V::Cast<float,half,hf>(t,h,m);
        V::StoreAlign(scores+16*i,t,m);
    }
}
__simd_vf__ inline void contextVec(__ubuf__ half* out,__ubuf__ float* scores,__ubuf__ half* values,uint16_t count){
    auto m=V::CreateMask<float>();
#ifdef KPLM_UNROLL_GQA
    #define ZERO_ACC(J) F z##J; V::Duplicate(z##J,0.f,m);
    HEAD_SLICES(ZERO_ACC)
    #undef ZERO_ACC
    for(uint16_t i=0;i<count;i++){
        F prob; V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(prob,scores+i);
        #define WEIGHTED_SUM(J) { F val,p; loadHalf(val,values+128*i+16*J,m); V::Mul(p,prob,val,m); V::Add(z##J,z##J,p,m); }
        HEAD_SLICES(WEIGHTED_SUM)
        #undef WEIGHTED_SUM
    }
    #define STORE_ACC(J) storeHalf(out+16*J,z##J,m);
    HEAD_SLICES(STORE_ACC)
    #undef STORE_ACC
#else
    for(uint16_t j=0;j<8;j++){
        F acc;V::Duplicate(acc,0.f,m);
        for(uint16_t i=0;i<count;i++){
            F val,prob,p;loadHalf(val,values+128*i+16*j,m);
            V::LoadAlign<float,V::LoadDist::DIST_BRC_B32>(prob,scores+i);
            V::Mul(p,prob,val,m);V::Add(acc,acc,p,m);
        }
        storeHalf(out+16*j,acc,m);
    }
#endif
}
#undef HEAD_SLICES
extern "C" __global__ __aicore__ void kplm_gqa(GM_ADDR qkv,GM_ADDR position,GM_ADDR history,GM_ADDR att,GM_ADDR delta,GM_ADDR workspace,GM_ADDR tiling){
    GlobalTensor<half> X,R,KV,Y,D;
    X.SetGlobalBuffer((__gm__ half*)qkv,3072); R.SetGlobalBuffer((__gm__ half*)position,288);
    KV.SetGlobalBuffer((__gm__ half*)history,393216);Y.SetGlobalBuffer((__gm__ half*)att,1536);
    D.SetGlobalBuffer((__gm__ half*)delta,1536);
    // UB byte offsets: inputs and outputs at 0, FP32 scores at 2560,
    // and a 256 x 128 FP16 history window at 4096 (shared by K and V).
    AscendC::InitSocState();
    LocalTensor<half> t(TPosition::VECCALC,0,35840);
    LocalTensor<float> f(TPosition::VECCALC,2560,256);
    auto buf=t[2048];
    DataCopy(t,R,288);sync1<HardEvent::MTE2_S>();
    const uint32_t pos=uint32_t(t.ReinterpretCast<uint16_t>().GetValue(256))&255;
    for(uint32_t h=GetBlockIdx();h<12;h+=4){
        uint32_t kv=h/2;
        DataCopy(t[320],X[h*128],128);DataCopy(t[448],X[1536+kv*128],128);
        sync1<HardEvent::MTE2_V>();
        if(pos)DataCopy(buf,KV[kv*32768],pos*128);
        auto a=UB(half,t);auto bank=UB(half,buf);
        ropeNorm(a+576,a+320,a,1);ropeNorm(bank+pos*128,a+448,a,0);
        sync1<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        if(!(h&1)){sync1<HardEvent::V_MTE3>();DataCopy(D[kv*128],buf[pos*128],128);}
        score(UB(float,f),a+576,bank,pos+1);
        PipeBarrier<PIPE_ALL>();
        if(pos)DataCopy(buf,KV[(6+kv)*32768],pos*128);
        DataCopy(buf[pos*128],X[2304+kv*128],128);
        softmax(UB(float,f),(pos+16)/16);
        sync1<HardEvent::MTE2_V>();PipeBarrier<PIPE_V>();
        contextVec(a+704,UB(float,f),bank,pos+1);
        sync1<HardEvent::V_MTE3>();
        DataCopy(Y[h*128],t[704],128);
        if(!(h&1))DataCopy(D[768+kv*128],buf[pos*128],128);
        PipeBarrier<PIPE_ALL>();
    }
}
