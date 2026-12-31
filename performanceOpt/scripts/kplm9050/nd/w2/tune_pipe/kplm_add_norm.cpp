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

// One block can do the entire reduction, avoiding an inter-core barrier.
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
extern "C" __global__ __aicore__ void kplm_add_norm(GM_ADDR x,GM_ADDR b,GM_ADDR sum,GM_ADDR norm,GM_ADDR workspace,GM_ADDR tiling){
    if(GetBlockIdx())return;
    GlobalTensor<half> A,B,C,D;
    A.SetGlobalBuffer((__gm__ half*)x,1536);B.SetGlobalBuffer((__gm__ half*)b,1536);
    C.SetGlobalBuffer((__gm__ half*)sum,1536);D.SetGlobalBuffer((__gm__ half*)norm,1536);
    // Four 1536-element FP16 vectors hold both operands, the sum and the norm.
    AscendC::InitSocState();
    LocalTensor<half> a(TPosition::VECCALC,0,6144);
    DataCopy(a,A,1536);DataCopy(a[1536],B,1536);sync1<HardEvent::MTE2_V>();
    auto t=UB(half,a); addNorm(t+3072,t+4608,t,t+1536);
    sync1<HardEvent::V_MTE3>();DataCopy(C,a[3072],1536);DataCopy(D,a[4608],1536);
    PipeBarrier<PIPE_ALL>();
}
