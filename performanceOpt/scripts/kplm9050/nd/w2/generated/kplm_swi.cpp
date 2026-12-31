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

__simd_vf__ inline void swiglu(__ubuf__ half* y,__ubuf__ half* a,__ubuf__ half* b) {
    auto m=V::CreateMask<float>();
    for(uint16_t i=0;i<80;i++){
        F x,u,n,e,d,s,act,v; H h;
        loadHalf(x,a+16*i,m);loadHalf(u,b+16*i,m); V::Neg(n,x,m);V::Exp(e,n,m);
        V::Adds(d,e,1.f,m);V::Div(s,x,d,m); V::Cast<half,float,fh>(h,s,m);
        V::Cast<float,half,hf>(act,h,m);V::Mul(v,act,u,m);storeHalf(y+16*i,v,m);
    }
}
extern "C" __global__ __aicore__ void kplm_swi(GM_ADDR gu,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GlobalTensor<half> X,Y; X.SetGlobalBuffer((__gm__ half*)gu,10240);Y.SetGlobalBuffer((__gm__ half*)y,5120);
    uint32_t off=GetBlockIdx()*1280;
    // Each core owns three 1280-element FP16 vectors for gate, up and product.
    AscendC::InitSocState();
    LocalTensor<half> a(TPosition::VECCALC,0,3840);
    DataCopy(a,X[off],1280);DataCopy(a[1280],X[5120+off],1280);sync1<HardEvent::MTE2_V>();
    auto t=UB(half,a);swiglu(t+2560,t,t+1280);sync1<HardEvent::V_MTE3>();DataCopy(Y[off],a[2560],1280);
    PipeBarrier<PIPE_ALL>();
}
