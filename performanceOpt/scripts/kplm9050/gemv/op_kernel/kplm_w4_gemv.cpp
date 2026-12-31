// One token, symmetric group-128. 128 output lanes per tile. Within each
// 32-bit word, each byte stores two adjacent output lanes at the same K.
#include "kernel_operator.h"
using namespace AscendC;
namespace V=AscendC::Reg;
template<V::RegLayout L>
__simd_callee__ inline void lane(V::RegTensor<half>& acc, V::RegTensor<uint16_t>& z,
                               __ubuf__ half* p, V::MaskReg& hm) {
    static constexpr V::CastTrait cast{L,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    V::RegTensor<half> w,a,tmp;
    V::Cast<half,int4x2_t,cast>(w,(V::RegTensor<int4x2_t>&)z,hm);
    V::LoadAlign<half,V::LoadDist::DIST_BRC_B16>(a,p);
    V::Mul(tmp,w,a,hm);
    V::Add(acc,acc,tmp,hm);
}
__simd_vf__ inline void dot(__ubuf__ half* out, __ubuf__ uint16_t* q, __ubuf__ half* scale, __ubuf__ half* x, uint32_t first) {
    auto hm=V::CreateMask<half>();
    for(uint16_t i=0;i<4;i++){
    V::RegTensor<half> acc,s,sum;
    V::Duplicate(acc,static_cast<half>(0),hm);
    for(uint16_t j=0;j<32;++j) {
        V::RegTensor<uint16_t> z;
        V::LoadAlign(z,q+128*j+32*i);
        lane<V::RegLayout::ZERO>(acc,z,x+4*j,hm);

        lane<V::RegLayout::TWO>(acc,z,x+4*j+2,hm);
        V::RegTensor<uint16_t> u;
        vshrs(u,z,(uint16_t)8,hm,__cce_simd::MODE_ZEROING); // ALT
        lane<V::RegLayout::ZERO>(acc,u,x+4*j+1,hm);
        lane<V::RegLayout::TWO>(acc,u,x+4*j+3,hm);
    }
    V::LoadAlign(s,scale+32*i);
    V::Mul(acc,acc,s,hm);
    if(!first){
        V::LoadAlign(sum,out+32*i);
        V::Add(acc,acc,sum,hm);
    }
    V::StoreAlign(out+32*i,acc,hm);
    }
}
extern "C" __global__ __aicore__ void kplm_w4_gemv(GM_ADDR x, GM_ADDR packed, GM_ADDR scales, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    const uint32_t k=tiling_data.k, n=tiling_data.n, groups=k/128;
    TPipe pipe;
    GlobalTensor<half> X,S,Y;
    GlobalTensor<uint16_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,k);
    S.SetGlobalBuffer((__gm__ half*)scales,n*groups);
    W.SetGlobalBuffer((__gm__ uint16_t*)packed,n*(k/4));
    Y.SetGlobalBuffer((__gm__ half*)y,n);
    TBuf<TPosition::VECCALC> bx,bq,bs,by;
    pipe.InitBuffer(bx,k*2); pipe.InitBuffer(bq,8192);
    pipe.InitBuffer(bs,256); pipe.InitBuffer(by,256);
    auto xl=bx.Get<half>(); auto raw=bq.Get<uint16_t>(); auto sl=bs.Get<half>(); auto yl=by.Get<half>();
    DataCopy(xl,X,k);
    PipeBarrier<PIPE_ALL>();
    for(uint32_t t=GetBlockIdx();t<n/128;t+=GetBlockNum()){
        for(uint32_t g=0;g<groups;++g){
            const uint32_t off=t*groups+g;
            DataCopy(raw,W[off*4096],4096);
            DataCopy(sl,S[off*128],128);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            dot((__ubuf__ half*)yl.GetPhyAddr(),(__ubuf__ uint16_t*)raw.GetPhyAddr(),
                (__ubuf__ half*)sl.GetPhyAddr(),(__ubuf__ half*)xl.GetPhyAddr()+128*g,g==0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(Y[t*128],yl,128);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
