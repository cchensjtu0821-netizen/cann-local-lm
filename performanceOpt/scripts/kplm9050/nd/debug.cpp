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
__simd_vf__ inline void dequant(__ubuf__ half* out,__ubuf__ int32_t* z,__ubuf__ half* scale,
                                __ubuf__ float* act,uint16_t groups,uint16_t n) {
    auto m=V::CreateMask<float>();
    F a;V::LoadAlign(a,act);
    for(uint16_t i=0;i<n/16;i++){
        F acc;V::Duplicate(acc,0.f,m);
        for(uint16_t g=0;g<groups;g++){
            F f,s,p;V::RegTensor<int32_t> w;
            V::LoadAlign(w,z+g*n+16*i);V::Cast<float,int32_t,zf>(f,w,m);
            loadHalf(s,scale+g*n+16*i,m);
            V::Mul(p,s,f,m);V::Add(acc,acc,p,m);
        }
        F t;V::Mul(t,acc,a,m);storeHalf(out+16*i,t,m);
    }
}
#define UB(T,VV) ((__ubuf__ T*)(VV).GetPhyAddr())
template<HardEvent E> __aicore__ inline void sync1() {SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
extern "C" __global__ __aicore__ void kplm_w4_gemv(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(td,tiling);
    const uint32_t k=td.k,n=td.n,G=k/128;
    const uint32_t N=n%384==0?384:(n%512==0?512:128);
    const uint32_t lane=GetBlockIdx(), cores=GetBlockNum();
    if(lane>0 || lane>=n/N || G*N>15360 || k>5120)return;
    GlobalTensor<half> X,Y,S;GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,k);W.SetGlobalBuffer((__gm__ int8_t*)packed,n*(k/2));
    S.SetGlobalBuffer((__gm__ half*)scales,n*G);Y.SetGlobalBuffer((__gm__ half*)y,n);
    TPipe p;
    TBuf<TPosition::VECCALC> ub,vs,vz;
    TBuf<TPosition::A1> l1;
    TQueBind<TPosition::GM,TPosition::B2,2> bq;
    p.InitBuffer(ub,k*3+1088);p.InitBuffer(vs,G*N*2);p.InitBuffer(vz,G*N*4);
    p.InitBuffer(l1,k+G*N*4);p.InitBuffer(bq,2,N*128);
    auto xv=ub.Get<half>();auto xl=ub.Get<int8_t>()[2*k+1024];auto act=ub.Get<float>()[k*3/4+256];
    auto a=l1.Get<int8_t>();auto o=l1.Get<int32_t>()[k/4];auto z=vz.Get<int32_t>();auto s=vs.Get<half>();
    DataCopy(xv,X,k);sync1<HardEvent::MTE2_V>();
    quant(UB(int8_t,xl),UB(half,xv),UB(float,act),k/16);
    sync1<HardEvent::V_MTE3>();DataCopy(a,xl,k);PipeBarrier<PIPE_ALL>();
    EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=N;
    const uint16_t step=N/16;
    const LoadData2DDecompParamsV2 load(0,0,step,4,step,step,false,0,3);
    for(uint32_t t=lane;t<n/N;t+=cores){
        const uint32_t start=t*G*N;
        DataCopy(s,S[start],G*N);
        for(uint32_t g=0;g<G;++g){
            auto b=bq.AllocTensor<int8_t>();
            LoadData(b,W[(start+g*N)*64],load);bq.EnQue(b);
            auto u=bq.DeQue<int8_t>();MmadFix(o[g*N],a[g*128],u,cfg);bq.FreeTensor(u);
        }
        sync1<HardEvent::M_FIX>();
        DataCopy(z.ReinterpretCast<int8_t>(),o.ReinterpretCast<int8_t>(),G*N*4);
        sync1<HardEvent::FIX_V>();sync1<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y,xl.ReinterpretCast<half>(),768);
        DataCopy(Y[768],act.ReinterpretCast<half>(),32);
        DataCopy(Y[800],s,32);
        DataCopy(Y[832],z.ReinterpretCast<half>(),640);
        DataCopy(Y[1472],xv,64);
        return;
        sync1<HardEvent::V_MTE3>();DataCopy(Y[t*N],xv,N);
        PipeBarrier<PIPE_ALL>();
    }
}
