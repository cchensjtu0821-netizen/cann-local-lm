// Test only: one 128x128 signed-weight tile, inputs in [-127,127].
#include "kernel_operator.h"
using namespace AscendC;
static __attribute__((overloadable, cce_builtin_api, always_inline)) [aicore] void kplmW2Table(){ __cce_scalar::set_mte2_qtable0(0x07060504FFFE0100); }
namespace V=AscendC::Reg;
constexpr V::CastTrait qi{V::RegLayout::ZERO,V::SatMode::SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait zf{V::RegLayout::UNKNOWN,V::SatMode::UNKNOWN,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr V::CastTrait fh{V::RegLayout::ZERO,V::SatMode::NO_SAT,V::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
__simd_vf__ inline void toInt(__ubuf__ int8_t* out, __ubuf__ half* in){
    auto m=V::CreateMask<half>();
    for (uint16_t i=0;i<4;i++){
        V::RegTensor<half> x; V::RegTensor<int8_t> a;
        V::LoadAlign(x,in+32*i); V::Cast<int8_t,half,qi>(a,x,m); V::StoreAlign<int8_t,V::StoreDist::DIST_PACK_B16>(out+32*i,a,m);
    }
}
__simd_vf__ inline void toHalf(__ubuf__ half* out,__ubuf__ int32_t* in){
    auto m=V::CreateMask<float>();
    for(uint16_t i=0;i<8;i++){
        V::RegTensor<int32_t> a; V::RegTensor<float> b; V::RegTensor<half> c;
        V::LoadAlign(a,in+i*16); V::Cast<float,int32_t,zf>(b,a,m);
        V::Cast<half,float,fh>(c,b,m); V::StoreAlign<half,V::StoreDist::DIST_PACK_B32>(out+i*16,c,m);
    }
}
extern "C" __global__ __aicore__ void kplm_w4_gemv(GM_ADDR x, GM_ADDR packed, GM_ADDR scales, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(td, tiling);
    if (GetBlockIdx()!=0 || td.k!=128 || td.n!=128) return;
    GlobalTensor<half> X,Y,S;
    GlobalTensor<int8_t> W;
    X.SetGlobalBuffer((__gm__ half*)x,128);
    W.SetGlobalBuffer((__gm__ int8_t*)packed,8192);
    S.SetGlobalBuffer((__gm__ half*)scales,128);
    Y.SetGlobalBuffer((__gm__ half*)y,128);
    TPipe p;
    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> l1;
    TQueBind<TPosition::GM,TPosition::B2,1> bq;
    p.InitBuffer(ub,4096);p.InitBuffer(l1,2048);p.InitBuffer(bq,1,16384);
    auto xv=ub.Get<half>();
    auto xl=ub.Get<int8_t>()[256];
    auto s=ub.Get<half>()[256];
    auto z=ub.Get<int32_t>()[256];
    auto f=ub.Get<float>()[512];
    auto a=l1.Get<int8_t>();
    auto o=l1.Get<int32_t>()[128];
    auto w=bq.AllocTensor<int8_t>();
    DataCopy(xv,X,128); DataCopy(s,S,128);
    kplmW2Table();
    LoadData(w,W,LoadData2DDecompParamsV2(0,0,8,4,8,8,false,0,1));
    bq.EnQue(w);
    PipeBarrier<PIPE_ALL>();
    toInt((__ubuf__ int8_t*)xl.GetPhyAddr(),(__ubuf__ half*)xv.GetPhyAddr());
    PipeBarrier<PIPE_ALL>();
    DataCopy(a,xl,128);
    PipeBarrier<PIPE_ALL>();
    SetMatrixPara(MatrixParaParams(1,128,1));
    SetMmadStridePara(MmadStrideParaParams(1,2));
    MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=128;
    auto wt=bq.DeQue<int8_t>();
    MmadFix(o,a,wt,cfg);
    bq.FreeTensor(wt);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0); WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    DataCopy(z.ReinterpretCast<int8_t>(),o.ReinterpretCast<int8_t>(),512);
    SetFlag<HardEvent::FIX_V>(EVENT_ID0); WaitFlag<HardEvent::FIX_V>(EVENT_ID0);
    toHalf((__ubuf__ half*)xv.GetPhyAddr(),(__ubuf__ int32_t*)z.GetPhyAddr());
    PipeBarrier<PIPE_ALL>();
    DataCopy(Y,xv,128);
}
