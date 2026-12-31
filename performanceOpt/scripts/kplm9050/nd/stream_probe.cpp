// Diagnostic only. Private KplmBank signature, 28 serial operations, one graph.
// Every 24 KiB compressed group represents 384 x 128 INT4 elements.
#include "kernel_operator.h"
using namespace AscendC;
template<HardEvent E> __aicore__ inline void sync1(){SetFlag<E>(EVENT_ID0);WaitFlag<E>(EVENT_ID0);}
extern "C" __global__ __aicore__ void kplm_bank(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    constexpr uint32_t bytes=24576, pitch=65536;
    const uint32_t lane=GetBlockIdx();
    if(lane>=4)return;
    GlobalTensor<int8_t> W,Y,X,S;
    X.SetGlobalBuffer((__gm__ int8_t*)x,3072);
    S.SetGlobalBuffer((__gm__ int8_t*)scales,36864);
    W.SetGlobalBuffer((__gm__ int8_t*)packed,15335424);
    Y.SetGlobalBuffer((__gm__ int8_t*)y,3072);
    AscendC::InitSocState();
    LocalTensor<int8_t> buf(TPosition::VECCALC,0,4*bytes);
    LocalTensor<int8_t> carry(TPosition::VECCALC,4*bytes,768);
    LocalTensor<int8_t> pars(TPosition::VECCALC,4*bytes+768,160);
    DataCopy(carry,X[lane*768],768);
    DataCopy(pars,S,160);
    sync1<HardEvent::MTE2_S>();
    auto ctrl=pars.ReinterpretCast<uint16_t>();
    const uint32_t mode=ctrl.GetValue(0), rounds=ctrl.GetValue(1),hot=ctrl.GetValue(2);
    if(mode>2||rounds==0||rounds>13)return;
    if(mode==0){
        for(uint32_t t=0;t<rounds;t++){
            uint32_t off=((hot?0:t)*4+lane)*12*bytes;
            for(uint32_t j=0;j<12;j++) {
                if(t+1==rounds && j==11)PipeBarrier<PIPE_ALL>();
                DataCopy(buf[(j&3)*bytes],W[off+j*bytes],bytes);
            }
        }
        sync1<HardEvent::MTE2_S>();
        const uint32_t sample=buf[3*bytes].ReinterpretCast<uint32_t>().GetValue(0);
        auto q=carry.ReinterpretCast<uint32_t>();
        q.SetValue(0,q.GetValue(0)+sample);
    }else{
        LocalTensor<int8_t> a(TPosition::A1,0,128),b(TPosition::B2,0,pitch*2);
        LocalTensor<int32_t> o(TPosition::A1,512,768);
        EnableS4ToS8();SetMatrixPara(MatrixParaParams(1,128,1));SetMmadStridePara(MmadStrideParaParams(1,2));
        MmadFixParams cfg;cfg.gemvCtrl=true;cfg.biasMatrixInitVal=true;cfg.n=384;
        const LoadData2DDecompParamsV2 load(0,0,24,4,24,24,false,0,3);
        PipeBarrier<PIPE_ALL>();DataCopy(a,pars[32],128);PipeBarrier<PIPE_ALL>();
        if(mode==1){
            for(uint32_t t=0;t<rounds;t++){
                uint32_t off=((hot?0:t)*4+lane)*12*bytes;
                for(uint32_t j=0;j<12;j+=2){
                    LoadData(b,W[off+j*bytes],load);
                    if(t+1==rounds && j==10)PipeBarrier<PIPE_ALL>();
                    LoadData(b[pitch],W[off+(j+1)*bytes],load);
                }
            }
            PipeBarrier<PIPE_ALL>();
            MmadFix(o[384],a,b[pitch],cfg);
        }else{
            SetFlag<HardEvent::M_MTE2>(EVENT_ID0);SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
            for(uint32_t t=0;t<rounds;t++){
                uint32_t off=((hot?0:t)*4+lane)*12*bytes;
                for(uint32_t j=0;j<12;j+=2){
                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                    LoadData(b,W[off+j*bytes],load);
                    SetFlag<HardEvent::MTE2_M>(EVENT_ID0);WaitFlag<HardEvent::MTE2_M>(EVENT_ID0);
                    MmadFix(o,a,b,cfg);SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
                    LoadData(b[pitch],W[off+(j+1)*bytes],load);
                    SetFlag<HardEvent::MTE2_M>(EVENT_ID1);WaitFlag<HardEvent::MTE2_M>(EVENT_ID1);
                    MmadFix(o[384],a,b[pitch],cfg);SetFlag<HardEvent::M_MTE2>(EVENT_ID1);
                }
            }
            WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        }
        sync1<HardEvent::M_FIX>();
        DataCopy(buf,o[384].ReinterpretCast<int8_t>(),1536);
        PipeBarrier<PIPE_ALL>();
        auto q=carry.ReinterpretCast<uint32_t>();
        q.SetValue(0,q.GetValue(0)+buf.ReinterpretCast<uint32_t>().GetValue(0));
    }
    sync1<HardEvent::S_MTE3>(); DataCopy(Y[lane*768],carry,768); PipeBarrier<PIPE_ALL>();
}
