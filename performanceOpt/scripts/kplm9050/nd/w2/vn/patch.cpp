// CHW 512x512 FP16 -> 1024 non-overlapping 16x16x3 patch rows.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void kplm_pf_swi(GM_ADDR x,GM_ADDR product,GM_ADDR workspace,GM_ADDR tiling){
    InitSocState();
    GlobalTensor<half> X,Y;
    X.SetGlobalBuffer((__gm__ half*)x,3*512*512);
    Y.SetGlobalBuffer((__gm__ half*)product,1024*768);
    LocalTensor<half> buf(TPosition::VECCALC,0,2*32*768);
    // Per patch row and channel, transform 16x512 into 32 blocks of 16x16.
    // Each DMA reads one horizontal strip across 32 patches.
    const uint32_t lane=GetBlockIdx();
    for(uint32_t r=lane;r<32;r+=4){
        for(uint32_t c=0;c<3;c++){
            DataCopy(buf[c*16*512], X[c*512*512+r*16*512],16*512);
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        const DataCopyParams col(48,1,31,0);
        for(uint32_t j=0;j<32;j++)DataCopy(Y[(32*r+j)*768],buf[j*16],col);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}
