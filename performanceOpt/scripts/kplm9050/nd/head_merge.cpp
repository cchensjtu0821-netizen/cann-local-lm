// One block after kplm_head_pick. A graph dependency makes all four records
// visible before this runs. No inter-core polling or writable weight storage.
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void kplm_head_merge(GM_ADDR x,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GlobalTensor<uint16_t> X,Y;
    X.SetGlobalBuffer((__gm__ uint16_t*)x,64);
    Y.SetGlobalBuffer((__gm__ uint16_t*)y,16);
    AscendC::InitSocState();
    LocalTensor<uint16_t> rows(TPosition::VECCALC,0,64);
    DataCopy(rows,X,64);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    int32_t peak=-32768;
    uint32_t best=0,bestId=0,bad=0;
    for(uint32_t i=0;i<64;i+=16){
        const uint32_t raw=rows.GetValue(i),mag=raw&0x7fff;
        const int32_t key=(raw&0x8000)?-int32_t(mag):int32_t(mag);
        // The FP16 encodings of the two nonnegative ID fields are ordered
        // lexicographically just like the original full token IDs.
        const uint32_t id=(uint32_t(rows.GetValue(i+1))<<16)|rows.GetValue(i+2);
        bad|=uint32_t(rows.GetValue(i+3)!=0 || mag>=0x7c00);
        if(key>peak || (key==peak && id<bestId)){peak=key;bestId=id;best=i;}
    }
    rows.SetValue(best+3,uint16_t(bad?0x3c00:0));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(Y,rows[best],16);
    PipeBarrier<PIPE_ALL>();
}
