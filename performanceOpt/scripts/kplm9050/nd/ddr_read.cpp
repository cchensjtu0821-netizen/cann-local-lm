// Bandwidth diagnostic only, reuses a private four-core port layout while compiling.
// Each port holds 64,880,640 distinct bytes. 32 bytes per core are returned to check the final sample.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void kplm_head_pick(GM_ADDR x,GM_ADDR packed,GM_ADDR scales,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    const uint32_t lane=GetBlockIdx();
    if(lane>=4)return;
    AscendC::InitSocState();
    GlobalTensor<int8_t> X,W,Y;
    X.SetGlobalBuffer((__gm__ int8_t*)x,3072);
    W.SetGlobalBuffer((__gm__ int8_t*)packed,64880640);
    Y.SetGlobalBuffer((__gm__ int8_t*)y,128);
    LocalTensor<int8_t> buf(TPosition::VECCALC,0,122880),ct(TPosition::VECCALC,122880,32);
    DataCopy(ct,X,32);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto p=ct.ReinterpretCast<uint32_t>();
    const uint32_t size=p.GetValue(0), count=p.GetValue(1), spread=p.GetValue(2), start=p.GetValue(3);
    if(size<1024 || size>61440 || (size&1023) || !count || count>16220160/size || start>=count)return;
    const uint32_t base=spread?lane*size:lane*16220160, stride=spread?4*size:size;
    // Moving the starting address makes every launch group sample a different part of each region.
    uint32_t index=start;
    for(uint32_t j=0;j+1<count;j++){
        DataCopy(buf[(j&1)*61440],W[base+index*stride],size);
        if(++index==count)index=0;
    }
    PipeBarrier<PIPE_ALL>();
    const uint32_t slot=((count-1)&1)*61440;
    DataCopy(buf[slot],W[base+index*stride],size);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Y[lane*32],buf[slot+size-32],32);
    PipeBarrier<PIPE_ALL>();
}
