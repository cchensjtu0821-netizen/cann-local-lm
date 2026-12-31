// Compile and disassemble only. Select CASE_ID=0..5. No graph registration.
#include "kernel_operator.h"
using namespace AscendC;
static_assert(__NPU_ARCH__==5101,"unexpected dav-l510 processor");
extern "C" __global__ __aicore__ void prefetch_arch_probe(GM_ADDR gm){
    GlobalTensor<uint64_t> x;x.SetGlobalBuffer((__gm__ uint64_t*)gm,4096);
#if CASE_ID == 1
    Prefetch(x,PrefetchParams(1,4096,0));
#elif CASE_ID == 2
    DataCachePreload(x,0);
#elif CASE_ID == 3
    MultiDataCachelinePreload(x,32);
#elif CASE_ID == 4
    SyncAll();
#elif CASE_ID == 5
    PipeBarrier<PIPE_ALL>();
#endif
}
