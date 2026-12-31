#ifndef __KPLM_W4_GEMV__KERNEL_FUN_H__
#define __KPLM_W4_GEMV__KERNEL_FUN_H__

#undef __global__
#define __global__ inline
#include "/home/admin/kplm_random_1b/custom9050/tools/platform/kirin9050/ops/impl/custom/kplm_w4_gemv.cpp"
#include "kernel_utils.h"
#include "inner_interface/inner_kernel_operator_intf.h"
#undef __global__
#if ASCENDC_CPU_DEBUG
#define __global__
#else
#define __global__ __attribute__((cce_kernel))
#endif

extern "C" __global__ [aicore] void auto_gen_kplm_w4_gemv_kernel(GM_ADDR x_in__, GM_ADDR packed_in__, GM_ADDR scales_in__, GM_ADDR y_out_, GM_ADDR workspace)
{
#ifdef ASCENDC_DUMP
#ifdef NPU_DUMP
    dump_out_ += AscendC::DUMP_CORE_COUNT * 1048576;
#else
    workspace += AscendC::DUMP_CORE_COUNT * 1048576;
#endif // NPU_DUMP
#endif // ASCENDC_DUMP
#ifdef NPU_DUMP
    AscendC::SetSysWorkspaceForce(dump_out_);
#else
    AscendC::SetSysWorkspaceForce(workspace);
#endif // NPU_DUMP
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
#ifdef ASCENDC_DUMP
    constexpr uint32_t ASCENDC_DUMP_SIZE = 123;
    AscendC::InitDump(false, ASCENDC_DUMP_SIZE);
#endif
    kplm_w4_gemv(x_in__, packed_in__, scales_in__, y_out_, usrWorkspace, nullptr);
}

#endif
