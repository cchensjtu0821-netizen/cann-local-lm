#ifndef __KPLMW4GEMVTILINGDATA_HEADER__
#define __KPLMW4GEMVTILINGDATA_HEADER__
#include "kernel_tiling/kernel_tiling.h"
#ifdef ASCENDC_CPU_DEBUG
#include "kernel_log.h"
#else
#define __aicore__ [aicore]
#endif
class KplmW4GemvTilingData
{
public:
    uint32_t k = 1536;
    uint32_t n = 1536;
};

#define GET_TILING_DATA(tiling_data, tiling_arg)                                           \
    const KplmW4GemvTilingData tiling_data;

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)                \
    const tiling_struct tiling_data;

#define GET_TILING_DATA_MEMBER(tiling_type, member, var, tiling)                           \
    const tiling_type point##var;                                                          \
    auto& var = point##var.member;

#endif // __KPLMW4GEMVTILINGDATA_HEADER__

