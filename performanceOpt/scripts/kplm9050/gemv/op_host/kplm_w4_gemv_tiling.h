
#ifndef OP_HOST_KPLMW4GEMV_TILING_H
#define OP_HOST_KPLMW4GEMV_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(KplmW4GemvTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(KplmW4Gemv, KplmW4GemvTilingData)
}

#endif // OP_HOST_KPLMW4GEMV_TILING_H
