#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_hiai_reg.h"
namespace hiai {

HIAI_REG_OP(KplmW4Gemv)
.HIAI_INPUT(x, TensorType({ALL}))
.HIAI_INPUT(packed, TensorType({ALL}))
.HIAI_INPUT(scales, TensorType({ALL}))
.HIAI_OUTPUT(y, TensorType({ALL}))
.HIAI_OP_END()

}

#endif
