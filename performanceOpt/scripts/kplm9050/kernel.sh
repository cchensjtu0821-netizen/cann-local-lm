set -e
cann=/home/admin/performanceOpt/outputs/Ascend/cann
a=$cann/x86_64-linux/asc
printf '#define GET_TILING_DATA(VAR,PTR) struct { uint32_t k,n; } VAR={((__gm__ uint32_t*)(PTR))[0],((__gm__ uint32_t*)(PTR))[1]};\n' > build/test_tiling.h
sed '/#include "kernel_operator.h"/a #undef GET_TILING_DATA\n#include "test_tiling.h"' gemv/op_kernel/kplm_w4_gemv.cpp > build/test.cpp
"$cann/bin/ccec" -x cce -c -O2 --cce-aicore-only --cce-aicore-arch=dav-l510 -std=c++17 -I"$a/include" -I"$a/impl" -I"$a/include/basic_api" -I"$a/include/adv_api" -I"$a/include/interface" -I"$a" -I"$cann/include" -I"$cann/x86_64-linux/ascendc/include/highlevel_api" build/test.cpp -o build/kplm.o
