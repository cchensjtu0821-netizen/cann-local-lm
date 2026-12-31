set -e
source "$(dirname "$0")/env.sh"
a=$ASCEND_HOME_PATH/x86_64-linux/asc
cann=$ASCEND_HOME_PATH
src=$1
sed '/#include "kernel_operator.h"/a\
#undef GET_TILING_DATA\
#define GET_TILING_DATA(VAR,PTR) struct { uint32_t k,n; } VAR={((__gm__ uint32_t*)(PTR))[0],((__gm__ uint32_t*)(PTR))[1]};
' "$src" > "$work/test.cpp"
"$cann/bin/ccec" -x cce -c -O2 --cce-aicore-only --cce-aicore-arch=dav-l510 -std=c++17 -I"$here" -I"$here/../compat" -I"$a/include" -I"$a/impl" -I"$a/include/basic_api" -I"$a/include/adv_api" -I"$a/include/interface" -I"$a" -I"$cann/include" -I"$cann/x86_64-linux/ascendc/include/highlevel_api" "$work/test.cpp" -o "$work/standalone.o" > "$work/test.log" 2>&1 || { grep -E 'error:|undefined' "$work/test.log" |head -15; exit 2; }
echo 'kernel compiled'
