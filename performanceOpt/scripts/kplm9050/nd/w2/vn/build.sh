#!/usr/bin/env bash
# Reuse op signatures in the private kit only while holding its exclusive lock.
set -eo pipefail
cd "$(dirname "$0")/../.."
source ./env.sh
d=$here/w2/vn
b=$work/vision_build
mkdir -p "$b"
exec 9>"$work/variant.lock"; flock -w 300 9
plugin="$kit/tools/platform/kirin9050/lib64/libcustom_op.so"
python3 "$d/registration.py" "$work/register.cpp" "$b/vision_reg.cpp"
inc=$ASCEND_HOME_PATH/include
head=../gemv/op_host
if ! cmp -s "$b/vision_reg.cpp" "$b/built.cpp" || [ ! -e "$b/vision.so" ];then
    g++ -I../build/include -I"$head" -fPIC -shared -O1 -std=c++17 -I"$inc" -I"$inc/experiment" -I"$inc/securec" -I"$ASCEND_HOME_PATH/asc/include" -I"$OUT/toolkits/build-deps/nlohmann_json/include" -I"$inc/experiment/metadef" "$head"/*.cpp ../gemv/framework/onnx_plugin/*.cc "$b/vision_reg.cpp" -L"$HIAI_VERSION/lib64" -lai_register -lgraph_host -ltiling_api -lplatform -o "$b/vision.so"
    cp "$b/vision_reg.cpp" "$b/built.cpp"
fi
echo 'plugin built'
if [[ "$1" == plugin ]];then exit 0;fi
declare -a stems=()
for pair in bank:linear gqa:attention add_norm:norm swi:gelu pf_swi:patch;do
    stem=kplm_${pair%:*}
    src=$d/${pair#*:}.cpp
    if ! test -s "$src";then echo "missing $src";continue;fi
    stems+=("$stem")
    if grep -q '^#include "kernel_operator.h"' "$src";then cp "$src" "$b/$stem.cpp";else cat vec.h "$src" > "$b/$stem.cpp";fi
    echo "checking $stem"
    bash compile_kernel.sh "$b/$stem.cpp"
done
if [[ "$1" == check ]];then exit 0;fi
bak=$(mktemp -d "$work/vnbackup.XXXXXXXX")
cp "$plugin" "$bak/libcustom_op.so"
for stem in "${stems[@]}";do cp "$custom/$stem.cpp" "$bak/";done
restore(){
  for stem in "${stems[@]}";do cp "$bak/$stem.cpp" "$custom/";cmp "$bak/$stem.cpp" "$custom/$stem.cpp";done
  cp "$bak/libcustom_op.so" "$plugin";cmp "$bak/libcustom_op.so" "$plugin";echo 'restored language compiler'
}
trap restore EXIT
cp "$b/vision.so" "$plugin"
for stem in "${stems[@]}";do cp "$b/$stem.cpp" "$custom/";done
sed -e 's|^source .*env.sh".*|source ./env.sh|' -e 's|"$here/make.py"|"$here/w2/vn/graph.py"|' compile.sh > "$b/compile.sh"
sed "s|.compile.sh.|\"$b/compile.sh\"|" bounded.py > "$b/bounded.py"
for target in "$@";do
    name=${target%:*};kind=${target#*:}
    [[ "$name" =~ ^vn[a-z0-9]+$ && "$kind" =~ ^(patch|block|bridge|test)$ ]]
    case "$kind" in
        patch) required="linear norm patch";;
        block) required="linear attention norm gelu";;
        bridge) required="linear norm gelu";;
        test) required=linear;;
    esac
    for source in $required;do test -s "$d/$source.cpp";done
    export ASCEND_CACHE_PATH="$work/cache_$name"
    if ! test -s "$work/$name.ok"; then python3 "$b/bounded.py" "$name" "$kind";fi
    (cd "$work"; sha256sum -c "$name.ok";grep -q 'partition type NPU:1, CPU:0, GPU:0, ISP:0' "$name.log")
    echo "ok $name"
done
