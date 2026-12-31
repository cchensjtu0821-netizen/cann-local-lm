#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
cd "$here"
cann=$ASCEND_HOME_PATH
inc=$cann/include
head=../gemv/op_host
platform=$kit/tools/platform/kirin9050
bash stage.sh
python3 register.py
g++ -I../build/include -I"$head" -fPIC -shared -O1 -std=c++17 -I"$inc" -I"$inc/experiment" -I"$inc/securec" -I"$cann/asc/include" -I"$OUT/toolkits/build-deps/nlohmann_json/include" -I"$inc/experiment/metadef" "$head"/*.cpp ../gemv/framework/onnx_plugin/*.cc "$work/register.cpp" -L"$HIAI_VERSION/lib64" -lai_register -lgraph_host -ltiling_api -lplatform -o "$work/libcustom_op.so"
cp "$work/libcustom_op.so" "$platform/lib64/"
ini=$work/aic-kirin9050-ops-info.ini
python3 "$kit/tools/tools_ascendc/package/install_custom_opinfo.py" -i "$ini" -t "$platform/lib64/config/npu_custom_opinfo.json"
cp "$platform/lib64/config/npu_custom_opinfo.json" "$platform/config/"
touch "$work/custom_compile_options.ini"
python3 ../gemv/cmake/util/ascendc_impl_build.py "$ini" '' '' "$custom" "$custom" "$work"
python3 register.py adapt
ls -l "$custom"/kplm*.py
