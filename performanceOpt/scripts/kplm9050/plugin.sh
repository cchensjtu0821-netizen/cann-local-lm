set -e
cd "$(dirname "$0")"
OUT=/home/admin/performanceOpt/outputs
source "$OUT/kirin9050_omg/env.sh"
cann="$OUT/Ascend/cann"
pack=$root/tools/tools_ascendc/package
inc="$cann/include"
args=(-Ibuild/include -fPIC -shared -O1 -std=c++17 -I"$inc" -I"$inc/experiment" -I"$inc/securec" -I"$cann/asc/include" -I"$OUT/toolkits/build-deps/nlohmann_json/include" -I"$cann/include/experiment/metadef" -L"$HIAI_VERSION/lib64" -lai_register -lgraph_host -ltiling_api -lplatform)
mkdir -p build
g++ gemv/op_host/*.cpp gemv/framework/onnx_plugin/*.cc "${args[@]}" -o build/libcustom_op.so
cp build/libcustom_op.so /home/admin/kplm_random_1b/custom9050/tools/platform/kirin9050/lib64/
