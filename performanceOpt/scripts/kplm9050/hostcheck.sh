set -e
cd "$(dirname "$0")"
OUT=/home/admin/performanceOpt/outputs
source "$OUT/kirin9050_omg/env.sh"
cann="$OUT/Ascend/cann"
pack=$root/tools/tools_ascendc/package
inc="$cann/include"
args=(-fPIC -shared -O1 -std=c++17 -I"$inc" -I"$inc/experiment" -I"$inc/securec" -I"$cann/asc/include" -I"$OUT/toolkits/build-deps/nlohmann_json/include" -I"$cann/include/experiment/metadef" -L"$HIAI_VERSION/lib64" -lai_register -lgraph_host -ltiling_api -lplatform)
mkdir -p build
g++ gemv/op_host/*.cpp "${args[@]}" -o build/libascend_all_ops.so
/lib64/ld-linux-x86-64.so.2 "$pack/opbuild" "$PWD/build/libascend_all_ops.so" "$PWD/build" || echo opbuild_failed
g++ gemv/op_host/*.cpp gemv/framework/onnx_plugin/*.cc "${args[@]}" -o build/libcustom_op.so
ldd -r build/libcustom_op.so |grep 'undefined' |head -8 || true
