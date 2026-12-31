#!/usr/bin/env bash
# Run on the user's isolated 9050 compiler. Restore the registered W4 sources on exit.
set -eo pipefail
cd "$(dirname "$0")/../.."
source ./env.sh
exec 9>"$work/variant.lock"; flock -n 9
build="$here/w2/generated"; mkdir -p "$build"
mode=all2
if [[ "$1" == w2m* || "$1" == w2s* ]];then mode=mixed;fi
if [[ "$1" == w2s* ]];then mode=symmetric;fi
python3 w2/kernels.py "$build" "$mode"
cat vec.h w2/decopt/gqa_ahead.cpp > "$build/kplm_gqa.cpp"
for i in bank head_debug gqa;do bash compile_kernel.sh "$build/kplm_$i.cpp";done
if [ "$1" = check ];then exit 0;fi
platform=$kit/tools/platform/kirin9050
so=$platform/lib64/libcustom_op.so
reg="$work/register.cpp"
test -f "$so"; test -s "$reg"
grep -q 'w.GetShapeSize()!=7667712' "$reg"
sed -e 's/!=7667712/!=3833856/g' -e 's/!=32440320/!=16220160/g' "$reg" > "$build/w2register.cpp"
if [[ "$mode" != all2 ]]; then sed 's/!=7667712/!=3833856/g' "$reg" > "$build/w2register.cpp";fi
inc=$ASCEND_HOME_PATH/include
head=../gemv/op_host
g++ -I../build/include -I"$head" -fPIC -shared -O1 -std=c++17 -I"$inc" -I"$inc/experiment" -I"$inc/securec" -I"$ASCEND_HOME_PATH/asc/include" -I"$OUT/toolkits/build-deps/nlohmann_json/include" -I"$inc/experiment/metadef" "$head"/*.cpp ../gemv/framework/onnx_plugin/*.cc "$build/w2register.cpp" -L"$HIAI_VERSION/lib64" -lai_register -lgraph_host -ltiling_api -lplatform -o "$build/w2plugin.so"
sed -e 's|^source .*env.sh".*|source ./env.sh|' -e 's|"$here/make.py"|"$here/w2/template.py"|' compile.sh > "$build/compile.sh"
sed 's|.compile.sh.|"w2/generated/compile.sh"|' bounded.py > "$build/bounded.py"
bak=$(mktemp -d "$work/w2backup.XXXXXXXX")
cp "$so" "$bak/libcustom_op.so"
for f in "$build"/kplm_*.cpp;do cp "$custom/$(basename "$f")" "$bak/";done
( cd "$bak" && sha256sum *.cpp *.so ) > "$bak/sums"
restore(){
  cp "$bak"/kplm_*.cpp "$custom/"
  cp "$bak/libcustom_op.so" "$so"
  cmp "$bak/libcustom_op.so" "$so"
  for f in "$bak"/kplm_*.cpp;do cmp "$f" "$custom/$(basename "$f")";done
  echo "restored W4 compiler files"
}
trap restore EXIT
cp "$build"/kplm_*.cpp "$custom/"
cp "$build/w2plugin.so" "$so"
for model in "$@";do
    [[ "$model" =~ ^w2[a-z0-9]+$ ]]
    case "$model" in
       *trace) args="1 28 1 3";;
       *dec) args="1 28 1 2";;
       *pf6) args="0 28 6";;
       *pf14) args="0 28 14";;
       *) exit 2;;
    esac
    export ASCEND_CACHE_PATH="$work/cache_$model"
    if ! test -s "$work/$model.ok";then
       python3 "$build/bounded.py" "$model" stack 0 28 $args
    fi
    (cd "$work" && sha256sum -c "$model.ok")
    echo "ok $model"
done
