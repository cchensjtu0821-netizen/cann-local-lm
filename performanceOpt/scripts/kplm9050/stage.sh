set -e
base=/home/admin/performanceOpt/outputs
src=$base/kirin9050_omg
dst=/home/admin/kplm_random_1b/custom9050
mkdir -p "$dst/tools"
if [ ! -f "$dst/env.sh" ]; then
 cp -a "$src/tools/"{platform,tools_ascendc,tools_omg} "$dst/tools/"
 cp "$src/env.sh" "$dst/"
fi
source "$dst/env.sh"
C=$base/Ascend/cann
export PYTHONPATH=$PYTHONPATH:$base/cann-python
export PATH=$C/bin:$C/tools/bisheng_compiler/bin:$PATH
p=$dst/tools/platform/kirin9050
d=$p/ops/impl/custom
mkdir -p "$d"
cp build/libcustom_op.so "$p/lib64/"
cp build/op_proto.h "$d/"
python3 "$dst/tools/tools_ascendc/package/install_custom_opinfo.py" -i build/aic-kirin9050-ops-info.ini -t "$p/lib64/config/npu_custom_opinfo.json"
touch build/custom_compile_options.ini
python3 gemv/cmake/util/ascendc_impl_build.py "$PWD/build/aic-kirin9050-ops-info.ini" '' '' "$PWD/gemv/op_kernel" "$d" "$PWD/build"
cp gemv/op_kernel/*.cpp "$d/"
cp "$p/lib64/config/npu_custom_opinfo.json" "$p/config/"
cp "$d/dynamic/kplm_w4_gemv.py" "$d/"
ls -l "$d"
