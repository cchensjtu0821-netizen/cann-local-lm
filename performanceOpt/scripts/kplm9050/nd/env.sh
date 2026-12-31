set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base=/home/admin/kplm_random_1b
source "$base/env.sh"
work=$base/ndbuild
kit=$base/nd9050
mkdir -p "$work"
if ! test -f "$kit/env.sh"; then
  mkdir -p "$kit/tools"
  cp -a "$base/custom9050/tools/platform" "$kit/tools/"
  for tool in tools_ascendc tools_omg; do ln -s "$base/custom9050/tools/$tool" "$kit/tools/$tool"; done
  cp "$base/custom9050/env.sh" "$kit/"
fi
source "$kit/env.sh"
export PYTHONPATH="$here:$PYTHONPATH:$OUT/cann-python:$OUT/deps:$OUT/extra:$OUT/torchcpu"
export ASCEND_HOME_PATH=$OUT/Ascend/cann
export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bisheng_compiler/bin:$PATH
export ASCEND_CACHE_PATH="${ASCEND_CACHE_PATH:-$work/cache}"
mkdir -p "$ASCEND_CACHE_PATH"
custom=$kit/tools/platform/kirin9050/ops/impl/custom
omg=(/lib64/ld-linux-x86-64.so.2 "$HIAI_VERSION/omg")
