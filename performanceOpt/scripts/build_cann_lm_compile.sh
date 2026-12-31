#!/usr/bin/env bash
# Build the standalone host compiler from the parent cann-local-lm checkout.
# Source Mobile-Station set_env.sh before invoking this script.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
repo="${CANN_LM_REPO:-$root/..}"
deps="$root/outputs/toolkits/build-deps"
out="$root/outputs/cann-compiler"
cmake="$deps/cmake/data/bin/cmake"
json="$deps/nlohmann_json/include"
if [[ ! -x "$cmake" || ! -f "$json/nlohmann/json.hpp" ]]; then
    echo "Missing build dependencies. See KIRIN_TOOLCHAIN.md" >&2
    exit 1
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo 'Source the installed Mobile-Station set_env.sh first.' >&2
    exit 1
fi
sdk="$ASCEND_HOME_PATH/x86_64-linux"
if [[ ! -f "$sdk/data/platform_config/Kirin9030.ini" ]]; then
    echo "Missing $sdk/data/platform_config/Kirin9030.ini. Check the Mobile-Station version." >&2
    exit 1
fi
"$cmake" -S "$repo/cann_local_lm/converter/export/csrc" -B "$out" \
    -DCMAKE_BUILD_TYPE=Release -DASCEND_INSTALL_PATH="$sdk" \
    -DCMAKE_MODULE_PATH="$repo/cmake/third_party/modules" \
    -D_NLOHMANN_JSON_INCLUDE_DIR:PATH="$json"
"$cmake" --build "$out" --parallel 1 --target cann_lm_compile custom_pass_plugin
test -x "$out/cann_lm_compile"
test -s "$out/libtorch_delegate_backend.so"
test -s "$out/libcustom_pass_plugin.so"
echo "Built $out/cann_lm_compile"
