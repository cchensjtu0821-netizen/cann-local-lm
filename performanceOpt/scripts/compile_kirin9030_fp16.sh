#!/usr/bin/env bash
# Compile one aligned FP16 graph in a subshell. Run from a clean Linux shell.
set -e
cd "$(dirname "$0")/.."
source scripts/kplm_cann_env.sh
if [[ "${KPLM_FILE_HEAP:-0}" == 1 ]]; then
    for f in cann_lm_compile python3; do
        test -x "$PWD/outputs/cann-memory/$f" || { echo "Missing experimental host binary $f" >&2; exit 1; }
    done
    export PATH="$PWD/outputs/cann-memory:$PATH"
fi
graph="${1:-decode_0}"
folder="${2:-outputs/kirin9030_fp16}"
args=()
if [[ "${KPLM_EMBED_WEIGHTS:-0}" == 1 ]]; then args+=(--embed-weights); fi
exec /usr/bin/python3 scripts/kplm_compile.py "$folder" --graph "$graph" "${args[@]}"
