#!/usr/bin/env bash
set -eo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
cd "$scripts/../../outputs/kirin9050_omg"
dest=${1:-rebuild}
[[ "$dest" =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
mkdir "$dest"
PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 python3 "$scripts/fold.py" "$dest/model.onnx" > "$dest/fold.log"
source "$scripts/env.sh"
cd "$dest"
shape='hidden:1,1,1536;cos:1,1,1,128;sin:1,1,1,128;mask:1,1,1,257;past_k:1,6,256,128;past_v:1,6,256,128'
omg=(/lib64/ld-linux-x86-64.so.2 "$HIAI_VERSION/omg")
"${omg[@]}" --model="$PWD/model.onnx" --framework=5 --output="$PWD/model" --input_shape="$shape" --target=omc --platform=kirin9050 --weight_data_type=FP16 --input_type="hidden:FP16;cos:FP16;sin:FP16;mask:FP16;past_k:FP16;past_v:FP16" --output_type="y:FP16;delta_k:FP16;delta_v:FP16" > compile.log 2>&1
test -s model.omc
"${omg[@]}" --mode=1 --om="$PWD/model.omc" --json="$PWD/graph.json" --platform=kirin9050 > inspect.log 2>&1
grep 'partition type' compile.log
cd "$root"
PYTHONPATH=../deps OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 "$scripts/verify.py" "$dest"
