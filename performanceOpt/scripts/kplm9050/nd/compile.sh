#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$work"
name=$1
shift
[[ $name =~ ^[a-z0-9_]+$ ]]
test ! -e "$name.omc" || { echo "choose a new name for this build"; exit 2; }
python3 "$here/make.py" "$name" "$@"
source "$name.args"
echo "compiling $name $(date +%T)"
if ! timeout -k 4 200 stdbuf -oL -eL "${omg[@]}" --model="$PWD/$name.onnx" --framework=5 --output="$PWD/$name" --input_shape="$shapes" --target=omc --platform=kirin9050 --weight_data_type=FP16 --input_type="$ins" --output_type="$outs" > "$name.log" 2>&1; then
 grep -q 'OMG generate offline model success' "$name.log" || { grep -E 'error:|Error:|CheckGroupIdLabelRes\(555|^E/.*(fail|support)|^Error' "$name.log" |tail -24 |cut -c1-250; exit 1; }
fi
grep 'partition type NPU:' "$name.log" |tail -1
grep -q 'partition type NPU:1, CPU:0, GPU:0, ISP:0' "$name.log"
test "$(head -c4 "$name.omc")" = IMOD
"${omg[@]}" --mode=1 --om="$PWD/$name.omc" --json="$PWD/$name.json" --platform=kirin9050 > "$name.inspect" 2>&1 || test -s "$name.json"
grep -q NPUCL "$name.json" && ! grep -q CPUCL "$name.json" || exit 4
sha256sum "$name.omc" > "$name.ok"
ls -lh "$name.omc"
