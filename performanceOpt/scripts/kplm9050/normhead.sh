#!/bin/bash
set -eu
cd "$(dirname "$0")"
dest=/home/admin/kplm_random_1b/norm_graphs
mkdir -p "$dest"
for idx in "$@"; do
 n=$(printf 'g%02d' "$idx")
 test ! -f "$dest/$n.ok" || continue
 echo "begin $n $(date +%T)"
 (
 source /home/admin/kplm_random_1b/env.sh
 python3 normhead.py "$idx" "$dest/$n.onnx"
 source /home/admin/kplm_random_1b/custom9050/env.sh
 export PYTHONPATH="$PYTHONPATH:$OUT/cann-python:$OUT/deps:$OUT/extra:$OUT/torchcpu"
 export ASCEND_HOME_PATH=$OUT/Ascend/cann
 export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bisheng_compiler/bin:$PATH
 cd "$dest"
 shape='hidden:1,1,1536;cos:1,1,1,128;sin:1,1,1,128;mask:1,1,1,257;past_k:1,6,256,128;past_v:1,6,256,128'
 ins='hidden:FP16;cos:FP16;sin:FP16;mask:FP16;past_k:FP16;past_v:FP16'
 outs='y:FP16;delta_k:FP16;delta_v:FP16'
 case "$idx" in
  28) shape="hidden:1,1,1536"; ins="hidden:FP16"; outs="logits:FP16" ;;
  30) shape="qkv_in:1,1,3072;${shape#*;}"; ins="qkv_in:FP16;${ins#*;}"; outs="att:FP16;${outs#*;}" ;;
  29) shape="hidden:1,1,1536"; ins="hidden:FP16"; outs="qkv_out:FP16" ;;
  *) shape="hidden:1,1,1536;att:1,1,1536"; ins="hidden:FP16;att:FP16"; outs="y:FP16;qkv_out:FP16"; if [ "$idx" = 27 ];then outs="y:FP16";fi ;;
 esac
 omg=(/lib64/ld-linux-x86-64.so.2 "$HIAI_VERSION/omg")
 timeout -k 3 68 stdbuf -oL -eL "${omg[@]}" --model="$PWD/$n.onnx" --framework=5 --output="$PWD/$n" --input_shape="$shape" --target=omc --platform=kirin9050 --weight_data_type=FP16 --input_type="$ins" --output_type="$outs" > "$n.log" 2>&1 || grep -q 'OMG generate offline model success' "$n.log"
 grep -q 'partition type NPU:1, CPU:0, GPU:0, ISP:0' "$n.log"
 test "$(head -c4 "$n.omc")" = IMOD
 "${omg[@]}" --mode=1 --om="$PWD/$n.omc" --json="$PWD/$n.json" --platform=kirin9050 > "$n.inspect" 2>&1 || test -s "$n.json"
 grep -q NPUCL "$n.json" && ! grep -q CPUCL "$n.json" || exit 4
 sha256sum "$n.omc" > "$n.ok"
 echo "done $n $(date +%T)"
 )
done
