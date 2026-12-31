set -eu
source /home/admin/kplm_random_1b/custom9050/env.sh
export PYTHONPATH="$PYTHONPATH:$OUT/cann-python:$OUT/deps:$OUT/extra:$OUT/torchcpu"
export ASCEND_HOME_PATH=$OUT/Ascend/cann
export ASCEND_CACHE_PATH="$PWD/cache_v2"; mkdir -p "$ASCEND_CACHE_PATH"
export PATH="$OUT/Ascend/cann/bin:$OUT/Ascend/cann/tools/bisheng_compiler/bin:$PATH"
timeout -k 2 16 stdbuf -oL -eL /lib64/ld-linux-x86-64.so.2 "$HIAI_VERSION/omg" --model="$PWD/proj.onnx" --output="$PWD/proj" --target=omc --framework=5 --platform=kirin9050 --input_shape=x:1,1536 --input_type=x:FP16 --output_type=y:FP16 > proj.log 2>&1
