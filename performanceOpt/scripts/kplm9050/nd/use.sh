set -e
source "$(dirname "$0")/env.sh"
src=$1; shift
bash compile_kernel.sh "$src"
cp "$src" "$custom/kplm_w4_gemv.cpp"
export ASCEND_CACHE_PATH=$work/cache_$1
mkdir -p "$ASCEND_CACHE_PATH"
bash compile.sh "$@"
