# Source in a clean bash subshell for compilation only (not the torch export).
kplm_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HOME="$kplm_root/outputs/cann-home"
export TMPDIR="$kplm_root/outputs/tmp-cann"
mkdir -p "$HOME" "$TMPDIR" "$kplm_root/outputs/cann-cache"
export PYTHONPATH="$kplm_root/outputs/cann-python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
export SOC_VERSION=Kirin9030 GE_EXTERNAL_WEIGHT=2
export GE_OP_COMPILER_CACHE_DIR="$kplm_root/outputs/cann-cache"
source "$kplm_root/outputs/Ascend/cann/set_env.sh" || return 1
source "${CANN_LM_REPO:-$kplm_root/..}/scripts/cann_lm_compile/set_env.sh" || return 1
export PATH="$kplm_root/outputs/cann-compiler:$PATH"
export LD_LIBRARY_PATH="$kplm_root/outputs/cann-compiler:${LD_LIBRARY_PATH:-}"
unset kplm_root
# These torch-delegate FP16 graphs do not require the int4 host plugins.
unset ASCEND_CUSTOM_OPP_PATH ASCEND_GE_PY_PASS_PATH
export GE_JIT_COMPILE=0 CANN_KNOWLEDGE_BANK_PROCESS_NUM=1
export MALLOC_ARENA_MAX=2 PYTHONMALLOC=malloc ASCEND_GLOBAL_LOG_LEVEL=3
