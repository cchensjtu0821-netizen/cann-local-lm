root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../outputs/kirin9050_omg" && pwd)"
export HIAI_VERSION=$root/tools/tools_omg/master
export CCE_LIB_DIR=$HIAI_VERSION/lib64/
export SOC_VERSION=kirin9050
export LD_LIBRARY_PATH=$CCE_LIB_DIR:$root/tools/platform/kirin9050/lib64:$root/tools/platform/kirin9050/simulator
export PYTHONPATH=$root/tools/tools_ascendc/package/python:$root/tools/platform/kirin9050/ops/impl:$root/../cann-python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
export DDK_PATH=$root TOOLCHAIN_HOME=$root
export KIRIN_CONF_JSON_PATH=$root/ddk/ascendcpp/conf/
export PATH=$root/tools/tools_ascendc/package:$root/../Ascend/cann/bin:$PATH
export TE_PARALLEL_COMPILER=1
