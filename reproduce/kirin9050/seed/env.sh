ROOT=/home/admin
OUT=$ROOT/performanceOpt/outputs
SCRIPTS=$ROOT/cann-local-lm/performanceOpt/scripts
export SCRIPTS OUT
export PYTHONPATH="$SCRIPTS:$OUT/torchcpu:$OUT/deps:$OUT/extra:$ROOT/Mobiinfer-HarmonyOS/transformers/llm/export/plugin_quant_visual_matmul_route_v1:$ROOT/Mobiinfer-HarmonyOS/transformers/llm/export"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/Mobiinfer-HarmonyOS/transformers/llm/export/kirin_llm_offline:$PYTHONPATH"
