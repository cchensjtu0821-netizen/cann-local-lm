set -e
export OUT=/home/admin/performanceOpt/outputs
dir=/home/admin/kplm_random_1b/custom9050
d=$dir/tools/platform/kirin9050/ops/impl/custom
cp gemv/op_kernel/*.cpp "$d/"
(bash -c 'source /home/admin/kplm_random_1b/env.sh; python3 export.py')
bash omg.sh || true
grep -E 'ModuleNotFound|Error:|error: |Traceback|\.py", line|not found|unsupported' proj.log|tail -9 |cut -c1-220
tail -3 proj.log|cut -c1-160
ls -l proj.omc
