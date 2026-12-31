#!/usr/bin/env bash
# Use a fresh output name, hold the same exclusive build lock as variant.sh.
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
name=${1:?diagnostic name}
[[ $name =~ ^stream[a-z0-9_]+$ ]]
exec 9>"$work/variant.lock"
flock -n 9
test ! -e "$work/$name.omc"
test ! -e "$work/$name.bank.orig"
cp "$custom/kplm_bank.cpp" "$work/$name.bank.orig"
trap 'cp "$work/$name.bank.orig" "$custom/kplm_bank.cpp"' EXIT
cp stream_probe.cpp "$custom/kplm_bank.cpp"
export ASCEND_CACHE_PATH="$work/cache_$name"
bash compile_kernel.sh stream_probe.cpp
python3 bounded.py "$name" streamprobe
