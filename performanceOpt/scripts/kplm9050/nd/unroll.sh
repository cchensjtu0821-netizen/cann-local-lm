#!/usr/bin/env bash
# Build the alternative GQA in the private kit. Do not run concurrently with OMG.
set -euo pipefail
cd "$(dirname "$0")"
set +u
source ./env.sh
name=${1:?choose a fresh build name}
[[ $name =~ ^[a-z0-9_]+$ ]]
external=${2:-28}
[[ $external =~ ^([0-9]|1[0-9]|2[0-8])$ ]]
src="$custom/kplm_gqa.cpp"
test -s "$src"
new="$work/$name.gqa.cpp"
{ echo '#define KPLM_UNROLL_GQA 1'; cat vec.h gqa.cpp; } > "$new"
bash compile_kernel.sh "$new"
cp "$src" "$work/$name.gqa.orig"
trap 'cp "$work/$name.gqa.orig" "$src"' EXIT
cp "$new" "$src"
export ASCEND_CACHE_PATH="$work/cache_$name"
python3 bounded.py "$name" stack 0 28 1 "$external"
