#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
name=${1:?fresh model name}
rows=${2:?6 or 14}
[[ $name =~ ^[a-z0-9_]+$ && $rows =~ ^(6|14)$ ]]
stem=pf
if [[ $rows == 14 ]]; then stem=wide; fi
dst="$custom/kplm_${stem}_bank.cpp"
exec 9>"$work/variant.lock"
flock -n 9
test ! -e "$work/$name.omc"
cp "$dst" "$work/$name.pf.orig"
trap 'cp "$work/$name.pf.orig" "$dst"' EXIT
{
   sed '/^extern "C"/,$d' cube.cpp
   sed -e "s/kplm_pf_/kplm_${stem}_/g" -e "s/uint32_t T=6;/uint32_t T=$rows;/" pf_bank_opt.cpp
} > "$dst"
export ASCEND_CACHE_PATH="$work/cache_$name"
python3 bounded.py "$name" stack 0 28 0 28 "$rows"
