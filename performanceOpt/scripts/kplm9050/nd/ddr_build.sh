#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
name=${1:?ddr output name}
[[ $name =~ ^ddrread[a-z0-9_]+$ ]]
exec 9>"$work/variant.lock"
flock -n 9
test ! -e "$work/$name.omc"
test ! -e "$work/$name.pick.orig"
dst="$custom/kplm_head_pick.cpp"
cp "$dst" "$work/$name.pick.orig"
trap 'cp "$work/$name.pick.orig" "$dst"' EXIT
cp ddr_read.cpp "$dst"
export ASCEND_CACHE_PATH="$work/cache_$name"
bash compile_kernel.sh ddr_read.cpp
python3 bounded.py "$name" ddrread
