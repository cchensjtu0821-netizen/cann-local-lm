#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
zig="$PWD/../../../../../../.harmony-tools/cross/ziglang/zig"
# Keep temporary objects and Zig caches separate from other ongoing builds.
export ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache"
export ZIG_LOCAL_CACHE_DIR="$ZIG_GLOBAL_CACHE_DIR/local"
name=vit8
opts=()
if [[ ${1:-} == audit ]]; then name=vit8_audit; opts=(-DVIT8_AUDIT=1); fi
"$zig" cc -target aarch64-linux-musl -mcpu=generic+fullfp16+dotprod -O3 -fno-math-errno -fPIE ${opts[@]+"${opts[@]}"} -c vit8.c -o "$name.o"
"$zig" cc -target aarch64-linux-musl -fPIE -c ../../../../start.s -o start8.o
"$zig" ld.lld -m aarch64elf -pie --dynamic-linker=/lib/ld-musl-aarch64.so.1 --unresolved-symbols=ignore-all -o "$name" start8.o "$name.o"
