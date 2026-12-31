#!/bin/bash
set -e
export ZIG_GLOBAL_CACHE_DIR="$PWD/../../.harmony-tools/zigcache"
export ZIG_LOCAL_CACHE_DIR="$ZIG_GLOBAL_CACHE_DIR/local"
zig=../../.harmony-tools/cross/ziglang/zig
"$zig" cc -target aarch64-linux-musl -mcpu=generic+fullfp16+dotprod -O3 -fno-math-errno -fPIE -c "$1.c" -o "$1.o"
cat > start.s <<'ASM'
.global _start
.type _start, %function
_start:
  mov x29, xzr
  mov x30, xzr
  adrp x0, main
  add x0, x0, :lo12:main
  ldr x1, [sp]
  add x2, sp, #8
  mov x3, xzr
  mov x4, xzr
  mov x5, xzr
  b __libc_start_main
ASM
"$zig" cc -target aarch64-linux-musl -fPIE -c start.s -o start.o
"$zig" ld.lld -m aarch64elf -pie --dynamic-linker=/lib/ld-musl-aarch64.so.1 --unresolved-symbols=ignore-all -o "$1" start.o "$1.o"
