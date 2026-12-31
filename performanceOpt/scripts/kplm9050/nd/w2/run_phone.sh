#!/bin/sh
# Run from inside the extracted package on the 9050.
set -eu
cd "$(dirname "$0")"
mode=${1:-text}
steps=${2:-64}
case "$steps" in *[!0-9]*|'') exit 2;; esac
case "$mode" in
  text) max=249; pf=pf6;;
  image) max=185; pf=pf14;;
  *) echo "usage: sh run_phone.sh text|image [decode_steps]" >&2; exit 2;;
esac
test "$steps" -gt 0 && test "$steps" -le "$max" || { echo "Allowed steps 1..$max" >&2;exit 2; }
chmod 700 nd/run2 vit8
if [ "$mode" = image ];then
    ./vit8 pixels.f32 vit8.bin vit_phone.bin
    test "$(wc -c < vit_phone.bin)" = 196608
fi
export PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 STEPS="$steps" PF="$pf"
unset TRACE DUMP_KV PARTIAL LENGTH PAIR_KEY SIDE
./nd/run2 "$mode" dec
