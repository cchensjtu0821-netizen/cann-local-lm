#!/bin/sh
set -eu
cd "$(dirname "$0")"
mode=${1:-text}
steps=${2:-64}
case "$steps" in *[!0-9]*|'') exit 2;; esac
case "$mode" in
  text) max=249; pf=pf6;;
  image) max=185; pf=pf14;;
  *) echo "usage: sh run_npu.sh text|image [decode_steps]" >&2; exit 2;;
esac
test "$steps" -gt 0 && test "$steps" -le "$max" || { echo "Allowed steps 1..$max" >&2; exit 2; }
unset TRACE DUMP_KV PARTIAL LENGTH PAIR_KEY SIDE AUDIT STOP BLOCK REPEAT_EXECUTORS PF6
export PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 STEPS="$steps" PF="$pf"
chmod 700 nd/run2 vision nd/stamp
./nd/stamp
if [ "$mode" = image ];then
    ./vision vna 1
    test "$(wc -c < vit_phone.bin)" = 196608
fi
exec ./nd/run2 "$mode" dec
