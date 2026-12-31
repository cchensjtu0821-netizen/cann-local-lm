#!/usr/bin/env bash
# Use a separate compiler cache per variant and restore the two private source files.
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
name=${1:?fresh model name}
external=${2:-28}
src=${3:-cube_opt.cpp}
chunk=${4:-4}
flat=${5:-0}
vectors=${6:-0}
shards=${7:-0}
mode=${8:-0}
ahead=${9:-1}
head_src=${10:-head_pick.cpp}
[[ $head_src =~ ^[a-z0-9_]+\.cpp$ ]] && test -s "$head_src" || exit 2
[[ $name =~ ^[a-z0-9_]+$ && $external =~ ^([0-9]|1[0-9]|2[0-8])$ ]]
[[ $src =~ ^[a-z0-9_]+\.cpp$ && $chunk =~ ^[24]$ && $flat =~ ^[01]$ && $vectors =~ ^[01]$ ]]
test ! -e "$work/$name.omc"
[[ $shards =~ ^[01]$ && $mode =~ ^[0-5]$ && $ahead =~ ^[01]$ ]]
exec 9>"$work/variant.lock"
flock -n 9 || { echo "Another variant is compiling" >&2; exit 2; }
stems=(kplm_w4_gemv kplm_bank)
if ((vectors)); then stems+=(kplm_add_norm kplm_swi kplm_gqa); fi
if ((mode==1)); then stems+=(kplm_prefetch_head); fi
if ((mode==2)); then stems+=(kplm_head_pick); fi
if ((mode==3)); then stems+=(kplm_head_debug); fi
if ((mode==4 || mode==5)); then stems+=(kplm_prefetch_down); fi
for stem in "${stems[@]}"; do cp "$custom/$stem.cpp" "$work/$name.$stem.orig"; done
restore() { for stem in "${stems[@]}"; do cp "$work/$name.$stem.orig" "$custom/$stem.cpp"; done; }
trap restore EXIT
if ((mode==4 || mode==5)); then
  { echo "#define KPLM_PREFETCH_DOWN $ahead"; cat prefetch_down.cpp; } > "$custom/kplm_prefetch_down.cpp"
fi
if ((mode==1)); then
  { echo "#define KPLM_PREFETCH_HEAD $ahead"; cat prefetch_head.cpp; } > "$custom/kplm_prefetch_head.cpp"
fi
if ((mode==2 || mode==3)); then
  dest=kplm_head_pick
  if ((mode==3)); then dest=kplm_head_debug; fi
  {
    if ((shards)); then echo '#define KPLM_CONTIGUOUS_HEAD 1'; fi
    if ((mode==3)); then echo '#define KPLM_HEAD_LOGITS 1'; fi
    sed "s/kplm_head_pick/$dest/g" "$head_src"
  } > "$custom/$dest.cpp"
fi
if ((vectors)); then
  for pair in add_norm:norm swi:swi gqa:gqa; do
    cat vec.h "${pair#*:}_static.cpp" > "$custom/kplm_${pair%:*}.cpp"
  done
fi
{
  echo "#define KPLM_CUBE_CHUNK $chunk"
  if ((flat)); then echo '#define KPLM_CUBE_FLAT 1'; fi
  if ((shards)); then echo '#define KPLM_CONTIGUOUS_HEAD 1'; fi
  cat "$src"
} > "$custom/kplm_w4_gemv.cpp"
sed -e 's/kplm_w4_gemv/kplm_bank/g' -e 's/(__gm__ int8_t\*)packed/((__gm__ int8_t*)packed)+(k==5120?11403264:(n==3072?0:(n==1536?2359296:3538944)))/' "$custom/kplm_w4_gemv.cpp" > "$custom/kplm_bank.cpp"
grep -q '11403264' "$custom/kplm_bank.cpp"
export ASCEND_CACHE_PATH="$work/cache_$name"
python3 bounded.py "$name" stack 0 28 1 "$external" 1 "$mode"
