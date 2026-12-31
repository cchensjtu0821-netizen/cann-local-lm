set -e
source "$(dirname "$0")/env.sh"
cd "$here"
for pair in add_norm:norm swi:swi gqa:gqa;do
 src=${pair#*:}.cpp
 test -f "$src" || continue
 cat vec.h "$src" > "$work/kplm_${pair%:*}.cpp"
 bash compile_kernel.sh "$work/kplm_${pair%:*}.cpp"
 cp "$work/kplm_${pair%:*}.cpp" "$custom/"
done
cp cube.cpp "$custom/kplm_w4_gemv.cpp"
if test -f prefetch_head.cpp; then
  cp prefetch_head.cpp "$custom/kplm_prefetch_head.cpp"
fi
if test -f prefetch_down.cpp; then
  cp prefetch_down.cpp "$custom/kplm_prefetch_down.cpp"
fi
if test -f head_pick.cpp && test -f head_merge.cpp; then
  cp head_pick.cpp "$custom/kplm_head_pick.cpp"
  cp head_merge.cpp "$custom/kplm_head_merge.cpp"
  { echo '#define KPLM_HEAD_LOGITS 1'; sed 's/kplm_head_pick/kplm_head_debug/g' head_pick.cpp; } > "$custom/kplm_head_debug.cpp"
fi

# Share the tested vector functions with prefill. The four new entry points
# have a distinct KplmPf prefix so decode binaries stay compatible.
for pair in bank:cube add_norm:norm swi:swi gqa:gqa;do
  stem=pf_${pair%:*}
  src=${pair#*:}.cpp
  dst="$work/kplm_$stem.cpp"
  {
    if [[ $src != cube.cpp ]]; then cat vec.h; fi
    sed '/^extern "C"/,$d' "$src"
    cat "$stem.cpp"
  } > "$dst"
  bash compile_kernel.sh "$dst"
  cp "$dst" "$custom/"
  wide="$work/kplm_wide_${pair%:*}.cpp"
  sed -e 's/kplm_pf_/kplm_wide_/g' -e 's/uint32_t T=6;/uint32_t T=14;/' "$dst" > "$wide"
  grep -q 'uint32_t T=14;' "$wide"
  bash compile_kernel.sh "$wide"
  cp "$wide" "$custom/"
done

# A bank is one immutable, 32-byte aligned buffer per layer.
sed -e 's/kplm_w4_gemv/kplm_bank/g' -e 's/(__gm__ int8_t\*)packed/((__gm__ int8_t*)packed)+(k==5120?11403264:(n==3072?0:(n==1536?2359296:3538944)))/' cube.cpp > "$custom/kplm_bank.cpp"
