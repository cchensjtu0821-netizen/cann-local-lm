#!/usr/bin/env bash
# Rerun an installed model. INSTALL=1 stages and verifies individual files first.
set -euo pipefail
cd "$(dirname "$0")/../.."
hdc=${HDC:-../../.harmony-tools/toolchains/hdc}
dir=/data/local/tmp/kplm_full_20261230a
nd=speed90/nd
mode=${1:-text}
steps=${2:-64}
model=${MODEL:-pick4}
case "$mode" in text) prompt=7 ;; image) prompt=71 ;; *) echo 'Use text or image.' >&2; exit 2 ;; esac
case "$model" in
    single28|large28|all28|os4|of4|ov4|vs4|ol2|vfull|fast28|ahead0|ahead1|shared0|shared1|picktrace|pick4|block55) graphs=$model ;;
    three) graphs='c14 end14 ch' ;;
    *) echo 'Unknown model.' >&2; exit 2 ;;
esac
pf=${PROMPT_GRAPH:-auto}
if [[ $pf == auto ]]; then
    case "$model" in
        pick4|picktrace) if [[ $mode == text ]]; then pf=opt6; else pf=opt14; fi ;;
        vs4|os4|of4|ov4|ol2|ahead0|ahead1|shared0|shared1|block55) if [[ $mode == text ]]; then pf=pf6; else pf=pf14; fi ;;
        *) pf=none ;;
    esac
fi
case "$pf" in
    pf6|pf14|opt6|opt14)
        if [[ $model == three ]]; then echo 'Chunked prefill needs a single decoder graph.' >&2; exit 2; fi
        pf_env="PF=$pf"
        ;;
    none) pf_env=; pf= ;;
    *) echo 'PROMPT_GRAPH must be auto, pf6, pf14, opt6, opt14 or none.' >&2; exit 2 ;;
esac
if [[ ! $steps =~ ^[1-9][0-9]{0,2}$ ]] || (( steps + prompt > 256 )); then
    echo "Use 1 to $((256 - prompt)) decode steps." >&2
    exit 2
fi
if [[ -z ${TARGET:-} ]]; then
    TARGET=$("$hdc" list targets | tr -d '\r' | awk 'NF && $1!="[Empty]"{print $1}')
    if [[ -z $TARGET || $TARGET == *$'\n'* ]]; then
        echo 'Connect one phone or set TARGET.' >&2
        exit 2
    fi
fi
phone() { "$hdc" -t "$TARGET" "$@"; }
tag="rerun_${model}_${pf:-serial}_${mode}_$(date +%Y%m%d_%H%M%S)_$$"
stage() {
    local src=$1 dest=$2 tmp="$2.$tag.tmp" sha
    sha=$(shasum -a 256 "$src" | awk '{print $1}')
    if [[ $(phone shell "sha256sum '$dest' 2>/dev/null" | awk 'NR==1{print $1}') == "$sha" ]]; then return; fi
    phone file send "$src" "$tmp"
    [[ $(phone shell "sha256sum '$tmp'" | awk 'NR==1{print $1}') == "$sha" ]] || { echo "Mismatch $dest" >&2; exit 1; }
    phone shell "mv '$tmp' '$dest'"
    [[ $(phone shell "sha256sum '$dest'" | awk 'NR==1{print $1}') == "$sha" ]]
}
if [[ ${INSTALL:-0} == 1 ]]; then
    phone shell "mkdir -p '$dir/nd'"
    stage "$nd/run" "$dir/nd/run6"
    phone shell "chmod 700 '$dir/nd/run6'"
    stage emb84480.bin "$dir/emb84480.bin"
    if [[ $mode == image ]]; then stage results/vit_phone.bin "$dir/vit_phone.bin"; fi
    if [[ -n $pf || ( $model != single28 && $model != vfull && $model != three ) ]]; then
        (cd "$nd" && shasum -a 256 -c banks.sha256)
        stage "$nd/banks.bin" "$dir/nd/banks.bin"
    fi
    if [[ $model == shared0 || $model == shared1 ]]; then
        (cd "$nd" && shasum -a 256 -c head.sha256)
        stage "$nd/head.i4" "$dir/nd/head.i4"
    fi
    for graph in $graphs $pf; do
        (cd "$nd/models" && shasum -a 256 -c "$graph.ok")
        stage "$nd/models/$graph.omc" "$dir/nd/$graph.omc"
    done
fi
mkdir -p "$nd/rechecks"
log="$nd/rechecks/$tag.log"
remote="nd/$tag.log"
phone shell "cd $dir && (PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 STEPS=$steps $pf_env ./nd/run6 $mode $graphs > $remote 2>&1; echo rc=\$? >> $remote)"
for ((i=0; i<30; i++)); do
    phone file recv "$dir/$remote" "$log" >/dev/null
    grep -q '^rc=' "$log" && break
    sleep 1
done
calls=1
[[ $model != three ]] || calls=3
if [[ -n $pf ]]; then
    grep -q "^prefill_graph=$pf .*shared_kv=28 " "$log" || { tail -20 "$log" >&2; exit 1; }
fi
if [[ $model == pick4 ]]; then
    grep -q '^npu_selection=1 diagnostic_logits=0$' "$log" || { tail -20 "$log" >&2; exit 1; }
fi
for marker in '^rc=0$' '^PASS$' '^selected HIAI_F$' '^affinity=4000 rc=0$' '^strict: NPU only, fallback disabled' " layers=28 calls=$calls$" "^prompt=$prompt .*wall${steps}_ms=" "^step=$steps "; do
    if ! grep -q "$marker" "$log"; then tail -20 "$log" >&2; exit 1; fi
done
echo "decoder=$model prefill=${pf:-serial}"
awk -F'[ =]' -v n="$steps" '/^load_ms=/ {load=$2} /^prompt=/ {printf "load=%.1f ms prompt=%d prefill=%.2f ms decode=%.3f tokens/s (%d steps)\n",load,$2,$4,1000*n/$6,n}' "$log"
echo "$PWD/$log"
