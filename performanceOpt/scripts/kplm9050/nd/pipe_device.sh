#!/bin/sh
# On-device driver. One process at a time. Each line is one independent run.
set -eu
cd /data/local/tmp/kplm_full_20261230a
batch=$1
case "$batch" in *[!a-z0-9_]*|'') exit 2;; esac
dest=nd/pipetest/$batch
mkdir -p nd/pipetest
mkdir "$dest" || exit 2
cp "nd/$batch.plan" "$dest/settings"
sha256sum nd/run6 nd/opt6.omc nd/opt14.omc > "$dest/common.sha256"
failed=0
while read -r tag graph input n capture; do
    case "$tag$graph$input" in *[!a-z0-9_]*) exit 3;; esac
    case "$input" in text) pf=opt6;; image) pf=opt14;; *) exit 3;; esac
    if [ ! -e "$dest/$graph.sha256" ]; then sha256sum "nd/$graph.omc" >"$dest/$graph.sha256"; fi
    flags=""
    case "$capture" in kv) flags="DUMP_KV=1";; trace) flags="DUMP_KV=1 TRACE=1";; time) :;; *) exit 3;; esac
    file="$dest/$tag.log"
    if [ -e "$file" ]; then echo "duplicate label $tag"; failed=1; break; fi
    rc=0
    timeout 18 env PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 STEPS="$n" PF="$pf" $flags ./nd/run6 "$input" "$graph" > "$file" 2>&1 || rc=$?
    echo "rc=$rc" >> "$file"
    if [ "$rc" != 0 ] || ! grep -q '^PASS$' "$file"; then tail -6 "$file"; failed=1; break; fi
    if [ "$capture" != time ]; then sha256sum nd/full_kv.bin > "$dest/$tag.kvsum"; fi
    if [ "$capture" = trace ]; then
        for i in 0 1 2; do cp nd/logits$i.bin "$dest/${tag}_$i.bin"; done
    fi
    echo "$tag $(grep '^prompt=' "$file")"
done <"$dest/settings"
tar -cf "nd/$batch.tar" -C nd/pipetest "$batch"
if [ "$failed" != 0 ]; then echo "$batch failed"; exit 1; fi
echo "$batch done"
