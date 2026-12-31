#!/bin/sh
set -eu
base=/data/local/tmp/kplm_full_20261230a
cd "$base/w2_sym2"
batch=$1
case "$batch" in ''|*[!a-z0-9_]*) exit 2;; esac
mkdir -p compare
dest=compare/$batch
mkdir "$dest"
cp "nd/$batch.plan" "$dest/settings"
sha256sum ../nd/run2 nd/banks.bin nd/pf6.omc nd/pf14.omc emb84480.bin vit_phone.bin >"$dest/common.sha256"
while read -r tag graph input n kind;do
    case "$tag$graph$input$n$kind" in *[!a-z0-9_]*)exit 2;;esac
    case "$input" in text) pf=pf6;;image) pf=pf14;;*)exit 2;;esac
    opts=""
    case "$kind" in time) :;; kv) opts="DUMP_KV=1";;trace)opts="DUMP_KV=1 TRACE=1";;*)exit 2;;esac
    if [ ! -s "$dest/$graph.sha256" ];then sha256sum "nd/$graph.omc" > "$dest/$graph.sha256";fi
    path="$dest/$tag.log"; test ! -e "$path"
    rc=0
    timeout 25 env PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 PF=$pf STEPS=$n $opts ../nd/run2 "$input" "$graph" > "$path" 2>&1 || rc=$?
    echo "rc=$rc" >> "$path"
    if [ "$rc" != 0 ] || ! grep -q '^PASS$' "$path";then tail -8 "$path";exit 2;fi
    if [ "$kind" != time ];then sha256sum nd/full_kv.bin > "$dest/$tag.kvsum";fi
    if [ "$kind" = trace ];then
        for j in 0 1 2;do cp nd/logits$j.bin "$dest/${tag}_$j.bin";done
    fi
    echo "$tag $(grep '^prompt=' "$path")"
done < "$dest/settings"
tar -C compare -cf "nd/$batch.tar" "$batch"
echo "done $batch"
