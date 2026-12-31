#!/bin/sh
# Each line is an independent batch-1 request. No other test is launched concurrently.
set -eu
base=/data/local/tmp/kplm_full_20261230a
batch=$1
case "$batch" in ''|*[!a-z0-9_]*) exit 2;; esac
dest="$base/w2tests/$batch"
mkdir -p "$base/w2tests"; mkdir "$dest"
cp "$base/nd/$batch.plan" "$dest/settings"
cd "$base"
sha256sum nd/run6 nd/run2 nd/banks.bin nd/pick4.omc nd/opt6.omc nd/opt14.omc emb84480.bin w2_vit/vit8_phone.bin >"$dest/common.sha256"
while read -r tag model input steps kind;do
    case "$tag$model$input$steps$kind" in *[!a-z0-9_]*) exit 2;; esac
    cd "$base"
    case "$input" in text) rows=6;; image) rows=14;; *) exit 2;; esac
    case "$model" in
      w4) cd "$base/w2_w4"; exe=run6; graph=pick4; pf=opt$rows ;;
      mix|mixref|sym2|symref)
        cd "$base/w2_$model"
        if [ ! -e "$dest/$model.sha256" ];then
            (cd nd && sha256sum -c SHA256SUMS && cat SHA256SUMS >"$dest/$model.sha256")
        fi
        exe=run2; if [ "$model" = mixref ] || [ "$model" = symref ];then exe=run6;fi
        graph=dec; pf=pf$rows ;;
      *) exit 2;;
    esac
    if [ ! -e "$dest/$model.features" ];then
        sha256sum emb84480.bin vit_phone.bin > "$dest/$model.features"
        cmp vit_phone.bin "$base/w2_vit/vit8_phone.bin"
    fi
    options=""
    case "$kind" in
        kv) options=DUMP_KV=1;;
        trace) options="TRACE=1 DUMP_KV=1";graph=trace;;
        time) :;;
        *) exit 2;;
    esac
    log="$dest/$tag.log"
    test ! -e "$log"
    rc=0
    timeout 20 env PERF=4 BAND=0 PRIORITY=3 PIN=0x4000 STEPS="$steps" PF="$pf" $options "$base/nd/$exe" "$input" "$graph" > "$log" 2>&1 || rc=$?
    echo "rc=$rc" >> "$log"
    if [ "$rc" != 0 ] || ! grep -q '^PASS$' "$log";then tail -8 "$log";exit 1;fi
    if [ "$kind" != time ];then sha256sum nd/full_kv.bin >"$dest/$tag.kvsum";fi
    if [ "$kind" = trace ];then
      for i in 0 1 2;do cp "nd/logits$i.bin" "$dest/${tag}_$i.bin";done
    fi
    echo "$tag $(grep ^prompt= "$log")"
done < "$dest/settings"
cd "$base/w2tests"
tar -cf "$batch.tar" "$batch"
echo "done $batch"
