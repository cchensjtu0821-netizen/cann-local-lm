"""Recompute the follow-up metrics from local phone logs or an unpacked result bundle."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
import struct
from zipfile import ZipFile, ZIP_DEFLATED

D = Path(__file__).resolve().parent
FILES = set()
SCENARIOS = [
    # log prefix, decoder, prefill (text and image), long, description
    ("gqa_all28", "all28", (1, 1), True, "原始注意力对照"),
    ("gqa_fast28", "fast28", (1, 1), True, "展开查询和注意力加权循环"),
    ("control", "all28", (1, 1), False, "原版逐位置推理，同轮对照"),
    ("pair", "ov4", (6, 6), False, "四组双缓冲，分块反量化"),
    ("pair_long", "ov4", (6, 6), True, "四组双缓冲，分块反量化"),
    ("static", "os4", (6, 6), False, "固定片上地址，合并缩放系数搬运"),
    ("flat", "of4", (6, 6), False, "权重平铺搬运"),
    ("wide", "os4", (6, 14), False, "固定片上地址，图文改用14位置"),
    ("l1", "ol2", (6, 14), False, "权重经L1中转"),
    ("vec", "vs4", (6, 14), False, "Cube和向量内核均用固定片上地址"),
    ("vec_long", "vs4", (6, 14), True, "Cube和向量内核均用固定片上地址"),
]
KV = ["base", "pair", "static", "flat", "wide", "l1", "vec"]
if (D / "results/inside_ta.log").is_file():
    SCENARIOS.append(("inside", "vfull", (1, 1), False, "优化后投影权重全内置，逐位置"))
    KV.append("inside")
if (D / "results/inside_long_ta.log").is_file():
    SCENARIOS.append(("inside_long", "vfull", (1, 1), True, "优化后投影权重全内置，逐位置"))

SCENARIOS += [
    ("match", "vs4", (6,14), False, "分片对照，四核交错分配"),
    ("block", "block55", (6,14), False, "四核连续词表分片，每核55块"),
    ("ahead0", "ahead0", (6,14), False, "末层残差归一化和头融合，延后载入"),
    ("ahead1", "ahead1", (6,14), False, "同一融合内核提前载入首批权重"),
    ("shared0", "shared0", (6,14), False, "共享外置头，关闭末层down预读"),
    ("shared1", "shared1", (6,14), False, "共享外置头，末层down额外预读96KiB"),
    ("cmpbase", "vs4", (6,14), False, "选词及分块对照，CPU选词"),
    ("pick", "pick4", (6,14), False, "全词表评分，NPU局部Top1和全局归约"),
    ("newpf", "vs4", (6,14), False, "预填充成对处理，CPU选词"),
    ("combo", "pick4", (6,14), False, "优化预填充和NPU选词"),
    ("cmpbase_long", "vs4", (6,14), True, "长测对照，CPU选词"),
    ("combo_long", "pick4", (6,14), True, "优化预填充和NPU选词长测"),
]
KV.extend(["block","ahead0","ahead1","shared0","shared1","pickcheck","newpf","combotrace"])
COMPACT_CHECKS=["pick","combo"]
SIX_RUNS={"ahead0","ahead1","shared0","shared1"}


def read(rel):
    FILES.add(rel)
    return (D / rel).read_bytes()


def lines(tag):
    s = read("results/" + tag + ".log").decode()
    assert s.rstrip().endswith("PASS\nrc=0"), tag
    return s


def ids(s):
    return [int(i) for i in re.findall(r"^step=\d+ token=(\d+)", s, re.M)]


def graph(name):
    prefix = f"models/{name}."
    meta = json.loads(read(prefix+"info"))
    digest = read(prefix+"ok").split()[0].decode()
    assert digest == meta["sha256"] == read(f"results/{name}.sha256").split()[0].decode()
    model = D / (prefix + "omc")
    if model.is_file():
        with model.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
        assert model.stat().st_size == meta["size"]
    assert b"partition type NPU:1, CPU:0, GPU:0, ISP:0" in read(prefix+"log")
    data = read(prefix+"json")
    assert b"NPUCL" in data and b"CPUCL" not in data
    g, = json.loads(data)["graph"]
    assert sum(op["type"]=="GraphOp" for op in g["op"]) == 1
    ops = next(a["value"]["list"]["s"] for a in g["attr"] if a["key"]=="original_op_name_list")
    expected=225 + int(meta["head"])
    if name.startswith(("ahead","shared")):expected=225
    if name.startswith("pick"):expected=227
    assert len(ops) == expected and meta["depth"] == 28
    assert all(f"op_att{i}" in ops for i in range(28))
    if name.startswith("pick"):assert ops[-2:]==["op_local_best","op_winner"]
    if name.startswith("shared"):
        assert sum(op["name"]=="w28_head_q" and op["type"]=="Data" for op in g["op"])==1
        assert meta["shared_head"] and not any(i==28 and j==0 for _,_,i,k,j in meta["spans"])
    return {k:meta.get(k,False) for k in ("size","sha256","depth","external","head","shared_head")}


def verify(mode, reference):
    kv = read(f"results/basekv_{mode}.kvsum").split()[0].decode()
    assert re.fullmatch("[a-f0-9]{64}", kv)
    for v in KV:
        tag = f"{v}kv_{mode}"
        assert ids(lines(tag)) == reference[:33], tag
        assert read("results/"+tag+".kvsum").split()[0].decode() == kv, tag
        for i in range(3):
            got = read(f"results/{tag}_{i}.bin")
            assert got == read(f"results/single_{mode}_{i}.bin") and len(got)==168960, tag
            assert max(enumerate(struct.iter_unpack("<e", got)), key=lambda p:p[1][0])[0] == reference[i]
    ref = json.loads(read(f"results/single_{mode}.json"))
    assert ref["phone"]==ref["ref"]==reference[:3]
    for v in COMPACT_CHECKS:
        tag=f"{v}kv_{mode}"
        assert "npu_selection=1 diagnostic_logits=0" in lines(tag) and ids(lines(tag))==reference[:33]
        assert read("results/"+tag+".kvsum").split()[0].decode()==kv
        dbg=("pickcheck" if v=="pick" else "combotrace")+"kv_"+mode
        assert "npu_selection=1 diagnostic_logits=1" in lines(dbg) and ids(lines(tag))==ids(lines(dbg))
    return {"after_decode_steps":32,"kv_bytes":28*786432,"kv_sha256":kv,
            "bitwise_verified_against_baseline":KV,"compared_logits":3*84480,
            "ids_and_kv_only_in_compact_mode":COMPACT_CHECKS,
            "top1":ref["ref"],"min_cosine_against_torch_w4a8":min(ref["cos"])}


def pct(xs, q):
    vals = sorted(xs)
    p = (len(vals)-1)*q
    i = math.floor(p)
    return vals[i] + (p-i)*(vals[math.ceil(p)]-vals[i])


def run(tag, decoder, pf, inputs, n, ref, models):
    s = lines(tag)
    assert "strict: NPU only, fallback disabled, requested mode=4 band=0" in s
    assert "priority=3\n" in s and "selected HIAI_F\n" in s and "affinity=4000 rc=0" in s
    assert re.findall(r"^loading (\w+)", s, re.M) == [decoder] and "head_in_graph=1" in s
    if decoder=="pick4":assert "npu_selection=1 diagnostic_logits=0" in s
    if decoder.startswith("shared"):assert "shared_head_bytes=64880640" in s
    assert ids(s)==ref[:n+1], tag
    load = float(re.search(r"load_ms=([\d.]+) layers=28 calls=1\n",s)[1])
    prefill, wall = map(float,re.search(rf"prompt={inputs} prefill_ms=([\d.]+) wall{n}_ms=([\d.]+)",s).groups())
    sync = float(re.search(r"graph=0 avg_ms=([\d.]+)",s)[1])
    kv, pick = map(float,re.search(r"kv_us=([\d.]+) pick_us=([\d.]+)",s).groups())
    chunks, tail, chunk_ms = 0, inputs, 0.0
    if pf > 1:
        prefix="opt" if tag.startswith(("newpf_","combo_")) else "pf"
        assert f"prefill_graph={prefix}{pf} rows={pf} shared_kv=28 shared_banks={models[decoder]['external']}" in s
        chunks,tail,chunk_ms = re.search(rf"pf{pf}_calls=(\d+) tail=(\d+) chunk_wall_ms=([\d.]+)",s).groups()
        chunks,tail,chunk_ms = int(chunks),int(tail),float(chunk_ms)
        assert tail==1 and chunks==math.ceil((inputs-tail)/pf)
    else:
        assert "prefill_graph=" not in s
    steps = re.findall(r"^step=(\d+) token=(\d+) total_ms=([\d.]+) head_ms=0\.00000",s,re.M)
    assert [int(j) for j,_,_ in steps]==list(range(n+1))
    lat = [float(x) for _,_,x in steps[1:]]
    assert abs(sum(lat)-wall)<.01*wall and min(lat)>0
    return dict(tag=tag,load_ms=load,prefill_ms=prefill,pf_calls=chunks,tail=tail,chunk_ms=chunk_ms,
                wall_ms=wall,tps=n*1000/wall,run_sync_ms=sync,kv_us=kv,pick_us=pick), lat, steps


def write_csv(name, rows):
    with (D / name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)
    FILES.add(name)


def main():
    if not __debug__:
        raise RuntimeError("Use normal Python mode to enable assertions")
    models = {name:graph(name) for name in sorted({r[1] for r in SCENARIOS}|{"pf6","pf14","opt6","opt14","picktrace"})}
    assert read("head.sha256").split()==read("results/head.sha256").split()
    for name in ("down0","down1"):
        info=json.loads(read(f"models/{name}.info"))
        duplicated=[(off,n) for off,n,i,k,j in info["spans"] if k=="head" and j==0]
        assert len(duplicated)==2 and all(n==64880640 for _,n in duplicated)
        if (D/"head.i4").exists():
            h=(D/"head.i4").read_bytes()
            assert hashlib.sha256(h).hexdigest()==read("head.sha256").split()[0].decode()
            with (D/f"models/{name}.omc").open("rb") as f:
                for off,n in duplicated:
                    f.seek(off)
                    assert f.read(n)==h
    ref = {m:ids(lines("single_long_"+m[0])) for m in ("text","image")}
    accuracy = {m:verify(m,x) for m,x in ref.items()}
    summary = [["组","说明","输入","Decode图","Prefill分块","输入位置","轮数","每轮步数","加载ms","首词ms","输入位置/s",
                "Decode token/s","均值ms","P50 ms","P95 ms","RunSync ms","KV μs","选词 μs","到120需再降ms",
                "第1轮token/s","第2轮token/s","第3轮token/s","第4轮token/s","第5轮token/s","第6轮token/s"]]
    detail = [["日志名","Decode图","输入","分块","加载ms","首词ms","分块调用次数","尾部单步次数","分块ms","Decode步数","墙钟ms","token/s","RunSync ms","KV μs","选词 μs"]]
    per_token = [["日志名","阶段","位置序号","输出ID","ms"]]
    tests = {}
    for key, model, batches, long, desc in SCENARIOS:
        for mode, pf in zip(("text","image"),batches):
            text = mode=="text"
            inputs = 7 if text else 71
            n = (192 if text else 160) if long else 64
            runs, latency = [], []
            for suffix in ("abcdfe" if key in SIX_RUNS else "abc"):
                tag = f"{key}_{mode[0]}{suffix}"
                data, lat, steps = run(tag,model,pf,inputs,n,ref[mode],models)
                runs.append(data)
                latency.extend(lat)
                detail.append([tag,model,mode,pf,data["load_ms"],data["prefill_ms"],data["pf_calls"],data["tail"],
                              data["chunk_ms"],n,data["wall_ms"],data["tps"],data["run_sync_ms"],data["kv_us"],data["pick_us"]])
                per_token.extend([tag,"prefill" if j=="0" else "decode",j,tok,ms] for j,tok,ms in steps)
            def mean(k):return fmean(r[k] for r in runs)
            prefill = mean("prefill_ms")
            ms = mean("wall_ms")/n
            group = f"{key}_{mode}"
            result = dict(model=model,prompt=inputs,chunk=pf,steps=n,load_ms=mean("load_ms"),prefill_ms=prefill,
                input_per_s=1000*inputs/prefill,tps=1000/ms,mean_ms=ms,p50_ms=pct(latency,.50),p95_ms=pct(latency,.95),
                sync_ms=mean("run_sync_ms"),kv_us=mean("kv_us"),pick_us=mean("pick_us"),target_gap_ms=ms-1000/120,runs=runs)
            tests[group]=result
            summary.append([group,desc,"文本" if text else "图文",model,pf,inputs,len(runs),n]+[result[k] for k in (
                "load_ms","prefill_ms","input_per_s","tps","mean_ms","p50_ms","p95_ms","sync_ms","kv_us","pick_us","target_gap_ms")]+[r["tps"] for r in runs]+[""]*(6-len(runs)))
            print(f"{group:23s}  {prefill:7.2f} ms   {1000/ms:6.3f} t/s   p95 {result['p95_ms']:.3f}")
    write_csv("tuning_summary.csv",summary)
    write_csv("tuning_runs.csv",detail)
    write_csv("tuning_tokens.csv",per_token)
    stats=dict(groups=len(tests),runs=len(detail)-1,decode_steps=len(per_token)-len(detail))
    print(stats)
    (D / "tuning.json").write_text(json.dumps(dict(counts=stats,models=models,checks=accuracy,benchmarks=tests),
                                            indent=2,allow_nan=False)+"\n")
    FILES.update({"tuning.py","tuning.json","kirin9050_v84480_benchmarks.zip"})
    for name in ["README.md","BENCHMARKS.md","PREFETCH_NOTES.md","EXPERIMENTS.md","LIMITS.md"]:
        if (D / name).exists():FILES.add(name)
    # Standalone single-request diagnostics. No throughput from these scripts enters the ranking.
    if (D/"stream_report.py").is_file():
        FILES.update({"stream_report.py","stream_summary.csv","stream_probe.cpp","stream.c",
                      "stream_build.sh","make.py","nd.h","models/stream28b.ok","models/stream28b.omc",
                      "models/stream28b.log","models/stream28b.json","results/stream_main_b.log",
                      "results/stream_main_c.log","results/stream_control_a.log","results/stream_control_b.log"})
    with ZipFile(D / "kirin9050_v84480_latest.zip","w",ZIP_DEFLATED,compresslevel=5) as z:
        hashes = []
        for name in sorted(FILES):
            raw = (D / name).read_bytes()
            hashes.append(hashlib.sha256(raw).hexdigest()+"  "+name)
            z.writestr(name,raw)
        z.writestr("SHA256SUMS","\n".join(hashes)+"\n")


if __name__=="__main__":
    main()
