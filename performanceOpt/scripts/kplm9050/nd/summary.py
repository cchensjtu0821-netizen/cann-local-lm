"""Verify phone traces/partitions and aggregate non-traced autoregressive runs."""
from pathlib import Path
import hashlib
import json
import re
import statistics as stats
import numpy as np

from layout import weights

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PLANS = {
    "single": ["single28"], "large": ["large28"], "bank": ["all28"],
    "three": ["c14", "end14", "ch"],
}
STRIDE = 15335424


def sha256(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_models():
    bank = ROOT / "banks.bin"
    assert sha256(bank) == (ROOT / "banks.sha256").read_text().split()[0] == (
        RESULTS / "banks.sha256").read_text().split()[0]
    assert bank.stat().st_size == STRIDE * 28
    manifests = {}
    spans = {}
    for name in sum(PLANS.values(), []):
        p = MODELS / (name + ".omc")
        meta = json.loads(p.with_suffix(".info").read_text())
        digest = sha256(p)
        assert p.stat().st_size == meta["size"]
        assert digest == meta["sha256"] == p.with_suffix(".ok").read_text().split()[0]
        assert digest == (RESULTS / (name + ".sha256")).read_text().split()[0]
        assert "partition type NPU:1, CPU:0, GPU:0, ISP:0" in p.with_suffix(".log").read_text()
        raw = p.with_suffix(".json").read_text()
        assert "NPUCL" in raw and "CPUCL" not in raw
        g, = json.loads(raw)["graph"]
        assert [op["type"] for op in g["op"] if op["type"] not in ("Data", "Const")] == ["GraphOp", "NetOutput"]
        ops = next(a["value"]["list"]["s"] for a in g["attr"] if a["key"] == "original_op_name_list")
        ext = meta.get("external", 0)
        if meta["depth"] == 28:
            assert len(ops) == 226 and ops[-1] == "op_logits" and meta["head"] == 1
            assert all(f"op_att{i}" in ops for i in range(28))
        manifests[name] = dict(omc_bytes=meta["size"], sha256=digest, start=meta["start"],
            decoder_layers=meta["depth"], lm_head=bool(meta["head"]), original_nodes=len(ops),
            npu_partitions=1, prebound_layers=ext, prebound_bytes=STRIDE * ext)
        spans[name] = {(i, key, j): (off, n) for off, n, i, key, j in meta["spans"]}
        assert len(spans[name]) == len(meta["spans"])
    # Compare each packed byte and scale against the source cache after Cube reordering.
    with bank.open("rb") as b:
        for i in range(29):
            for key in (["head"] if i == 28 else ["qkv", "out", "gu", "down"]):
                for j, tensor in enumerate(weights(i, key)):
                    v = memoryview(tensor).cast("B")
                    if j == 0 and i < 28:
                        assert b.read(len(v)) == v
                    for group in PLANS.values():
                        name = group[0] if len(group) == 1 else group[i // 14]
                        if j == 0 and i < manifests[name]["prebound_layers"]:
                            continue
                        off, n = spans[name].pop((i, key, j))
                        with (MODELS / (name + ".omc")).open("rb") as f:
                            f.seek(off)
                            assert n == len(v) and f.read(n) == v, (name, i, key, j)
        assert b.tell() == bank.stat().st_size
    assert not any(spans.values())
    return manifests


def load(tag):
    s = (RESULTS / (tag + ".log")).read_text()
    assert s.rstrip().endswith("PASS\nrc=0"), tag
    return s


def ids(tag):
    return [int(i) for i in re.findall(r"^step=\d+ token=(\d+)", load(tag), re.M)]


def compare_outputs(mode):
    reference = ids("single_long_" + mode[0])
    labels = ["original", "all", "large", "check", "single"]
    for label in labels:
        tag = label + "_" + mode
        assert ids(tag) == reference[:33], tag
        for j in range(3):
            base = (RESULTS / f"single_{mode}_{j}.bin").read_bytes()
            assert len(base) == 2 * 84480
            assert (RESULTS / f"{tag}_{j}.bin").read_bytes() == base
            assert np.frombuffer(base, "<f2").argmax() == reference[j]
    ref = json.loads((RESULTS / f"single_{mode}.json").read_text())
    assert ref["finite"] and ref["phone"] == ref["ref"] == reference[:3]
    assert ref["values"] == 3 * 84480 and min(ref["cos"]) > .99
    return dict(torch=ref, bit_identical_phone_traces=labels, compared_positions=3,
                autoregressive_id_count=len(reference),
                id_sha256=hashlib.sha256(np.asarray(reference, "<i4").tobytes()).hexdigest())


def benchmark(plan, mode, steps, tags, manifests):
    graphs = PLANS[plan]
    prompt = 7 if mode == "text" else 71
    reference = ids("single_long_" + mode[0])
    runs, latencies = [], []
    for tag in tags:
        s = load(tag)
        assert "priority=3\nstrict: NPU only, fallback disabled, requested mode=4 band=0" in s
        assert "selected HIAI_F" in s and "affinity=4000 rc=0" in s
        assert re.findall(r"^loading (\w+)", s, re.M) == graphs
        assert [int(n) for n in re.findall(r"^prebound=(\d+)", s, re.M)] == [
            manifests[g]["prebound_layers"] for g in graphs if manifests[g]["prebound_layers"]]
        load_ms = float(re.search(rf"load_ms=([\d.]+) layers=28 calls={len(graphs)}\n", s)[1])
        pf, wall = map(float, re.search(rf"prompt={prompt} prefill_ms=([\d.]+) wall{steps}_ms=([\d.]+)", s).groups())
        assert ids(tag) == reference[:steps+1], tag
        items = re.findall(r"^step=(\d+) token=\d+ total_ms=([\d.]+) head_ms=([\d.]+)", s, re.M)
        assert [int(i) for i, _, _ in items] == list(range(steps+1))
        assert all((float(h) > 0) == (len(graphs) > 1) for _, _, h in items)
        vals = [float(v) for _, v, _ in items[1:]]
        assert all(v > 0 for v in vals) and abs(wall-sum(vals)) < wall * .01
        latencies.extend(vals)
        kv, pick, fused = re.search(r"kv_us=([\d.]+) pick_us=([\d.]+) head_in_graph=(\d)", s).groups()
        assert int(fused) == int(len(graphs) == 1)
        sync = [float(x) for x in re.findall(r"^graph=\d+ avg_ms=([\d.]+)", s, re.M)]
        assert len(sync) == len(graphs)
        runs.append(dict(tag=tag, load_ms=load_ms, prefill_ms=pf, wall_ms=wall, tps=steps*1000/wall,
                         sync_ms_per_graph=sync, kv_us=float(kv), pick_us=float(pick)))
    def avg(k):
        return stats.fmean(r[k] for r in runs)
    return dict(graphs=graphs, prompt=prompt, decode_steps_per_run=steps, runs=runs,
                load_ms=avg("load_ms"), prefill_ms=avg("prefill_ms"), positions_per_s=prompt*1000/avg("prefill_ms"),
                decode_tps=steps*1000/avg("wall_ms"), mean_ms=avg("wall_ms")/steps,
                p50_ms=float(np.percentile(latencies, 50)), p95_ms=float(np.percentile(latencies, 95)),
                mean_sync_ms=stats.fmean(sum(r["sync_ms_per_graph"]) for r in runs),
                kv_us=avg("kv_us"), pick_us=avg("pick_us"))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable data checks")
    manifests = audit_models()
    packed = json.loads((ROOT.parent / "offline.json").read_text())["checked"]
    assert packed == dict(matrices=197, values=988545024, scales=7723008, bytes=509718528)
    u = np.random.default_rng(908).integers(0, 256, (128, 64), dtype=np.uint8).reshape(-1)
    want = np.stack([(u << 4).view("i1") >> 4, u.view("i1") >> 4], -1)
    want = want.reshape(4, 128, 32).transpose(0, 2, 1).reshape(-1)
    assert np.array_equal(want, np.fromfile(RESULTS / "cube8.bin", "<f2"))
    checks, tests = {}, {}
    for mode in ["text", "image"]:
        k = mode[0]
        checks[mode] = compare_outputs(mode)
        for plan in (PLANS if mode == "text" else ["single", "large"]):
            tags = [plan + "_" + k + v for v in "abc"]
            tests[plan+"_"+mode] = benchmark(plan, mode, 64, tags, manifests)
        for plan, prefix in [("single", "single_long_"), ("large", "long_")]:
            tests[plan+"_long_"+mode] = benchmark(plan, mode, 192 if k=="t" else 160, [prefix+k], manifests)
    for key, row in tests.items():
        print(f"{key:20s} load {row['load_ms']:7.2f} prefill {row['prefill_ms']:6.2f} "
              f"tps {row['decode_tps']:.3f} avg {row['mean_ms']:.3f} p95 {row['p95_ms']:.3f} "
              f"RunSync {row['mean_sync_ms']:.3f} kv/pick(us) {row['kv_us']:.1f}/{row['pick_us']:.1f}")
    out = dict(date="2026-12-30", device="CMM-AL10 Kirin9050Pro_v2_0", random_weights=True,
               vocab_size=84480, context_capacity=256, batch=1, group_size=128,
               precision="INT4 weights, per-token INT8 activations, FP16 inter-op",
               prefill="T=1 through first greedy ID, excludes model load and CPU ViT",
               decode="sum of steps / sum of wall time including lm_head, KV update and greedy selection",
               settings=dict(PERF=4, BAND=0, PRIORITY=3, PIN="0x4000", fallback=False),
               cube_basis_matches=want.size, checked_pack=packed, models=manifests,
               checks=checks, benchmarks=tests)
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
