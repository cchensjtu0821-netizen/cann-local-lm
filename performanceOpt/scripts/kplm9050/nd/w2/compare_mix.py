"""Compare mixed W2A8 + W4A8 traces from a two-step 9050 run.

Example (from w2):
  python compare_mix.py mix/check mixref/check sym2/check symref/check --json check.json
A single directory reports CPU metrics only. For a nonstandard path use
mix=PATH, mixref=PATH, sym2=PATH, or symref=PATH. --require-pairs rejects
incomplete pairs. Device-to-device comparison includes the entire KV files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = {"signed": ("mix","mixref"), "symmetric": ("sym2","symref")}
MODES = {"text":7, "image":71}
KV_SHAPE = (28,12,256,128)
VOCAB = 84480


def directory(spec):
    tag,sep,path = spec.partition("=")
    folder = Path(path if sep else spec)
    if not folder.is_dir() and not folder.is_absolute():
        folder = HERE/folder
    tags = [tag] if sep else [p for p in reversed(folder.parts)
                               if any(p in pair for pair in PAIRS.values())]
    if not tags or not any(tags[0] in pair for pair in PAIRS.values()):
        raise ValueError(f"Unknown model in {spec}. Use e.g. sym2=PATH.")
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return tags[0],folder


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def device_tokens(folder,mode,tag):
    path = folder/f"{mode}.log"
    log = path.read_text()
    if not all(re.search(pattern,log,re.M) for pattern in (
            r"^PASS$", r"\blayers=28\b", r"\bdiagnostic_logits=1\b",
            rf"^prompt={MODES[mode]} .*\bwall2_ms=")):
        raise ValueError(f"{path}: expected successful 28-layer STEPS=2 trace")
    # Even byte-identical captures are not an independent device check if
    # one run was copied twice. Verify the weight bank width from the graph.
    ports = re.findall(r"^ports 58->30 bytes (.*)$",log,re.M)
    stride = 15335424 if tag.endswith("ref") else 7667712
    if len(ports)!=1 or ports[0].split()[30:58] != [str(stride)]*28:
        raise ValueError(f"{path}: expected 28 {stride}-byte banks for {tag}")
    rows = re.findall(r"^step=(\d+) token=(\d+)\b",log,re.M)
    if [int(i) for i,_ in rows] != [0,1,2]:
        raise ValueError(f"{path}: expected steps 0, 1, 2")
    return [int(t) for _,t in rows]


def reference(family):
    folder = (HERE if family == "signed" else HERE/"sym")/"ref_mix"
    meta = json.loads((folder/"summary.json").read_text())
    vis = HERE/"vision/vit8_phone.bin"
    if (meta["backbone"] != family+" W2A8" or meta["head"] != "W4A8"
            or meta["vision"] != vis.name or meta["sha256"][vis.name] != sha(vis)):
        raise ValueError(f"{folder}: unexpected model or stale ViT input")
    for mode,prompt in MODES.items():
        x = meta[mode]
        if (x["prompt"],x["valid_kv"],len(x["steps"])) != (prompt,prompt+2,3):
            raise ValueError(f"{folder}: bad {mode} CPU reference dimensions")
    return folder,meta


def trace(folder,mode,tokens):
    arrays = {}
    for suffix in ("0","1","2","kv"):
        path = folder/f"{mode}_{suffix}.bin"
        shape = KV_SHAPE if suffix=="kv" else (VOCAB,)
        if path.stat().st_size != np.prod(shape)*2:
            raise ValueError(f"{path}: wrong byte count")
        data = np.memmap(path,dtype="<f2",mode="r",shape=shape)
        if not np.isfinite(data).all():
            raise ValueError(f"{path}: NaN or infinity")
        if suffix!="kv" and data.argmax() != tokens[int(suffix)]:
            raise ValueError(f"{path}: logged token differs from first full-vocab argmax")
        arrays[suffix] = data
    return dict(tokens=tokens,arrays=arrays)


def metrics(a,b):
    x,y = a.astype("d").ravel(),b.astype("d").ravel()
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return dict(cosine=float((x@y)/denom) if denom else None,
                max_abs=float(abs(x-y).max()),values=int(x.size))


def top(a):
    ids = np.argsort(-a,kind="stable")[:3]
    scores = a[ids].tolist()
    return dict(tokens=ids.tolist(),scores=scores,margin=scores[0]-scores[1])


def compare_cpu(cpu,dev,prompt):
    rows = []
    divergence = None
    for j in range(3):
        x,y = [t["arrays"][str(j)] for t in (cpu,dev)]
        rows.append(dict(step=j,cpu=top(x),device=top(y),**metrics(x,y)))
        # Step j consumes the token predicted at step j-1. At a first
        # disagreement, step j logits and KV are still comparable.
        if cpu["tokens"][j] != dev["tokens"][j]:
            divergence = j
            break
    n = prompt+len(rows)-1
    a,b = [t["arrays"]["kv"][:,:,:n] for t in (cpu,dev)]
    kv = dict(positions=n,**metrics(a,b),layers=[metrics(x,y) for x,y in zip(a,b)])
    return dict(cpu_tokens=cpu["tokens"],device_tokens=dev["tokens"],
                first_different_step=divergence,logits=rows,kv=kv)


def exact(a,b):
    files = {}
    for key,x in a["arrays"].items():
        y = b["arrays"][key]
        # Byte views also distinguish positive and negative zero.
        count = int(np.count_nonzero(x.view("u1")!=y.view("u1")))
        files["kv" if key=="kv" else "logits_"+key] = dict(
            bytes=x.nbytes,different_bytes=count,identical=count==0,
            direct_sha256=hashlib.sha256(x).hexdigest(),
            expanded_sha256=hashlib.sha256(y).hexdigest())
    tokens_equal = a["tokens"]==b["tokens"]
    return dict(tokens_identical=tokens_equal,files=files,
                identical=tokens_equal and all(f["identical"] for f in files.values()))


def compare(folders,require_pairs=False):
    report = dict(devices={},pairs={},unpaired=[])
    for family,pair in PAIRS.items():
        tags = [t for t in pair if t in folders]
        if not tags:
            continue
        if len(tags)==1:
            if require_pairs:
                raise ValueError(f"Expected both {pair} for {family}")
            report["unpaired"].append(tags[0])
        else:
            if folders[tags[0]].samefile(folders[tags[1]]):
                raise ValueError(f"{family}: both device paths point to the same directory")
            report["pairs"][family] = dict(direct=pair[0],expanded=pair[1])
        ref,meta = reference(family)
        for tag in tags:
            report["devices"][tag] = dict(path=str(folders[tag]),reference=family,
                                          input_sha256=meta["sha256"])
        for mode,prompt in MODES.items():
            cpu = trace(ref,mode,[r["token"] for r in meta[mode]["steps"]])
            dev = {}
            for tag in tags:
                folder = folders[tag]
                dev[tag] = trace(folder,mode,device_tokens(folder,mode,tag))
                report["devices"][tag][mode] = compare_cpu(cpu,dev[tag],prompt)
            if len(tags)==2:
                report["pairs"][family][mode] = exact(dev[pair[0]],dev[pair[1]])
    checks = [entry[m]["identical"] for entry in report["pairs"].values() for m in MODES]
    report["all_checked_pairs_identical"] = all(checks) if checks else None
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=directory)
    p.add_argument("--json",type=Path,help="Save JSON to this file instead of stdout")
    p.add_argument("--require-pairs",action="store_true")
    args = p.parse_args()
    folders = dict(args.folders)
    if len(folders)!=len(args.folders):
        p.error("Duplicate model name")
    report = compare(folders,args.require_pairs)
    encoded = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.json:
        args.json.write_text(encoded)
        for tag,d in report["devices"].items():
            for mode in MODES:
                m = d[mode]
                print(tag,mode,"CPU",m["cpu_tokens"],"device",m["device_tokens"],
                      "cos",[s["cosine"] for s in m["logits"]],
                      "KV",m["kv"]["positions"],m["kv"]["cosine"])
        for family,checks in report["pairs"].items():
            print(family,"byte-identical",{m:checks[m]["identical"] for m in MODES})
        if report["unpaired"]:
            print("No paired device comparison for",report["unpaired"])
    else:
        print(encoded,end="")
    if report["all_checked_pairs_identical"] is False:
        raise SystemExit(1)


if __name__=="__main__":
    main()
