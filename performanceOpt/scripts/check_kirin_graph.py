"""Check an ATC --mode=1 dump against an exported KPLM graph manifest."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

artifact, dump = map(Path, sys.argv[1:])
graph = artifact.parent.parent
manifest = json.loads((graph.parent / "manifest.json").read_text())
spec = next(g for g in manifest["graphs"] if g["name"] == graph.name)
model = json.loads(dump.read_text())
graphs = model["graph"]
with artifact.open("rb") as f:
    if f.read(4) != b"IMOD":
        raise ValueError("Wrong OMC header")
    f.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        digest.update(chunk)


def attr(node, key, default=""):
    return next(((a.get("value") or {}).get("s",default)
                 for a in node.get("attr", []) if a["key"] == key), default)


def desc(d):
    return {"shape": d["shape"]["dim"], "dtype": d["dtype"].removeprefix("DT_").lower()}


inputs = [dict(name=o["name"], **desc(o["input_desc"][0]))
          for o in graphs[0]["op"] if o["type"] == "Data"]
outputs = [desc(d) for o in graphs[0]["op"] if o["type"] == "NetOutput"
           for d in o["input_desc"]]
expected = [dict(i, name=("x" if i["name"] == "hidden" else i["name"]),
                 dtype=i.get("dtype", "float16")) for i in spec["inputs"]]
if inputs != expected or outputs != [dict(shape=s,dtype="float16") for s in spec["outputs"]]:
    raise ValueError((inputs, outputs, expected))
placement = {}
for g in graphs:
    for node in g["op"]:
        engine = attr(node, "_ge_attr_op_kernel_lib_name") or "unassigned"
        placement.setdefault(engine, Counter())[node["type"]] += 1
print(json.dumps(dict(sha256=digest.hexdigest(), bytes=artifact.stat().st_size,
                      synthetic=manifest["synthetic"], inputs=inputs, outputs=outputs,
                      graph_count=len(graphs), kernel_libraries=placement), indent=2))
