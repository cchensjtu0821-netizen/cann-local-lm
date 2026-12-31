"""Compare three raw FP16 output files in graph order, using Python 3.10+."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


def values(raw):
    result = [v[0] for v in struct.iter_unpack("<e", raw)]
    if not all(map(math.isfinite, result)):
        raise ValueError("NaN/Inf in tensor")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs=3, type=Path, metavar="OUT")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "fixture"
    meta = json.loads((root / "io.json").read_text())
    for item, path in zip(meta["outputs"], args.outputs, strict=True):
        raw = (root / item["file"]).read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            parser.error("Reference checksum mismatch for " + item["file"])
        if path.stat().st_size != item["bytes"]:
            parser.error(f"{path}: expected {item['bytes']} bytes")
        a, b = values(raw), values(path.read_bytes())
        denom = math.hypot(*a) * math.hypot(*b)
        cosine = math.fsum(x*y for x, y in zip(a, b)) / denom if denom else None
        print(json.dumps(dict(output=item["name"], cosine=cosine,
                             max_abs=max(abs(x-y) for x, y in zip(a, b)))))


if __name__ == "__main__":
    main()
