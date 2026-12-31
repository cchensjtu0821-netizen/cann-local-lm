"""Verify local kernel cache objects. This does not establish OMC placement."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "outputs/cann-cache/kernel_cache/Kirin9030"
    records = []
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text())
        if "binFileName" not in data:
            continue
        binary = path.with_suffix(".o")
        if binary.name != data["binFileName"] + data["binFileSuffix"]:
            raise ValueError(f"mismatched file name for {path}")
        actual = hashlib.sha256(binary.read_bytes()).hexdigest()
        if actual != data["sha256"]:
            raise ValueError(f"checksum mismatch for {path}")
        records.append(dict(file=binary.name, bytes=binary.stat().st_size,
                            core=data.get("coreType"), sha256=actual))
    if not records:
        raise SystemExit("No Kirin9030 kernel metadata found")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
