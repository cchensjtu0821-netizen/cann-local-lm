"""Restore validated OMC, probes, packed banks and compiler inputs in an empty directory."""
from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
HERE = Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    manifest=json.loads((HERE/"variant_files.json").read_text())
    dest=args.destination
    dest.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(args.archive) as z:
        files=json.loads(z.read("index.json"))
        if set(files)!=set(manifest):raise ValueError("unexpected file set")
        for rel in sorted(files,key=lambda n:"expand" in files[n]):
            path=dest/rel
            if not path.resolve().is_relative_to(dest.resolve()):raise ValueError(rel)
            path.parent.mkdir(parents=True,exist_ok=True)
            meta=files[rel]
            with path.open("xb") as f:
                if "expand" in meta:
                    # Re-create the exact signed nibbles of the W4 control path.
                    source=meta["expand"]
                    if source not in ("mix","sym2"):raise ValueError(source)
                    u=(np.arange(256,dtype="i2")[:,None] >> np.arange(0,8,2)) & 3
                    q=2*u-3 if source=="sym2" else u-2
                    lut=((q[:,::2]&15)|((q[:,1::2]&15)<<4)).astype("u1")
                    with (dest/"w2"/source/"banks.bin").open("rb") as stream:
                        for data in iter(lambda:stream.read(1048576),b""):
                            f.write(lut[np.frombuffer(data,"u1")].tobytes())
                else:
                    for key in meta["blocks"]:
                        chunk=z.read("blocks/"+key)
                        if hashlib.sha256(chunk).hexdigest()!=key:raise ValueError(key)
                        f.write(chunk)
            with path.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
            if actual!=manifest[rel]["sha256"] or path.stat().st_size!=manifest[rel]["size"]:
                raise ValueError("mismatched output "+rel)
    print("PASS",len(files),"files,",sum(n.endswith('.omc') for n in files),"OMC")
if __name__=="__main__":main()
