"""Transfer verified scratch ONNX files to the Mac, reusing identical local weights."""
from pathlib import Path
import io
import hashlib
import json
import mmap
import struct
import sys
import zlib
from layout import weights

ROOT = Path("/home/admin/kplm_random_1b/ndbuild")
OUTPUT = Path(__file__).resolve().parent / "cleanup" / "after_tuning"
NAMES = ["fast28", "pf6", "ov4", "os4", "of4", "pf14", "ol2", "vs4", "vfull"]
if "heads" in sys.argv[2:]:
    OUTPUT=OUTPUT.parent / "after_heads"
    NAMES=["block55","ahead0","ahead1","down0","down1","shared0","shared1","picktrace","pick4","opt6","opt14"]


def encode():
    for name in NAMES:
        src = ROOT / (name+".onnx")
        assert src.is_file() and not src.is_symlink()
        with src.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as raw:
            parts, spans = [], []
            start = 0
            for i in range(28 if name.startswith(("pf","opt")) else 29):
                for key in (["head"] if i==28 else ["qkv","out","gu","down"]):
                    for j,w in enumerate(weights(i,key)):
                        if j==0 and ((i<28 and name!="vfull") or name.startswith("shared")):
                            continue
                        b=memoryview(w).cast("B")
                        off=raw.find(b[:128],start)
                        assert off>=start and raw[off:off+len(b)]==b
                        parts.append(raw[start:off])
                        spans.append([off,len(b),i,key,j])
                        start=off+len(b)
            parts.append(raw[start:])
            metadata=json.dumps(dict(name=name,size=len(raw),sha256=hashlib.sha256(raw).hexdigest(),spans=spans)).encode()
            buf=zlib.compress(struct.pack("<I",len(metadata))+metadata+b"".join(parts),3)
            sys.stdout.buffer.write(struct.pack("<I",len(buf))+buf)
            sys.stdout.buffer.flush()


def decode():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    digest={}
    for expected in NAMES:
        length,=struct.unpack("<I",sys.stdin.buffer.read(4))
        assert 0<length<10_000_000
        b=io.BytesIO(zlib.decompress(sys.stdin.buffer.read(length)))
        n,=struct.unpack("<I",b.read(4))
        d=json.loads(b.read(n))
        assert d["name"]==expected
        path=OUTPUT/(expected+".onnx")
        tmp=path.with_suffix(".partial")
        with tmp.open("wb") as f:
            for off,size,i,key,j in d["spans"]:
                assert off>=f.tell()
                f.write(b.read(off-f.tell()))
                w=weights(i,key)[j]
                assert w.nbytes==size
                w.tofile(f)
            f.write(b.read())
        with tmp.open("rb") as f:
            assert tmp.stat().st_size==d["size"] and hashlib.file_digest(f,"sha256").hexdigest()==d["sha256"]
        if path.exists():
            with path.open("rb") as old:
                assert hashlib.file_digest(old,"sha256").hexdigest()==d["sha256"]
        tmp.replace(path)
        digest[path.name]=dict(size=d["size"],sha256=d["sha256"])
        print("verified",path.name,d["size"],flush=True)
    (OUTPUT/"onnx.json").write_text(json.dumps(digest,indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="encode":encode()
    elif sys.argv[1]=="decode":decode()
