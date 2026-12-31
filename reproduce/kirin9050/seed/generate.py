"""Build a reproducible standalone Qwen3 state_dict on a small Linux host."""
import hashlib, json, os, tempfile, shutil
from pathlib import Path
import torch

dest = Path("random_fp16.pth")
source = Path(os.environ["SCRIPTS"]).parent / "checkpoints/kirin_perception_lm/original/config.json"
cfg = json.loads(source.read_text())["llm_config"]
cfg.update(dtype="float16", torch_dtype="float16", use_cache=True)
seed = 20261230
torch.manual_seed(seed)
assert cfg["tie_word_embeddings"] and not cfg["attention_bias"]
assert cfg["model_type"] == "qwen3" and cfg["num_hidden_layers"] == 28
h, m, d = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
q, kv = cfg["num_attention_heads"]*d, cfg["num_key_value_heads"]*d
if dest.exists() or dest.with_suffix(".tmp").exists():
    raise FileExistsError("Use a fresh directory to protect the existing checkpoint")
if shutil.disk_usage(".").free < 5_000_000_000:
    raise OSError("Insufficient workspace for file-backed tensors and checkpoint")
sd = {}
def weight(key, rows, cols=None):
    if cols is None:
        w = torch.ones(rows, dtype=torch.float16)
    else:
        # File-backed storage can be paged out during torch.save without swap.
        with tempfile.NamedTemporaryFile(dir=".") as f:
            w = torch.from_file(f.name, shared=True, size=rows*cols, dtype=torch.float16).view(rows,cols)
            for chunk in w.split(512):
                chunk.copy_(torch.randn(chunk.shape, dtype=torch.float32)*cfg["initializer_range"])
    sd[key+".weight"] = w

weight("model.embed_tokens",cfg["vocab_size"],h)
sd["model.embed_tokens.weight"][cfg["pad_token_id"]].zero_()
for i in range(cfg["num_hidden_layers"]):
    p=f"model.layers.{i}."
    for n in ["input_layernorm","post_attention_layernorm"]:
        weight(p+n,h)
    for n in ["q","k"]:
        weight(p+"self_attn."+n+"_norm",d)
    for n,r,c in [("q",q,h),("k",kv,h),("v",kv,h),("o",h,q)]:
        weight(p+"self_attn."+n+"_proj",r,c)
    for n,r,c in [("gate",m,h),("up",m,h),("down",h,m)]:
        weight(p+"mlp."+n+"_proj",r,c)
    if i%4==3: print("generated",i+1,flush=True)
weight("model.norm",h)
count=sum(x.numel() for x in sd.values())
sd["lm_head.weight"]=sd["model.embed_tokens.weight"]
torch.save(sd,dest.with_suffix(".tmp"))
del sd
dest.with_suffix(".tmp").rename(dest)
Path("config.json").write_text(json.dumps(cfg,indent=2)+"\n")
def sha(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for buf in iter(lambda:f.read(4<<20),b""): digest.update(buf)
        return digest.hexdigest()
manifest=dict(synthetic=True,seed=seed,source=str(source),source_sha256=sha(source),
              torch=torch.__version__,parameters=count,bytes=dest.stat().st_size,
              checkpoint=dest.name,sha256=sha(dest),dtype="float16",tied_embeddings=True)
Path("manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(manifest)
