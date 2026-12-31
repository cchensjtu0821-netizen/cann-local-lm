"""Static batch-one components for the archived Kirin_PerceptionLM config."""

import torch
from torch import nn
from torch.nn import functional as F


class Weights:
    def __init__(self, directory=None):
        self.files = {}
        self.synthetic = directory is None
        if directory is not None:
            from safetensors import safe_open

            for path in sorted(directory.glob("*.safetensors")):
                with safe_open(path, framework="pt") as f:
                    for key in f.keys():  # noqa: SIM118 - safe_open is not a dict
                        if key in self.files:
                            raise ValueError("duplicate tensor: " + key)
                        self.files[key] = path
            if not self.files:
                raise ValueError("No *.safetensors in " + str(directory))

    def read(self, key, shape, rows=None):
        if self.synthetic:
            if len(shape) == 1:
                return torch.zeros(shape) if key.endswith("bias") else torch.ones(shape)
            return torch.randn(shape) * 0.012
        from safetensors import safe_open

        if key not in self.files:
            raise KeyError(key)
        with safe_open(self.files[key], framework="pt") as f:
            if rows is None:
                t = f.get_tensor(key)
            else:
                data = f.get_slice(key)
                if data.get_shape() != [151936, 1536]:
                    raise ValueError("unexpected vocab shape: " + key)
                t = data[rows]
            if tuple(t.shape) != shape:
                raise ValueError((key, t.shape, shape))
            return t.float()


class Block(nn.Module):
    def __init__(self, weights, kind, index=0, backend="mobi"):
        super().__init__()
        self.kind, self.backend = kind, backend
        self.fused = True
        self.deep = False
        self.greedy = False
        self.params = nn.ParameterDict()
        self.widths = {}
        v = "vision_model."
        l = "language_model.model."

        def add(name, tensor):
            self.params[name] = nn.Parameter(tensor, requires_grad=False)

        def norm(name, path, dim, bias=True):
            add(name, weights.read(path + ".weight", (dim,)))
            if bias:
                add(name + "_b", weights.read(path + ".bias", (dim,)))

        def linear(name, paths, dim, widths, bias=True):
            self.widths[name] = widths
            for suffix, tag, tail in [(".weight", "", (dim,)), (".bias", "_b", ())][
                : 2 if bias else 1
            ]:
                parts = [
                    weights.read(path + suffix, (width,) + tail)
                    for path, width in zip(paths, widths, strict=True)
                ]
                add(name + tag, torch.cat(parts) if len(parts) > 1 else parts[0])

        if kind == "patch":
            p = v + "embeddings."
            add("conv", weights.read(p + "patch_embedding.weight", (768, 3, 16, 16)))
            add("bias", weights.read(p + "patch_embedding.bias", (768,)))
            add("pos", weights.read(p + "position_embedding.weight", (1024, 768)))
        elif kind == "vision":
            p = v + f"encoder.layers.{index}."
            norm("ln1", p + "layer_norm1", 768)
            norm("ln2", p + "layer_norm2", 768)
            linear(
                "qkv", [p + "self_attn." + a + "_proj" for a in "qkv"], 768, [768] * 3
            )
            linear("out", [p + "self_attn.out_proj"], 768, [768])
            linear("fc1", [p + "mlp.fc1"], 768, [3072])
            linear("fc2", [p + "mlp.fc2"], 3072, [768])
        elif kind == "bridge":
            norm("post", v + "post_layernorm", 768)
            norm("ln", "mlp1.0", 12288)
            linear("fc1", ["mlp1.1"], 12288, [1536])
            linear("fc2", ["mlp1.3"], 1536, [1536])
        elif kind in ("prefill", "decode"):
            p = l + f"layers.{index}."
            norm("ln1", p + "input_layernorm", 1536, False)
            norm("ln2", p + "post_attention_layernorm", 1536, False)
            for a in "qk":
                norm(a, p + "self_attn." + a + "_norm", 128, False)
            linear(
                "qkv",
                [p + "self_attn." + a + "_proj" for a in "qkv"],
                1536,
                [1536, 768, 768],
                False,
            )
            linear("out", [p + "self_attn.o_proj"], 1536, [1536], False)
            linear(
                "gu",
                [p + "mlp." + a + "_proj" for a in ("gate", "up")],
                1536,
                [5120] * 2,
                False,
            )
            linear("down", [p + "mlp.down_proj"], 5120, [1536], False)
        elif kind == "head":
            norm("ln", l + "norm", 1536, False)
            key = "language_model.lm_head.weight"
            if key not in weights.files:
                key = l + "embed_tokens.weight"
            add(
                "head",
                weights.read(
                    key, (18992, 1536), slice(index * 18992, (index + 1) * 18992)
                ),
            )
        else:
            raise ValueError(kind)

    def separate_qkv(self):
        """Move SplitV out of the runtime graph without changing any weights."""
        packed = self.params["qkv"]
        for suffix, weight in zip("qkv", packed.split(self.widths["qkv"]), strict=True):
            self.params["proj_" + suffix] = nn.Parameter(weight.detach().clone(), requires_grad=False)
        del self.params["qkv"]

    def project(self, name, x):
        if name == "qkv" and "proj_q" in self.params:
            return tuple(F.linear(x, self.params["proj_" + key]) for key in "qkv")
        w = self.params[name]
        b = self.params.get(name + "_b", None)
        sizes = self.widths[name]
        if len(sizes) == 1:
            return F.linear(x, w, b)
        if self.fused:
            return F.linear(x, w, b).split(sizes, -1)
        biases = b.split(sizes) if b is not None else [None] * len(sizes)
        return tuple(F.linear(x, a, c) for a, c in zip(w.split(sizes), biases))

    def ln(self, name, x):
        return F.layer_norm(
            x, (x.size(-1),), self.params[name], self.params[name + "_b"], 1e-6
        )

    def rms(self, name, x):
        w = self.params[name]
        if self.backend == "cann":
            return torch.ops.cann_local_lm.rms_norm(x, w, 1e-6)[0]
        if self.backend == "mobi":
            from types import SimpleNamespace

            from static_kv import stable_rms_norm

            return stable_rms_norm(x, SimpleNamespace(weight=w, variance_epsilon=1e-6))
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w

    def rope(self, x, c, s):
        if self.backend == "cann":
            return torch.ops.cann_local_lm.rotary_mul(x, c, s)
        a, b = x.chunk(2, -1)
        return x * c + torch.cat((-b, a), dim=-1) * s

    def attend(self, q, k, v, mask=None):
        if self.deep and self.backend == "cann":
            from cann_local_lm.models.fused_ops.kplm import attention

            return attention(q, k, v, mask)
        if self.deep and self.kind == "vision":
            from kplm_attention import tiled_vision_attention

            return tiled_vision_attention(q, k, v)
        if self.backend == "mobi":
            from static_kv import stable_attention_scores

            scores = stable_attention_scores(q, k, q.shape[-1])
        else:
            scores = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
        if mask is not None:
            scores = scores + mask
        return scores.softmax(-1) @ v

    def forward(self, x, cos=None, sin=None, mask=None, past_k=None, past_v=None):
        p = self.project
        if self.kind == "patch":
            y = F.conv2d(x, self.params["conv"], self.params["bias"], stride=16)
            return y.flatten(2).transpose(1, 2) + self.params["pos"]
        if self.kind == "vision":
            q, k, v = [
                t.reshape(1, 1024, 12, 64).transpose(1, 2)
                for t in p("qkv", self.ln("ln1", x))
            ]
            y = self.attend(q, k, v).transpose(1, 2).reshape(1, 1024, 768)
            x = x + p("out", y)
            return x + p("fc2", F.gelu(p("fc1", self.ln("ln2", x)), approximate="tanh"))
        if self.kind == "bridge":
            y = (
                self.ln("post", x)
                .reshape(8, 4, 8, 3072)
                .transpose(1, 2)
                .reshape(1, 64, 12288)
            )
            return p("fc2", F.gelu(p("fc1", self.ln("ln", y))))
        if self.kind == "head":
            logits = F.linear(self.rms("ln", x), self.params["head"])
            if self.greedy:
                score, local_id = logits.max(dim=2)
                return score, local_id.int()
            return logits
        if self.deep and self.backend == "cann":
            down, residual, k, v = self.decoder_core(
                x, self.rms("ln1", x), cos, sin, mask, past_k, past_v
            )
            return residual + down, k, v
        return self.decoder_core(x, self.rms("ln1", x), cos, sin, mask, past_k, past_v)

    def decoder_core(self, x, normalized, cos, sin, mask, past_k, past_v):
        p = self.project
        n = x.shape[1]
        q, k, v = p("qkv", normalized)
        q = self.rope(self.rms("q", q.reshape(1, n, 12, 128)).transpose(1, 2), cos, sin)
        k = self.rope(self.rms("k", k.reshape(1, n, 6, 128)).transpose(1, 2), cos, sin)
        v = v.reshape(1, n, 6, 128).transpose(1, 2)
        # Pair adjacent query heads sharing a KV head without duplicating KV.
        if self.deep and self.backend == "mobi":
            from kplm_attention import split_cache_attention

            y = split_cache_attention(q, k, v, past_k, past_v, mask)
        else:
            keys = torch.cat((past_k, k), 2)
            values = torch.cat((past_v, v), 2)
            if self.deep:
                y = self.attend(q, keys, values, mask)
            elif self.fused:
                y = self.attend(
                    q.reshape(1, 6, 2 * n, 128), keys, values, mask.repeat(1, 1, 2, 1)
                )
            else:
                y = self.attend(
                    q,
                    keys.repeat_interleave(2, 1),
                    values.repeat_interleave(2, 1),
                    mask,
                )
        out = p("out", y.reshape(1, 12, n, 128).transpose(1, 2).reshape(1, n, 1536))
        if self.deep and self.backend == "cann":
            normed, _, residual = torch.ops.cann_local_lm.kplm_add_rms_norm(
                out, x, self.params["ln2"]
            )
            packed = F.linear(normed, self.params["gu"])
            return (
                p("down", torch.ops.cann_local_lm.kplm_swiglu(packed)),
                residual,
                k,
                v,
            )
        x = x + out
        gate, up = p("gu", self.rms("ln2", x))
        return x + p("down", F.silu(gate) * up), k, v


def merge_greedy_shards(candidates):
    """In vocab order, eight (score, local ID) scalars, no sampling/logit processors."""
    import math

    if len(candidates) != 8:
        raise ValueError("KPLM requires eight vocabulary shards")
    best = -math.inf
    token = None
    for shard, (score, local_id) in enumerate(candidates):
        score = float(score)
        if (
            not math.isfinite(score)
            or not 0 <= local_id < 18992
            or int(local_id) != local_id
        ):
            raise ValueError("invalid greedy candidate")
        if score > best:
            token = shard * 18992 + int(local_id)
            best = score
    return token
