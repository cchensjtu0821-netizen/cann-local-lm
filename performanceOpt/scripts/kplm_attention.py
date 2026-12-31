"""Static ONNX graph rewrites for batch-one KPLM, using only standard ops."""

import torch
from static_kv import stable_attention_scores


def split_cache_attention(q, k, v, past_k, past_v, mask):
    """Keep cache and delta separate. Normalize scores jointly, including empty history."""
    _, heads, n, d = k.shape
    # Two adjacent queries share each KV head. Scale Q once; never rewrite past K/V.
    q = q.reshape(1, heads, 2 * n, d) * (d**-0.5)
    old = q @ past_k.transpose(-2, -1)
    new = q @ k.transpose(-2, -1)
    logits = torch.cat((old, new), dim=-1)
    # Decode's single query mask broadcasts directly across the head pair.
    logits = logits + (mask if n == 1 else torch.cat((mask, mask), dim=2))
    probs = logits.softmax(-1)
    left, right = probs.split([past_k.size(2), n], dim=-1)
    return (left @ past_v + right @ v).reshape(1, 2 * heads, n, d)


def tiled_vision_attention(q, k, v, tile=128):
    """Tile queries only. Each softmax still covers every key of the image."""
    return torch.cat(
        [
            stable_attention_scores(chunk, k, q.size(-1)).softmax(-1) @ v
            for chunk in q.split(tile, dim=2)
        ],
        dim=2,
    )
