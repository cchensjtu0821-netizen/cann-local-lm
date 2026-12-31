"""Opt-in decoder fusions. Import after the base cann_local_lm ops."""

import torch
from torch.nn import functional as F

from ._library import NPU_LIB, register_cpu_impl

NPU_LIB.define("kplm_swiglu(Tensor x) -> Tensor")
NPU_LIB.define(
    "kplm_add_rms_norm(Tensor x, Tensor residual, Tensor gamma) -> (Tensor, Tensor, Tensor)"
)


@torch.library.register_fake("cann_local_lm::kplm_swiglu")
def _swiglu_meta(x):
    torch._check(x.shape[-1] % 2 == 0)
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


@register_cpu_impl("cann_local_lm::kplm_swiglu")
def _swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


@torch.library.register_fake("cann_local_lm::kplm_add_rms_norm")
def _add_norm_meta(x, residual, gamma):
    return (
        torch.empty_like(x),
        x.new_empty((*x.shape[:-1], 1), dtype=torch.float32),
        torch.empty_like(residual),
    )


@register_cpu_impl("cann_local_lm::kplm_add_rms_norm")
def _add_norm(x, residual, gamma):
    total = x + residual
    y, rstd = torch.ops.cann_local_lm.rms_norm(total, gamma, 1e-6)
    return y, rstd, total


def register_kplm_converters():
    """Call inside lite_export_context after registering the built-in converters."""
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph import ge_apis as ge

    @register_fx_node_ge_converter(torch.ops.cann_local_lm.kplm_swiglu.default)
    def convert_swiglu(x, *, meta_outputs=None):
        return ge.SwiGlu(x, dim=-1)

    @register_fx_node_ge_converter(torch.ops.cann_local_lm.kplm_add_rms_norm.default)
    def convert_add_norm(x, residual, gamma, *, meta_outputs=None):
        return ge.AddRmsNorm(x, residual, gamma, epsilon=1e-6)


def attention(q, k, v, mask=None):
    """Dense vision or GQA. KPLM uses a hard mask (0 or -10000), never an ALiBi bias."""
    return torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        input_layout="BNSD",
        num_query_heads=q.size(1),
        num_key_value_heads=k.size(1),
        softmax_scale=q.size(-1) ** -0.5,
        atten_mask=mask if mask is None or mask.dtype == torch.bool else mask < 0,
        sparse_mode=0,
    )[0]
