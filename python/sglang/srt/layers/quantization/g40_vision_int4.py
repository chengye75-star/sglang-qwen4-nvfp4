"""G40 local patch: weight-only int4 (group-16 + e4m3 block scale + row fp32 global scale)
for the Qwen4 vision tower.

Scheme (4.5 bit/weight + one fp32 scale per output row, same memory as int4 g32/fp16):
  raw block scale (per 16 weights, per row) = amax / 7
  row global scale g = max(raw block scale) / 448  (fp32)
  stored block scale = e4m3_round(raw_block_scale / g)  (float8_e4m3fn, 1 byte)
  q = round(w / (stored_scale * g)) in [-8, 7], packed 2 nibbles per uint8
Forward dequantizes one linear's weight to bf16 and calls F.linear (activations stay bf16).
Measured weight SQNR on G40 visual tensors: ~20.6 dB (vs 19.3 dB for int4 g32/fp16).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import LinearMethodBase

logger = logging.getLogger(__name__)

GROUP_SIZE = 16
E4M3_MAX = 448.0
E4M3_MIN = 2.0**-9
_Q4_PACKED_ATTR = "_g40_q4_weight"
_Q4_SCALE_ATTR = "_g40_q4_scale"
_Q4_GSCALE_ATTR = "_g40_q4_gscale"


class G40VisionInt4LinearMethod(LinearMethodBase):
    """Weight-only int4 group-16 + e4m3 block scale pseudo-linear method."""

    def create_weights(self, *args, **kwargs):  # pragma: no cover - unused
        raise NotImplementedError

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        packed = getattr(layer, _Q4_PACKED_ATTR)
        scale = getattr(layer, _Q4_SCALE_ATTR).to(torch.float32)
        gscale = getattr(layer, _Q4_GSCALE_ATTR)
        in_features = layer._g40_in_features
        out_features = packed.shape[0]
        lo = (packed & 0x0F).to(torch.int8)
        hi = (packed >> 4).to(torch.int8)
        lo = (lo << 4) >> 4
        hi = (hi << 4) >> 4
        q = torch.stack((lo, hi), dim=-1).view(out_features, -1).to(torch.bfloat16)
        q = q.view(out_features, -1, GROUP_SIZE)
        sc = scale * gscale  # (out, ngroups)
        w = (q * sc.unsqueeze(-1)).view(out_features, -1)
        w = w[:, :in_features].to(dtype=x.dtype)
        if bias is not None:
            bias = bias.to(dtype=x.dtype)
        return F.linear(x, w, bias)


def _quantize_weight(w: torch.Tensor):
    data = w.detach().float()
    out_f, in_f = data.shape
    pad = (-in_f) % GROUP_SIZE
    if pad:
        data = F.pad(data, (0, pad))
    in_pad = in_f + pad
    groups = data.view(out_f, in_pad // GROUP_SIZE, GROUP_SIZE)
    raw_scale = (groups.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
    gscale = (raw_scale.amax(dim=-1, keepdim=True) / E4M3_MAX).clamp_min(1e-12)
    s_norm = (raw_scale / gscale).clamp(E4M3_MIN, E4M3_MAX)
    s_q = s_norm.to(torch.float8_e4m3fn)
    sc = s_q.to(torch.float32) * gscale
    q = torch.round(groups / sc.unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
    q_flat = q.view(out_f, in_pad)
    lo = q_flat[:, 0::2].to(torch.uint8)
    hi = q_flat[:, 1::2].to(torch.uint8)
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)
    return (
        packed.contiguous(),
        s_q.contiguous(),
        gscale.to(torch.float32).contiguous(),
        in_f,
    )


def quantize_vision_module(vision: torch.nn.Module) -> int:
    """Quantize every plain LinearBase in ``vision`` to weight-only int4 g16/e4m3."""
    n = 0
    for name, module in list(vision.named_modules()):
        if not isinstance(module, LinearBase):
            continue
        if hasattr(module, _Q4_PACKED_ATTR):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(weight, Parameter) or weight.ndim != 2:
            continue
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            continue
        packed, scale, gscale, in_f = _quantize_weight(weight.data)
        dev = weight.device
        del module._parameters["weight"]
        module.register_buffer(_Q4_PACKED_ATTR, packed.to(dev), persistent=False)
        module.register_buffer(_Q4_SCALE_ATTR, scale.to(dev), persistent=False)
        module.register_buffer(_Q4_GSCALE_ATTR, gscale.to(dev), persistent=False)
        module._g40_in_features = in_f
        module.quant_method = G40VisionInt4LinearMethod()
        n += 1
    return n
