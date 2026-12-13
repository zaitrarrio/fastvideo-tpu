"""Attention on TPU.

TorchTPU's own `F.scaled_dot_product_attention` is the default: on a v6e chip
it beat the splash kernel below at every studio-sized shape (FastWan 1.3B at
832×480×81: 0.95 s a step against 1.47 s; docs/runs/2026-12-13-v6e1-round1
and -round2). `FVTPU_SPLASH=1` turns splash on.

diffusers routes every attention call through `dispatch_attention_fn` and its
backend registry. With `FVTPU_SPLASH=1`, `install()` wraps the `native` backend (the default,
`F.scaled_dot_product_attention`) so that on a TPU tensor the call goes to
TorchTPU's Pallas splash attention (`torch.tpu.ops.splash_sdpa`), which needs
the query / key lengths in multiples of 128: shorter or ragged sequences are
padded and masked out with `segment_ids` (padding gets its own segment).
Anything splash cannot take (an explicit attention mask, dropout, a CPU
tensor) falls through to the original backend unchanged.

The GPU engines' sparse and low-precision attention (VSA, Sol, INT8 Q·Kᵀ,
FP8 P·V) have no TPU counterpart here: every model runs dense bf16 attention.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import torch.nn.functional as F

log = logging.getLogger("fvtpu.attention")

_BLOCK = 128
_installed = False


def _splash():
    return torch.tpu.ops.splash_sdpa  # type: ignore[attr-defined]


def _pad_to(x: torch.Tensor, n: int, dim: int) -> torch.Tensor:
    pad = n - x.shape[dim]
    if pad == 0:
        return x
    shape = list(x.shape)
    shape[dim] = pad
    return torch.cat([x, x.new_zeros(shape)], dim=dim)


def splash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None, is_causal: bool = False) -> torch.Tensor:
    """`(B, H, L, D)` self-attention through splash, padding L to a multiple of 128.

    Padded rows get segment id 1 and real ones 0: a query attends only keys of
    its own segment, so no real query sees padding; padded query rows are
    dropped from the output. Query and key lengths must match (splash takes
    one sequence length); cross-attention goes to SDPA, see `sdpa`."""
    lq, lk = q.shape[2], k.shape[2]
    if lq != lk:
        raise ValueError(f"splash attention needs equal query / key lengths, got {lq} and {lk}")
    n = -(-lq // _BLOCK) * _BLOCK
    if n == lq:
        return _splash()(q, k, v, scale=scale, is_causal=is_causal)
    qp, kp, vp = _pad_to(q, n, 2), _pad_to(k, n, 2), _pad_to(v, n, 2)
    seg = torch.ones(q.shape[0], n, dtype=torch.int32, device=q.device)
    seg[:, :lq] = 0
    out = _splash()(qp, kp, vp, scale=scale, is_causal=is_causal, segment_ids=seg)
    return out[:, :, :lq]


def install() -> None:
    """Route diffusers' native attention to splash on TPU tensors. Idempotent."""
    global _installed
    if _installed or os.environ.get("FVTPU_SPLASH", "0") != "1":
        return
    from diffusers.models import attention_dispatch as ad

    reg = ad._AttentionBackendRegistry  # noqa: SLF001 - the registry is diffusers' extension point
    name = ad.AttentionBackendName.NATIVE
    native = reg._backends[name]  # noqa: SLF001

    @functools.wraps(native)
    def tpu_native(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, return_lse=False, _parallel_config=None, **kw):
        if query.device.type == "tpu" and attn_mask is None and dropout_p == 0.0 and not return_lse and _parallel_config is None and not enable_gqa:
            # diffusers' native layout is (B, L, H, D); splash wants (B, H, L, D).
            q, k, v = (t.transpose(1, 2) for t in (query, key, value))
            if q.shape[2] == k.shape[2]:
                return splash_attention(q, k, v, scale=scale, is_causal=is_causal).transpose(1, 2)
        return native(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, return_lse=return_lse, _parallel_config=_parallel_config, **kw)

    reg._backends[name] = tpu_native  # noqa: SLF001
    _installed = True
    log.info("diffusers native attention -> splash on TPU tensors")


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """`(B, H, L, D)` attention for this package's own modules (the causal
    rollout): splash on TPU, PyTorch's SDPA elsewhere."""
    if q.device.type == "tpu" and q.shape[2] == k.shape[2] and os.environ.get("FVTPU_SPLASH", "0") == "1":
        return splash_attention(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)
