"""Tiny video decoders (madebyollin/taehv) for the draft recipes.

`TaeVae` stands in for a diffusers video VAE inside a pipeline: it keeps the
real VAE's config (latent mean / std, scale factors) so the pipeline's own
de-normalisation runs unchanged, and its `decode` returns what a diffusers
VAE returns, `[B, 3, T, H, W]` in [-1, 1]. TAEHV decodes the VAE's raw latent
space, which is what a diffusers pipeline hands `vae.decode` after
de-normalising.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from .third_party.taehv import TAEHV, MemBlock, TPool
from .third_party import taehv as _taehv

_MEM = tuple(c for c in (MemBlock, getattr(_taehv, "SuperMemBlock", None), getattr(_taehv, "WideMemBlock", None)) if c is not None)

# Studio file -> raw GitHub URL at the commit fastvideo-rs pins (weights-manifest.tsv), with its SHA-256.
TAE_FILES = {
    "taew2_1": ("https://raw.githubusercontent.com/madebyollin/taehv/e589fddc076e77f5ba8cd6baabe4ba3260b261cd/safetensors/taew2_1.safetensors", "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f"),
    "taew2_2": ("https://raw.githubusercontent.com/madebyollin/taehv/e589fddc076e77f5ba8cd6baabe4ba3260b261cd/safetensors/taew2_2.safetensors", "b84609b2a133d48434bd9636bfcb44bf05168dc436e2d3cecf26256faa1f5325"),
    "taeh3": ("https://raw.githubusercontent.com/madebyollin/taehv/e589fddc076e77f5ba8cd6baabe4ba3260b261cd/safetensors/taeh3.safetensors", "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"),
    "taeltx2_3_wide": ("https://raw.githubusercontent.com/madebyollin/taehv/32ac0146b11007cda5a57b60a3b35653361fb8a4/safetensors/taeltx2_3_wide.safetensors", "0a69291425015e8eb4309028e7de1d17d2a11f58ba88e0120453bc36f352e082"),
}


def tae_source(name: str) -> dict:
    url, sha = TAE_FILES[name]
    return {"url": url, "sha256": sha}


def apply_chunked(model: torch.nn.Sequential, x: torch.Tensor, chunk: int) -> torch.Tensor:
    """taehv's time-parallel pass, `chunk` input frames at a time: each memory
    block's last input frame is carried into the next chunk, so the output is
    the one-shot parallel pass's exactly, with activations bounded by the chunk
    (the whole clip at once ran a v6e chip out of HBM at 832×480×81). Decoders
    only (no TPool)."""
    n, t = x.shape[:2]
    mem: dict[int, torch.Tensor] = {}
    outs = []
    for s in range(0, t, chunk):
        xc = x[:, s:s + chunk]
        h = xc.reshape(n * xc.shape[1], *xc.shape[2:])
        for i, b in enumerate(model):
            if isinstance(b, TPool):
                raise ValueError("apply_chunked takes decoders only")
            if isinstance(b, _MEM):
                hv = h.view(n, h.shape[0] // n, *h.shape[1:])
                prev = mem.get(i)
                if prev is None:
                    prev = torch.zeros_like(hv[:, :1])
                m = torch.cat([prev, hv[:, :-1]], 1).reshape(h.shape)
                mem[i] = hv[:, -1:]
                h = b(h, m)
            else:
                h = b(h)
        outs.append(h.view(n, h.shape[0] // n, *h.shape[1:]))
    return torch.cat(outs, 1)


def decode_video(tae: TAEHV, x: torch.Tensor, chunk: int | None = None) -> torch.Tensor:
    """`TAEHV.decode_video(x, parallel=True)` in time chunks (`FVTPU_TAE_CHUNK`
    latent frames, default 4): NTCHW latents -> NTCHW frames in [0, 1]."""
    import os

    import torch.nn.functional as F

    chunk = chunk or int(os.environ.get("FVTPU_TAE_CHUNK", "4"))
    y = apply_chunked(tae.decoder, x, chunk)
    if "taeh3" in tae.arch_name:  # taehv.py _decode_h3_video
        cf = 5 * tae.t_upscale
        y = F.pad(y, (0, 0, 0, 0, 0, 0, 0, -y.shape[1] % cf))
        y = y.unflatten(1, (-1, cf))[:, :, tae.frames_to_trim:].flatten(1, 2)
        return tae.postprocess_output_frames(y[:, :-3 * tae.t_upscale])
    if "taecvx" in tae.arch_name:
        raise ValueError("taecvx is not used here")
    return tae.postprocess_output_frames(y)[:, tae.frames_to_trim:]


def load_tae(path: str | Path | None, arch: str, dev: torch.device, dtype: torch.dtype) -> TAEHV:
    """`path=None` builds the architecture with random weights (tests)."""
    tae = TAEHV(checkpoint_path=str(path) if path else None, arch_name=arch)
    return tae.to(dev, dtype).eval().requires_grad_(False)


class TaeVae(torch.nn.Module):
    """A diffusers-VAE-shaped wrapper around TAEHV (decode only)."""

    def __init__(self, tae: TAEHV, real_config):
        super().__init__()
        self.tae = tae
        self.config = real_config
        for k in ("temperal_downsample", "scale_factor_temporal", "scale_factor_spatial"):
            if hasattr(real_config, k):
                setattr(self, k, getattr(real_config, k))

    @property
    def dtype(self) -> torch.dtype:
        return next(self.tae.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.tae.parameters()).device

    def enable_tiling(self, *a, **k) -> None:  # pipelines call these on their VAE
        pass

    def enable_slicing(self, *a, **k) -> None:
        pass

    @torch.no_grad()
    def decode(self, z: torch.Tensor, return_dict: bool = True, **_):
        # [B, C, T, H, W] -> TAEHV's NTCHW, frames in [0, 1] -> [-1, 1] NCTHW.
        frames = decode_video(self.tae, z.to(self.dtype).transpose(1, 2))
        out = (frames.transpose(1, 2) * 2.0 - 1.0).to(z.dtype)
        return SimpleNamespace(sample=out) if return_dict else (out,)
