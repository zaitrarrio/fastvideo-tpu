"""Release checkpoints (original Wan names, `.pt` / safetensors) to diffusers'
`WanTransformer3DModel`, and LoRA merges.

Rules (longlive-rs `scripts/convert_self_forcing.py` / `convert_longlive.py`,
which ran on the real weights):
- pick the state dict: `generator` before `generator_ema` for LongLive
  (`use_ema: false` in every LongLive config); `generator_ema` first for
  Self-Forcing and History Forcing;
- strip wrapper prefixes, then rename original Wan keys to diffusers keys
  (substring replacements, in order; norm2 / norm3 swap);
- load strictly: a missing or unexpected key is an error, never a default;
- a LoRA merges in f32 as `W += w · (alpha / rank) · B @ A` and the result is
  cast back; an adapter module with no base linear is an error.

`.pt` files load with `torch.load(weights_only=True)`: no code runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger("fvtpu.convert")

RENAMES = [
    ("time_embedding.0", "condition_embedder.time_embedder.linear_1"),
    ("time_embedding.2", "condition_embedder.time_embedder.linear_2"),
    ("text_embedding.0", "condition_embedder.text_embedder.linear_1"),
    ("text_embedding.2", "condition_embedder.text_embedder.linear_2"),
    ("time_projection.1", "condition_embedder.time_proj"),
    ("head.modulation", "scale_shift_table"),
    ("head.head", "proj_out"),
    ("modulation", "scale_shift_table"),
    ("ffn.0", "ffn.net.0.proj"),
    ("ffn.2", "ffn.net.2"),
    ("norm2", "norm__placeholder"),
    ("norm3", "norm2"),
    ("norm__placeholder", "norm3"),
    ("self_attn.q", "attn1.to_q"),
    ("self_attn.k", "attn1.to_k"),
    ("self_attn.v", "attn1.to_v"),
    ("self_attn.o", "attn1.to_out.0"),
    ("self_attn.norm_q", "attn1.norm_q"),
    ("self_attn.norm_k", "attn1.norm_k"),
    ("cross_attn.q", "attn2.to_q"),
    ("cross_attn.k", "attn2.to_k"),
    ("cross_attn.v", "attn2.to_v"),
    ("cross_attn.o", "attn2.to_out.0"),
    ("cross_attn.norm_q", "attn2.norm_q"),
    ("cross_attn.norm_k", "attn2.norm_k"),
]
PREFIXES = ["base_model.model.", "model._fsdp_wrapped_module.", "generator.model.", "generator.", "_fsdp_wrapped_module.",
            "_orig_mod.", "module.", "diffusion_model.", "model.", "dit."]
PREFER_LONGLIVE = ("generator", "generator_ema", "generator_lora", "model", "state_dict")
PREFER_EMA = ("generator_ema", "generator", "model", "state_dict")


def strip_prefix(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if key.startswith(p):
                key = key[len(p):]
                changed = True
                break
    return key


def rename(key: str, original: bool = True) -> str:
    """Original Wan key -> diffusers key; `original=False` only strips prefixes."""
    key = strip_prefix(key).replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")
    if original:
        for a, b in RENAMES:
            key = key.replace(a, b)
    return key


def is_original(sd: dict) -> bool:
    """Original Wan names (`self_attn.`, `ffn.0`) rather than diffusers' (`attn1.`)."""
    return any(".self_attn." in k or ".cross_attn." in k or "time_embedding." in k for k in sd)


def load_state(path: str | Path, prefer: tuple[str, ...] = PREFER_LONGLIVE) -> dict[str, torch.Tensor]:
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(obj, dict) and not any(isinstance(v, torch.Tensor) for v in obj.values()):
        for k in prefer:
            if k in obj and isinstance(obj[k], dict):
                log.info("%s: using %s", path.name, k)
                return obj[k]
        raise KeyError(f"{path}: none of {prefer} in {list(obj)[:8]}")
    return obj


def to_diffusers(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    original = is_original(sd)
    for k, v in sd.items():
        nk = rename(k, original)
        if nk in out:
            raise KeyError(f"two keys map to {nk}")
        out[nk] = v
    return out


def lora_pairs(sd: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{diffusers module: (A [r, in], B [out, r])} from PEFT or bare LoRA keys."""
    sd = to_diffusers(sd)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        for tag in ("lora_A", "lora_B", "lora_down", "lora_up"):
            if f".{tag}." in k:
                mod = k.split(f".{tag}.")[0]
                pairs.setdefault(mod, {})["A" if tag in ("lora_A", "lora_down") else "B"] = v
    return {m: (p["A"], p["B"]) for m, p in pairs.items() if "A" in p and "B" in p}


def merge_lora(model: torch.nn.Module, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], weight: float = 1.0, alpha: float | None = None) -> int:
    """W += weight · (alpha / rank) · B @ A in f32; returns the modules merged."""
    mods = dict(model.named_modules())
    for name, (a, b) in pairs.items():
        lin = mods.get(name)
        if lin is None or not hasattr(lin, "weight"):
            raise KeyError(f"adapter module {name} has no base linear")
        rank = a.shape[0]
        scale = weight * ((alpha if alpha is not None else rank) / rank)
        with torch.no_grad():
            w = lin.weight.data
            delta = (b.float() @ a.float()) * scale
            if delta.shape != w.shape:
                raise ValueError(f"{name}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}")
            lin.weight.data = (w.float() + delta.to(w.device)).to(w.dtype)
    return len(pairs)


def merge_lora_state(model: torch.nn.Module, sd: dict[str, torch.Tensor], weight: float = 1.0, alpha: float | None = None) -> int:
    """A whole adapter file into `model` (original Wan or diffusers names, PEFT,
    bare or LightX2V keys): low-rank pairs (a per-module `.alpha` tensor wins
    over `alpha`), then `.diff` / `.diff_b` full deltas, all × `weight`.
    A key of any other kind is an error. Returns the tensors applied."""
    d = to_diffusers(sd)
    pairs = lora_pairs(sd)
    alphas = {k[: -len(".alpha")]: float(v.float().reshape(-1)[0]) for k, v in d.items() if k.endswith(".alpha")}
    n = 0
    for mod, ab in pairs.items():
        n += merge_lora(model, {mod: ab}, weight, alphas.get(mod, alpha))
    mods = dict(model.named_modules())
    for k, v in d.items():
        if any(f".{t}." in k for t in ("lora_A", "lora_B", "lora_down", "lora_up")) or k.endswith(".alpha"):
            continue
        if k.endswith(".diff") or k.endswith(".diff_b"):
            mod, attr = (k[: -len(".diff")], "weight") if k.endswith(".diff") else (k[: -len(".diff_b")], "bias")
            m = mods.get(mod)
            p = getattr(m, attr, None) if m is not None else None
            if p is None or p.shape != v.shape:
                raise KeyError(f"adapter delta {k} has no matching {attr}")
            with torch.no_grad():
                p.data = (p.data.float() + weight * v.float().to(p.device)).to(p.dtype)
            n += 1
            continue
        raise KeyError(f"adapter key {k} is neither a LoRA pair, an alpha nor a delta")
    return n


def lora_alpha(path: Path) -> float | None:
    """alpha from a PEFT adapter_config.json next to the file, or safetensors metadata."""
    cfg = path.parent / "adapter_config.json"
    if cfg.is_file():
        c = json.loads(cfg.read_text())
        return float(c.get("lora_alpha", c.get("r")))
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), "pt") as f:
            meta = f.metadata() or {}
        for k in ("lora_alpha", "alpha", "ss_network_alpha"):
            if k in meta:
                return float(meta[k])
    return None


def empty_params():
    """Parameters on `meta` (filled by `load_state_dict(assign=True)`), buffers
    real: a model's computed, non-persistent buffers (Wan / H3 RoPE tables) are
    not in any checkpoint, and under `torch.device("meta")` they stayed meta."""
    from accelerate import init_empty_weights

    return init_empty_weights(include_buffers=False)


def assert_materialized(model: torch.nn.Module) -> torch.nn.Module:
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"tensors left on meta after loading: {left[:6]}")
    return model


def build_transformer(config_dir: str | Path, state: dict[str, torch.Tensor], dtype: torch.dtype, loras: list[tuple[dict, float, float | None]] = ()):
    """A `WanTransformer3DModel` from the base repo's `transformer/config.json`
    and a converted state, LoRAs merged after loading (in f32 when the state is f32)."""
    from diffusers import WanTransformer3DModel

    cfg = WanTransformer3DModel.load_config(str(config_dir))
    with empty_params():
        model = WanTransformer3DModel.from_config(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise KeyError(f"checkpoint does not match the architecture: missing {missing[:6]}, unexpected {unexpected[:6]}")
    assert_materialized(model)
    model = model.float() if loras else model
    for sd, w, alpha in loras:
        merge_lora(model, lora_pairs(sd), w, alpha)
    # Keep diffusers' f32 modules in f32, everything else in `dtype`.
    keep = getattr(model, "_keep_in_fp32_modules", None) or []
    for name, p in model.named_parameters():
        p.data = p.data.float() if any(k in name.split(".") for k in keep) else p.data.to(dtype)
    return model.eval().requires_grad_(False)


def cached(key_parts: list[str], build, dtype: torch.dtype):
    """Build once, then reload from `$FVTPU_CONVERT_CACHE/<hash>.safetensors`."""
    from safetensors.torch import load_file, save_file

    root = Path(os.environ.get("FVTPU_CONVERT_CACHE", Path.home() / ".cache" / "fvtpu" / "converted"))
    root.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256("\n".join(key_parts + [str(dtype)]).encode()).hexdigest()[:20]
    f = root / f"{h}.safetensors"
    if f.is_file():
        return load_file(str(f))
    sd = build()
    tmp = f.with_suffix(".part")
    save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp))
    tmp.rename(f)
    return sd
