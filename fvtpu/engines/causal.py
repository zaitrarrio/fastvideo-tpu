"""Causal Wan rollouts: Self-Forcing, History Forcing, LongLive 1.0 / 2.0 and
SF-Wan, block by block over a K/V cache (`fvtpu.causal`).

The DiT is diffusers' `WanTransformer3DModel`, loaded from a Diffusers tree
(SF-Wan) or converted from the release checkpoint (`fvtpu.convert`: original
Wan names, LoRA merged in f32, cached as safetensors). UMT5, the tokenizer and
the VAE come from the base Wan repo through `WanPipeline`.

Recipe (`tpu` in the catalog):
    kind: "causal"
    preset: "self_forcing" | "longlive" | "longlive_infinity" | "longlive2"
          | "history_forcing_plain" | "history_forcing_memrope" | "sfwan_clip"
    base: {repo, revision}                          Wan Diffusers tree (config, UMT5, VAE)
    transformer: {"type": "diffusers", repo, revision}
               | {"type": "release", repo, revision, file, prefer: "longlive" | "ema"}
    lora?: {repo, revision, file, alpha?}            merged ×1.0 (LongLive 1.0)
    decoder: "vae" | "taew2_1" | "taew2_2"           default for knob tpu.decoder

Shots (`job.shots`, each {prompt, seconds?}) follow longlive-rs `script.rs`:
sized shots take max(1, round(s·fps / (4·block_frames))) blocks, unsized ones
share the rest (the first take the remainder), a long script is truncated and
a short one extends its last shot. LongLive 2.0 cuts (SCENE_CUT_PREFIX on the
shot's first block, shot sink pinned, RoPE offset φ); LongLive 1.0 switches
with a K/V recache; the others switch the prompt alone.
"""

from __future__ import annotations

import logging
import time

import torch

from .. import attention, causal, convert, runtime, weights
from ..catalog import Job, JobError
from ..media import Clip, to_uint8_frames
from .base import Engine, Progress, Result, register

log = logging.getLogger("fvtpu.causal")

PRESETS = {
    "self_forcing": causal.CausalConfig.self_forcing,
    "longlive": causal.CausalConfig.longlive,
    "longlive_infinity": causal.CausalConfig.longlive_infinity,
    "longlive2": causal.CausalConfig.longlive2,
    "history_forcing_plain": causal.CausalConfig.history_forcing_plain,
    "history_forcing_memrope": causal.CausalConfig.history_forcing_memrope,
    "sfwan_clip": causal.CausalConfig.sfwan_clip,
}


def latent_frames(frames: int) -> int:
    """Pixel frames = 4·n − 3 (the Wan VAE's first frame, and TAEHV's three trimmed frames)."""
    return (frames + 3) // 4


def shot_plan(shots: list[dict], n_blocks: int, fps: float, block_frames: int) -> list[int]:
    """Shot index of every block (longlive-rs `_apply_shot_durations`)."""
    if not shots:
        return [0] * n_blocks
    sized = []
    for s in shots:
        sec = s.get("seconds")
        sized.append(None if sec is None else (0 if float(sec) == 0 else max(1, round(float(sec) * fps / (4 * block_frames)))))
    used = sum(b for b in sized if b is not None)
    unsized = [i for i, b in enumerate(sized) if b is None]
    rest = max(0, n_blocks - used)
    if unsized:
        q, r = divmod(rest, len(unsized))
        for k, i in enumerate(unsized):
            sized[i] = q + (1 if k < r else 0)
    plan: list[int] = []
    for i, b in enumerate(sized):
        plan += [i] * b
    if len(plan) < n_blocks:
        last = max((i for i, b in enumerate(sized) if b), default=len(shots) - 1)
        plan += [last] * (n_blocks - len(plan))
    return plan[:n_blocks]


@register
class CausalEngine(Engine):
    kind = "causal"

    def __init__(self, model, dev=None, dtype=None, pipe=None):
        super().__init__(model, dev, dtype)
        self.pipe = pipe  # a WanPipeline (tests pass a tiny one)
        self.tae = {}

    # -- loading -----------------------------------------------------------

    def _transformer(self, progress: Progress):
        r = self.recipe
        t = r["transformer"]
        base = weights.resolve(r["base"])
        from diffusers import WanTransformer3DModel

        if t["type"] == "diffusers":
            root = weights.resolve(t)
            return WanTransformer3DModel.from_pretrained(str(root), subfolder=t.get("subfolder", "transformer"), torch_dtype=self.dtype)
        progress.set("staging", detail="converting the release checkpoint")
        root = weights.resolve(t)
        ckpt = root / t["file"]
        prefer = convert.PREFER_EMA if t.get("prefer") == "ema" else convert.PREFER_LONGLIVE
        lora = r.get("lora")
        lora_path = None
        if lora:
            lr = weights.resolve(lora)
            lora_path = lr / lora["file"]

        def build():
            state = convert.to_diffusers(convert.load_state(ckpt, prefer))
            loras = []
            if lora_path is not None:
                loras.append((convert.load_state(lora_path, convert.PREFER_LONGLIVE), 1.0, lora.get("alpha")))
            model = convert.build_transformer(base / "transformer", state, self.dtype, loras)
            return model.state_dict()

        key = [str(ckpt), str(lora_path), str(t.get("revision")), str(lora and lora.get("revision"))]
        state = convert.cached(key, build, self.dtype)
        return convert.build_transformer(base / "transformer", state, self.dtype)

    def load(self, progress: Progress) -> None:
        attention.install()
        if self.pipe is None:
            from diffusers import WanPipeline

            tr = self._transformer(progress)
            progress.set("loading", detail="UMT5 and the VAE")
            self.pipe = WanPipeline.from_pretrained(str(weights.resolve(self.recipe["base"])), transformer=tr, torch_dtype=self.dtype)
        p = self.pipe
        causal.keep_host_rope(p.transformer)  # the f64 RoPE stays on the host; tables are built there
        p.text_encoder.to(runtime.text_device(self.dev))
        p.vae.to(self.dev)
        runtime.vae_tiling(p.vae, self.dev)
        runtime.place(p.transformer, self.dev)
        self.loaded = True

    def unload(self) -> None:
        self.pipe = None
        self.tae.clear()
        super().unload()

    # -- pieces --------------------------------------------------------------

    def _config(self, job: Job) -> causal.CausalConfig:
        cfg = PRESETS[self.recipe["preset"]]()
        cap = job.options.get("fw.cache_frames")
        sink = job.options.get("fw.sink_frames")
        if cap:
            cfg.cap_frames = int(cap)
        if sink is not None and sink != "":
            cfg.sink_frames = int(sink)
        return cfg

    def _encode(self, text: str) -> torch.Tensor:
        pe, _ = self.pipe.encode_prompt(text, do_classifier_free_guidance=False, num_videos_per_prompt=1, max_sequence_length=512, device=runtime.text_device(self.dev), dtype=self.dtype)
        pe = pe.to(self.dev)
        return pe

    def _decoder(self, job: Job):
        name = job.options.get("tpu.decoder") or self.recipe.get("decoder", "vae")
        if name == "vae":
            return self.pipe.vae
        if name not in self.tae:
            from ..tae import TaeVae, load_tae, tae_source

            path = None if self.recipe.get("synthetic") else weights.resolve(tae_source(name))
            self.tae[name] = TaeVae(load_tae(path, name, self.dev, self.dtype), self.pipe.vae.config)
        return self.tae[name]

    # -- jobs --------------------------------------------------------------

    def generate(self, job: Job, progress: Progress) -> Result:
        p = self.pipe
        cfg = self._config(job)
        timer = runtime.Timer(self.dev)
        nlat = latent_frames(job.frames)
        if nlat % cfg.block_frames:
            raise JobError(f"{job.frames} frames is not a whole number of {cfg.block_frames}-frame blocks", where="engine")
        n_blocks = nlat // cfg.block_frames
        shots = list(job.shots) or [{"prompt": job.prompt}]
        for s in shots:
            if not str(s.get("prompt", "")).strip():
                raise JobError("every shot needs a prompt", where="engine")
        plan = shot_plan(shots, n_blocks, job.model.fps, cfg.block_frames)

        progress.set("encoding")
        enc_plain, enc_cut = {}, {}
        with timer.span("encode_s"):
            for i in sorted(set(plan)):
                enc_plain[i] = self._encode(shots[i]["prompt"])
                if cfg.v2 and i != plan[0]:
                    enc_cut[i] = self._encode(causal.SCENE_CUT_PREFIX + shots[i]["prompt"])

        vs = p.vae_scale_factor_spatial
        lh, lw = job.height // vs, job.width // vs
        gen = runtime.generator(job.seed)
        roll = causal.CausalRollout(p.transformer, cfg, (lh, lw), gen, static=runtime.is_tpu(self.dev), device=self.dev, kv_dtype=self.dtype)
        roll.latent_dtype = torch.float32

        out = []
        state = {"t": time.perf_counter()}
        progress.set("denoising", step=0, total_steps=n_blocks, total_frames=job.frames)
        with timer.span("denoise_s"), torch.no_grad():
            prev = None
            for b, shot in enumerate(plan):
                cut = False
                enc = enc_plain[shot]
                if prev is not None and shot != prev:
                    if cfg.v2:
                        cut, enc = True, enc_cut[shot]
                    elif cfg.switch_recache:
                        roll.switch_prompt(enc)
                x = roll.next_block(enc, scene_cut=cut)
                out.append(x.float())
                prev = shot
                runtime.sync(self.dev)
                now = time.perf_counter()
                timer.step(now - state["t"])
                state["t"] = now
                progress.set("denoising", step=b + 1, total_steps=n_blocks, frames=min(job.frames, 4 * (b + 1) * cfg.block_frames - 3),
                             detail=f"block {b + 1}/{n_blocks}, shot {shot + 1}")

        progress.set("decoding")
        with timer.span("decode_s"), torch.no_grad():
            x = torch.cat(out, dim=2)
            vae = p.vae
            mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(x)
            std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(x)
            dec = self._decoder(job)
            z = (x * std + mean).to(self.dev, dec.dtype)
            video = dec.decode(z, return_dict=False)[0]
            video = (video.float().clamp(-1, 1) + 1) / 2
        frames = to_uint8_frames(video.cpu())[: job.frames]
        timings = {k: round(v, 3) for k, v in timer.spans.items()}
        timings["blocks_s"] = timer.steps
        return Result(Clip(frames, job.model.fps), timings, self.command(job))
