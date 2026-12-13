"""Bidirectional Wan models: Wan 2.1 (1.3B, 14B + LongLive-Plug), Wan 2.2 TI2V 5B
and their FastWan few-step students.

diffusers provides the parts (`WanPipeline` loads UMT5, the Wan VAE, the DiT
and the scheduler from a Diffusers tree); this engine runs its own sampling
loop over them so the DiT forward is one static-shape compiled graph on TPU
and the few-step students can use the DMD re-noising rule, which no diffusers
scheduler implements.

Recipe (`tpu` in the catalog):
    kind: "wan"
    sources: {"base": {repo, allow}, "transformer"?: {...}, "lora_*"?: {...}}
    transformer_subfolder?: str        subfolder of `sources.transformer`
    loras?: [{"source": key, "file": name, "scale": float, "format"?: "merge"}]   fused at load
                                        ("merge": fvtpu.convert's f32 merge, any key naming)
    sampler: {"type": "dmd", "timesteps": [...], "rule": "table" | "table8" | "warp", "shift": s}
           | {"type": "euler_distill", "timesteps": [...], "shift": s}   (LongLive-Plug)
           | {"type": "scheduler", "steps": n, "shift": s, "guidance": g, "sigmas"?: "wan_release"}
    ti2v: bool                          Wan 2.2 TI2V (first frame as clean latent)
    decoder: "vae" | "taew2_1" | "taew2_2"    default for knob tpu.decoder
    text_device?: "cpu"                 UMT5 on the host (FVTPU_TEXT_DEVICE overrides)
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch

from .. import attention, runtime, weights
from ..catalog import Job, JobError
from ..media import Clip, load_image, to_uint8_frames
from .base import Engine, Progress, Result, register
from .flow import DmdLadder, dmd_sample, euler_distill_sample, scheduler_sample, wan_release_sigmas

log = logging.getLogger("fvtpu.wan")

DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def build_pipeline(recipe: dict, dtype: torch.dtype):
    """WanPipeline from the recipe's Hub trees, LoRAs fused, on the CPU."""
    from diffusers import WanPipeline, WanTransformer3DModel

    src = recipe["sources"]
    base = weights.resolve(src["base"])
    kw = {}
    if "transformer" in src:
        tdir = weights.resolve(src["transformer"])
        kw["transformer"] = WanTransformer3DModel.from_pretrained(tdir, subfolder=recipe.get("transformer_subfolder", "transformer"), torch_dtype=dtype)
    pipe = WanPipeline.from_pretrained(base, torch_dtype=dtype, **kw)
    fuse_loras(pipe, recipe)
    return pipe


def fuse_loras(pipe, recipe: dict) -> None:
    loras = recipe.get("loras") or []
    if not loras:
        return
    names, scales = [], []
    for i, lo in enumerate(loras):
        if lo.get("format") == "merge":  # original Wan / LightX2V names: fvtpu.convert's f32 merge
            from .. import convert

            root = weights.resolve(recipe["sources"][lo["source"]])
            f = root / lo["file"] if root.is_dir() else root
            alpha = lo.get("alpha", convert.lora_alpha(f))
            convert.merge_lora_state(pipe.transformer, convert.load_state(f), float(lo.get("scale", 1.0)), alpha)
            continue
        path = weights.resolve(recipe["sources"][lo["source"]])
        name = f"lora{i}"
        pipe.load_lora_weights(str(path), weight_name=lo.get("file"), adapter_name=name)
        names.append(name)
        scales.append(float(lo.get("scale", 1.0)))
    if not names:
        return
    pipe.set_adapters(names, adapter_weights=scales)
    pipe.fuse_lora(adapter_names=names, lora_scale=1.0)
    pipe.unload_lora_weights()


@register
class WanEngine(Engine):
    kind = "wan"

    def __init__(self, model, dev=None, dtype=None, pipe=None):
        super().__init__(model, dev, dtype)
        self.pipe = pipe
        self.tae = {}

    def load(self, progress: Progress) -> None:
        attention.install()
        if self.pipe is None:
            progress.set("staging", detail="fetching weights")
            self.pipe = build_pipeline(self.recipe, self.dtype)
        p = self.pipe
        p.text_encoder.to(runtime.text_device(self.dev, self.recipe.get("text_device")))
        p.vae.to(self.dev)
        runtime.vae_tiling(p.vae, self.dev)
        runtime.place(p.transformer, self.dev)
        runtime.compile_module(p.transformer, self.dev)

    def unload(self) -> None:
        self.pipe = None
        self.tae.clear()
        super().unload()

    # ------------------------------------------------------------------

    def _decoder(self, job: Job):
        name = job.options.get("tpu.decoder", self.recipe.get("decoder", "vae"))
        if name == "vae":
            return self.pipe.vae
        if name not in self.tae:
            from ..tae import TaeVae, load_tae, tae_source

            path = weights.resolve(tae_source(name)) if not self.recipe.get("synthetic") else None
            self.tae[name] = TaeVae(load_tae(path, name, self.dev, self.dtype), self.pipe.vae.config)
        return self.tae[name]

    def _encode(self, job: Job):
        p = self.pipe
        guidance = float(job.options.get("fv.guidance") or self.recipe.get("sampler", {}).get("guidance", 1.0))
        cfg = guidance > 1.0
        neg = job.negative_prompt if job.negative_prompt is not None else (DEFAULT_NEGATIVE if cfg else None)
        pe, ne = p.encode_prompt(job.prompt, negative_prompt=neg, do_classifier_free_guidance=cfg, num_videos_per_prompt=1, max_sequence_length=512, device=runtime.text_device(self.dev, self.recipe.get("text_device")), dtype=self.dtype)
        pe, ne = pe.to(self.dev), (ne.to(self.dev) if ne is not None else None)
        return pe, ne, guidance

    def _first_frame(self, job: Job, latents_shape):
        """Wan 2.2 TI2V: the first latent frame is the encoded image, kept clean."""
        p = self.pipe
        img = load_image(job.inputs["first_image"]).resize((job.width, job.height))
        x = torch.from_numpy(np.asarray(img)).float().div(127.5).sub(1.0).permute(2, 0, 1)[None, :, None]
        vae = p.vae
        lat = vae.encode(x.to(vae.device, vae.dtype)).latent_dist.mode().float()
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        return ((lat.cpu() - mean) * inv_std).to(self.dev)

    def generate(self, job: Job, progress: Progress) -> Result:
        p = self.pipe
        timer = runtime.Timer(self.dev)
        if job.task == "i2v" and not self.recipe.get("ti2v"):
            raise JobError(f"{job.model.id} has no image conditioning", where="engine")
        progress.set("encoding")
        with timer.span("encode_s"):
            pe, ne, guidance = self._encode(job)
        vae_t = p.vae_scale_factor_temporal
        vae_s = p.vae_scale_factor_spatial
        c = p.transformer.config.in_channels
        shape = (1, c, (job.frames - 1) // vae_t + 1, job.height // vae_s, job.width // vae_s)
        gen = runtime.generator(job.seed)
        x = torch.randn(shape, generator=gen, dtype=torch.float32).to(self.dev, self.dtype)

        cond = None
        mask = None
        if job.task == "i2v":
            progress.set("preparing", detail="encoding the first frame")
            with timer.span("encode_s"):
                cond = self._first_frame(job, shape).to(self.dtype)
            mask = torch.ones(shape[2:], device=self.dev, dtype=self.dtype)
            mask[0] = 0
            x[:, :, :1] = cond

        def clamp(z):
            if cond is None:
                return z
            z = z.clone()
            z[:, :, :1] = cond.to(z.dtype)
            return z

        tr = p.transformer
        patch = tr.config.patch_size

        def timestep_for(t):
            t = torch.as_tensor(t, dtype=torch.float32, device=self.dev)
            if mask is None:
                return t.reshape(1)
            # TI2V: one timestep per token, 0 on the clean first frame.
            return (mask[:, :: patch[1], :: patch[2]].float() * t).flatten()[None]

        def predict_v(z, t):
            ts = timestep_for(t)
            v = tr(hidden_states=z.to(self.dtype), timestep=ts, encoder_hidden_states=pe, return_dict=False)[0]
            if guidance > 1.0:
                vu = tr(hidden_states=z.to(self.dtype), timestep=ts, encoder_hidden_states=ne, return_dict=False)[0]
                v = vu + guidance * (v - vu)
            return v

        sampler = self.recipe["sampler"]
        state = {"t": time.perf_counter()}

        def on_step(i, n):
            runtime.sync(self.dev)
            now = time.perf_counter()
            timer.step(now - state["t"])
            state["t"] = now
            progress.set("denoising", step=i + 1, total_steps=n, detail=f"step {i + 1}/{n}")

        progress.set("denoising", step=0, total_steps=len(sampler.get("timesteps", [])) or sampler.get("steps", 0))
        with timer.span("denoise_s"), torch.no_grad():
            if sampler["type"] == "dmd":
                ladder = DmdLadder(tuple(sampler["timesteps"]), sampler.get("rule", "table8"), float(sampler.get("shift", 5.0)))
                x = dmd_sample(predict_v, x, ladder, gen, on_step, clamp if cond is not None else None)
            elif sampler["type"] == "euler_distill":
                ladder = DmdLadder(tuple(sampler["timesteps"]), "warp", float(sampler.get("shift", 5.0)))
                x = euler_distill_sample(predict_v, x, ladder, on_step)
            else:
                sched = p.scheduler
                if "shift" in sampler and hasattr(sched, "register_to_config"):
                    sched = type(sched).from_config(sched.config, flow_shift=float(sampler["shift"]))
                steps = int(job.options.get("fv.steps") or sampler["steps"])
                sig = wan_release_sigmas(steps, float(sampler.get("shift", 5.0))) if sampler.get("sigmas") == "wan_release" else None
                x = scheduler_sample(predict_v, x, sched, steps, on_step, clamp if cond is not None else None, self.dev, sigmas=sig)

        progress.set("decoding")
        with timer.span("decode_s"), torch.no_grad():
            dec = self._decoder(job)
            vae = p.vae
            mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(self.dev)
            std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(self.dev)
            z = x.float() * std + mean
            video = dec.decode(z.to(dec.dtype), return_dict=False)[0]
            video = (video.float().clamp(-1, 1) + 1) / 2
        frames = to_uint8_frames(video.cpu())[: job.frames]
        timings = {k: round(v, 3) for k, v in timer.spans.items()}
        timings["steps_s"] = timer.steps
        return Result(Clip(frames, job.model.fps), timings, self.command(job))
