"""LTX-2.5 (Lightricks' 22B audio-video DiT) through diffusers 0.43.0's LTX2 pipelines.

Every LTX recipe runs bf16 weights with dense attention: the Studio's "sol"
sparse attention, NVFP4 and 8-bit attention are GPU kernels, so `sol`, `dense`
and `sol-nvfp4-taehv` are one model here (the last decodes with TAEHV).

Added to diffusers:
- `AncestralEuler`: ltx_core's distilled stage-1 sampler (eta 1, noise seeded
  seed + 10000); diffusers only has plain Euler;
- `FreezeOnCopy`: the pipelines deep-copy the scheduler for the audio stream;
  with `freeze_copies` that copy steps nothing (frozen audio for A2V);
- `ForwardPatch` on the transformer: ltx_core's cross-modal AdaLN routing
  (scale / shift from each modality's own timesteps) when timesteps differ per
  token, and frozen audio (clean audio tokens, audio timestep 0);
- `waveform_to_mel`: ltx_core's front end in plain torch (STFT 1024 / hop 160,
  64 slaney mels, log clamp 1e-5); ffmpeg resamples to 16 kHz;
- the two-stage composition (half size, ×2 latent upsample, re-noise at
  0.909375, 3 sigmas) and Studio's pad-to-64-then-crop.

Recipe (`tpu` in the catalog):
    kind: "ltx"
    base: {repo, revision, allow}
    transformer_subfolder: "transformer" | "transformer_full"
    two_stage: bool
    decoder: "vae" | "taeltx2_3_wide"
    ic_lora?: {repo, revision, file}               ltx25-ref2v (stage 1 only)
    stage2_lora?: {repo, revision, file}           ltx25-a2v-guided (stage 2 only)
    guided?: {"steps": 30, "cfg": 3.0, "stg": 1.0, "modality": 3.0, "rescale": 0.7}
"""

from __future__ import annotations

import copy
import logging
import math
import os
import time

import numpy as np
import torch

from .. import attention, runtime, weights
from ..catalog import Job, JobError
from ..media import Clip, load_audio, load_image, to_uint8_frames
from .base import Engine, Progress, Result, register

log = logging.getLogger("fvtpu.ltx")

DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
STAGE2 = [0.909375, 0.725, 0.421875]
LTX25_IMAGE_CRF = 18  # conditioning images re-compressed as in training (diffusers utils LTX2_5_IMAGE_CRF)
UNGUIDED = dict(guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0,
                audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)


def ltx_core_sigmas(steps: int, max_shift=2.05, base_shift=0.95, terminal=0.1, tokens=4096) -> list[float]:
    """ltx_core `LTX2Scheduler().execute(steps)` with no latent: the shift fixed
    at 4096 tokens, stretched so the last nonzero sigma is `terminal`. Returns
    `steps` values (the terminal 0 is the scheduler's)."""
    s = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    mm = (max_shift - base_shift) / (4096 - 1024)
    b = base_shift - mm * 1024
    e = math.exp(tokens * mm + b)
    nz = s != 0
    out = torch.where(nz, e / (e + (1 / s - 1)), torch.zeros_like(s))
    k = nz.nonzero().max()
    scale = (1 - out[k]) / (1 - terminal)
    out = torch.where(nz, 1 - (1 - out) / scale, out)
    return [float(x) for x in out[:steps]]


def pad64(w: int, h: int, multiple: int = 64) -> tuple[int, int]:
    return -(-w // multiple) * multiple, -(-h // multiple) * multiple


def center_crop(frames: np.ndarray, w: int, h: int) -> np.ndarray:
    _, H, W, _ = frames.shape
    y, x = (H - h) // 2, (W - w) // 2
    return frames[:, y:y + h, x:x + w]


# --------------------------------------------------------------------------
# Schedulers


def split_rotary_emb(x: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """diffusers' `apply_split_rotary_emb` without in-place updates of views and
    with the head merge made contiguous: TorchTPU's compiler lowers the
    original's final `reshape` of a transposed tensor as a `view` and fails."""
    cos, sin = freqs
    x_dtype = x.dtype
    needs_reshape = False
    if x.ndim != 4 and cos.ndim == 4:
        b, h, t, _ = cos.shape
        x = x.reshape(b, t, h, -1).swapaxes(1, 2)
        needs_reshape = True
    last = x.shape[-1]
    if last % 2 != 0:
        raise ValueError(f"Expected x.shape[-1] to be even for split rotary, got {last}.")
    split_x = x.reshape(*x.shape[:-1], 2, last // 2).float()
    first_x, second_x = split_x[..., :1, :], split_x[..., 1:, :]
    cos_u, sin_u = cos.unsqueeze(-2), sin.unsqueeze(-2)
    out = torch.cat([first_x * cos_u - sin_u * second_x, second_x * cos_u + sin_u * first_x], dim=-2)
    out = out.reshape(*out.shape[:-2], last)
    if needs_reshape:
        out = out.swapaxes(1, 2).contiguous().reshape(b, t, -1)
    return out.to(dtype=x_dtype)


def install_rotary_patch() -> None:
    from diffusers.models.transformers import transformer_ltx2

    transformer_ltx2.apply_split_rotary_emb = split_rotary_emb


def _scheduler_classes():
    from diffusers import FlowMatchEulerDiscreteScheduler

    class FreezeOnCopy:
        """`freeze_copies`: a deep copy of this scheduler (the pipeline's audio
        scheduler) returns its sample unchanged."""

        def __deepcopy__(self, memo):
            cls = type(self)
            new = cls.__new__(cls)
            memo[id(self)] = new
            for k, v in self.__dict__.items():
                if k != "_mask":  # the video conditioning mask stays with the video scheduler
                    new.__dict__[k] = copy.deepcopy(v, memo)
            if self.__dict__.get("freeze_copies"):
                new.__dict__["freeze_copies"] = False
                new.__dict__["frozen"] = True
            return new

        def _frozen_step(self, sample, return_dict):
            if self.step_index is None:
                self._step_index = 0
            self._step_index += 1
            return (sample,) if not return_dict else type("O", (), {"prev_sample": sample})()

    class Euler(FreezeOnCopy, FlowMatchEulerDiscreteScheduler):
        def step(self, model_output, timestep, sample, *a, return_dict=True, **kw):
            if self.__dict__.get("frozen"):
                if self.step_index is None:
                    self._init_step_index(timestep)
                return self._frozen_step(sample, return_dict)
            return super().step(model_output, timestep, sample, *a, return_dict=return_dict, **kw)

    class AncestralEuler(Euler):
        """ltx_core's euler-ancestral (eta 1, s_noise 1); fastvideo-rs
        crates/fastvideo-models/src/ltx2/schedule.rs."""

        def set_noise_generator(self, g, eta=1.0, s_noise=1.0):
            self._g, self._eta, self._sn = g, eta, s_noise

        def set_condition_mask(self, mask):
            """The condition pipeline's conditioning mask ([B, N, 1], 1 = clean
            condition). ltx_core blends the condition back in after every step
            (`post_process_latent`); without it the ancestral noise lands on the
            first-frame / keyframe tokens the transformer is told are clean."""
            self._mask = mask

        def step(self, model_output, timestep, sample, *a, return_dict=True, **kw):
            if self.step_index is None:
                self._init_step_index(timestep)
            if self.__dict__.get("frozen"):
                return self._frozen_step(sample, return_dict)
            s = self.sigmas[self.step_index].to(torch.float32)
            sn = self.sigmas[self.step_index + 1].to(torch.float32)
            x = sample.to(torch.float32)
            x0 = x - s * model_output.to(torch.float32)  # LTX velocity: x0 = x - sigma * v
            if sn == 0:
                out = x0
            else:
                sd = sn * (1 + (sn / s - 1) * self._eta)
                x = (sd / s) * x + (1 - sd / s) * x0
                an, ad = 1 - sn, 1 - sd
                std = self._sn * torch.sqrt(torch.clamp(sn**2 - sd**2 * an**2 / ad**2, min=0))
                eps = torch.randn(x.shape, generator=self._g, dtype=torch.float32, device="cpu").to(x.device)
                out = (an / ad) * x + std * eps
                m = self.__dict__.get("_mask")
                if m is not None and m.shape[1] == out.shape[1]:
                    m = m[: out.shape[0]].to(device=out.device, dtype=torch.float32)
                    out = out * (1 - m) + x0 * m
            self._step_index += 1
            out = out.to(model_output.dtype)
            return (out,) if not return_dict else type("O", (), {"prev_sample": out})()

    return Euler, AncestralEuler


def capture_condition_mask(cp) -> None:
    """Hand the condition pipeline's conditioning mask (prepare_latents' second
    output) to its scheduler, if the scheduler takes one."""
    orig = cp.prepare_latents

    def prepare_latents(*a, **k):
        out = orig(*a, **k)
        if hasattr(cp.scheduler, "set_condition_mask"):
            cp.scheduler.set_condition_mask(out[1])
        return out

    cp.prepare_latents = prepare_latents


# --------------------------------------------------------------------------
# The transformer patch


class ForwardPatch:
    """Installed once on the transformer; per job it can
    - route the A/V cross-attention scale / shift through each modality's own
      timesteps (ltx_core; diffusers feeds the other modality's sigma), and
    - freeze the audio: the clean packed audio tokens replace the pipeline's,
      audio timestep and sigma are 0."""

    def __init__(self, tr):
        self.tr = tr
        self.orig = tr.forward
        self.routing = False
        self.clean_audio: torch.Tensor | None = None
        self.calls = 0
        self._v = self._a = None
        tr.forward = self
        if hasattr(tr, "av_cross_attn_video_scale_shift"):
            tr.av_cross_attn_video_scale_shift.register_forward_pre_hook(self._video_hook, with_kwargs=True)
            tr.av_cross_attn_audio_scale_shift.register_forward_pre_hook(self._audio_hook, with_kwargs=True)

    def _video_hook(self, m, args, kw):
        if not self.routing or self._v is None:
            return None
        return (self._v,) + tuple(args[1:]), kw

    def _audio_hook(self, m, args, kw):
        if not self.routing or self._a is None:
            return None
        return (self._a,) + tuple(args[1:]), kw

    def __call__(self, *a, **k):
        self.calls += 1
        if self.clean_audio is not None:
            ah = k["audio_hidden_states"]
            clean = self.clean_audio[:1].to(ah.device, ah.dtype)
            k["audio_hidden_states"] = clean.expand(ah.shape[0], -1, -1)
            k["audio_timestep"] = torch.zeros(ah.shape[0], ah.shape[1], device=ah.device, dtype=torch.float32)
            k["audio_sigma"] = torch.zeros(ah.shape[0], device=ah.device, dtype=torch.float32)
        if self.routing:
            t = k["timestep"]
            at = k.get("audio_timestep")
            self._v = t.flatten()
            self._a = (t if at is None else at).flatten()
        return self.orig(*a, **k)

    def reset(self):
        self.routing = False
        self.clean_audio = None
        self._v = self._a = None


# --------------------------------------------------------------------------
# Audio front end (ltx_core AudioProcessor.waveform_to_mel, without torchaudio)


def _hz_to_mel_slaney(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz_slaney(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank(n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int) -> torch.Tensor:
    """torchaudio `melscale_fbanks(norm="slaney", mel_scale="slaney")`: [n_freqs, n_mels]."""
    all_freqs = np.linspace(0, sample_rate // 2, n_freqs)
    m_pts = np.linspace(_hz_to_mel_slaney(f_min), _hz_to_mel_slaney(f_max), n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    return torch.from_numpy(fb * enorm[None, :]).float()


def waveform_to_mel(wav: torch.Tensor, sample_rate: int = 16000, n_mels: int = 64, n_fft: int = 1024, hop: int = 160) -> torch.Tensor:
    """[C, N] at `sample_rate` -> log-mel [1, 2, T, n_mels] (mono duplicated)."""
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    spec = torch.stft(wav.float(), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=torch.hann_window(n_fft, periodic=True),
                      center=True, pad_mode="reflect", return_complex=True).abs()
    fb = mel_filterbank(n_fft // 2 + 1, 0.0, sample_rate / 2.0, n_mels, sample_rate)
    mel = torch.log(torch.clamp(torch.einsum("cft,fm->ctm", spec, fb), min=1e-5))
    return mel.unsqueeze(0)


# --------------------------------------------------------------------------


@register
class LtxEngine(Engine):
    kind = "ltx"

    def __init__(self, model, dev=None, dtype=None, pipe=None, upsampler=None):
        super().__init__(model, dev, dtype)
        self.pipe = pipe
        self.upsampler = upsampler
        self.ups = None
        self.patch: ForwardPatch | None = None
        self.tae = None
        self.adapters: set[str] = set()

    # -- loading -----------------------------------------------------------

    def load(self, progress: Progress) -> None:
        from diffusers import LTX2Pipeline

        attention.install()
        install_rotary_patch()
        r = self.recipe
        if self.pipe is None:
            progress.set("staging", detail="fetching weights")
            base = weights.resolve(r["base"])
            kw = dict(prompt_enhancer=None, processor=None, duration_head=None)
            sub = r.get("transformer_subfolder", "transformer")
            if sub != "transformer":
                from diffusers import LTX2VideoTransformer3DModel

                kw["transformer"] = LTX2VideoTransformer3DModel.from_pretrained(str(base), subfolder=sub, torch_dtype=self.dtype)
            progress.set("loading", detail="LTX-2.5")
            self.pipe = LTX2Pipeline.from_pretrained(str(base), torch_dtype=self.dtype, **kw)
            if r.get("two_stage"):
                from diffusers.pipelines.ltx2 import LTX2LatentUpsamplerModel

                self.upsampler = LTX2LatentUpsamplerModel.from_pretrained(str(base), subfolder="latent_upsampler", torch_dtype=self.dtype)
            for key, name in (("ic_lora", "ic"), ("stage2_lora", "stage2")):
                if r.get(key):
                    self._load_adapter(r[key], name)
        p = self.pipe
        Euler, _ = _scheduler_classes()
        p.scheduler = Euler.from_config(p.scheduler.config)
        # Gemma 3 12B (24 GB): sharded over the chips ("tpu", the default on
        # several chips: 0.7 s an encode on a v6e-8), streamed layer by layer
        # from the host ("stream", the default on one chip: 6.6 s), or kept
        # on the host ("cpu": ~130 s).
        multi = runtime.is_tpu(self.dev) and runtime.world_size() > 1
        mode = os.environ.get("FVTPU_TEXT_DEVICE") or r.get("text_device") or ("stream" if runtime.is_tpu(self.dev) and not multi else "tpu")
        self.text_dev = torch.device("cpu") if mode == "cpu" else self.dev
        if p.text_encoder is not None:
            if mode == "cpu":
                p.text_encoder.to("cpu")
            elif mode == "stream":
                runtime.stream_blocks(p.text_encoder, self.dev)
            else:
                runtime.place(p.text_encoder, self.dev, context=False)
                runtime.sync_after_blocks(p.text_encoder, self.dev)
        # The connectors are 6.3 GB in bf16: sharded like the DiT, not copied
        # onto every chip.
        for name in ("transformer", "connectors"):
            m = getattr(p, name, None)
            if m is not None:
                runtime.place(m, self.dev, context=name == "transformer")
        for name in ("vae", "audio_vae", "vocoder"):
            m = getattr(p, name, None)
            if m is not None:
                m.to(self.dev)
        runtime.report_memory("ltx loaded", {n: getattr(p, n, None) for n in ("text_encoder", "transformer", "connectors", "vae", "audio_vae", "vocoder")})
        if self.upsampler is not None:
            from diffusers.pipelines.ltx2 import LTX2LatentUpsamplePipeline

            self.upsampler.to(self.dev)
            self.ups = LTX2LatentUpsamplePipeline(vae=p.vae, latent_upsampler=self.upsampler)
        runtime.compile_module(p.transformer, self.dev)
        self.patch = ForwardPatch(p.transformer)
        self.loaded = True

    def _load_adapter(self, spec: dict, name: str) -> None:
        """Kept as an unfused PEFT adapter (exact on/off between stages)."""
        from safetensors.torch import load_file

        path = weights.resolve(spec)
        f = path / spec["file"] if path.is_dir() else path
        sd = load_file(str(f))
        sd = {k: v for k, v in sd.items() if "embeddings_connector" not in k}  # never applied: text is encoded once
        self.pipe.load_lora_weights(sd, adapter_name=name)
        self.adapters.add(name)

    def _adapters(self, active: str | None) -> None:
        if not self.adapters:
            return
        if active is None:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters([active], adapter_weights=[1.0])

    def unload(self) -> None:
        self.pipe = self.upsampler = self.ups = self.patch = self.tae = None
        super().unload()

    # -- pieces --------------------------------------------------------------

    def _condition_pipe(self):
        from diffusers import LTX2ConditionPipeline

        comps = {k: v for k, v in self.pipe.components.items() if k not in ("duration_head",)}
        return LTX2ConditionPipeline(**comps)

    def _ic_pipe(self):
        from diffusers import LTX2InContextPipeline

        comps = {k: v for k, v in self.pipe.components.items() if k not in ("duration_head",)}
        return LTX2InContextPipeline(**comps)

    def _prompt(self, job: Job, cfg: bool):
        if "_prompt_embeds" in job.inputs:  # tests: precomputed
            d = dict(prompt_embeds=job.inputs["_prompt_embeds"], prompt_attention_mask=job.inputs["_prompt_attention_mask"])
            if cfg:
                d.update(negative_prompt_embeds=job.inputs["_negative_prompt_embeds"], negative_prompt_attention_mask=job.inputs["_negative_prompt_attention_mask"])
            return d
        from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT

        neg = (job.negative_prompt or DEFAULT_NEGATIVE_PROMPT) if cfg else None
        tdev = getattr(self, "text_dev", self.dev)
        pe, pm, ne, nm = self.pipe.encode_prompt(job.prompt, negative_prompt=neg, do_classifier_free_guidance=cfg, device=tdev)
        if tdev != self.dev:
            pe, pm = pe.to(self.dev), pm.to(self.dev)
            if cfg:
                ne, nm = ne.to(self.dev), nm.to(self.dev)
        d = dict(prompt_embeds=pe, prompt_attention_mask=pm)
        if cfg:
            d.update(negative_prompt_embeds=ne, negative_prompt_attention_mask=nm)
        return d

    def _audio_latents(self, job: Job, frames: int, fps: float) -> tuple[torch.Tensor, np.ndarray, int]:
        """Input audio -> denormalised audio-VAE latents [1, C, L, M] cut to the
        clip, plus the waveform for pass-through."""
        avae = self.pipe.audio_vae
        sr = int(getattr(avae.config, "sample_rate", 16000))
        hop = int(getattr(avae.config, "mel_hop_length", 160))
        wav = load_audio(job.inputs["audio"], sr, 2)  # ffmpeg resamples
        mel = waveform_to_mel(torch.from_numpy(wav), sr, int(avae.config.mel_bins), 1024, hop)
        out = avae.encode(mel.to(self.dev, avae.dtype))
        dist = getattr(out, "latent_dist", None)
        lat = dist.mode() if dist is not None else out[0]
        n = round(frames / fps * sr / hop / float(self.pipe.audio_vae_temporal_compression_ratio))
        if lat.shape[2] < n:
            raise JobError(f"the audio is shorter than the clip ({frames / fps:.2f} s)", where="engine")
        native = load_audio(job.inputs["audio"], 48000, 2)[:, : int(round(frames / fps * 48000))]
        return lat[:, :, :n].float(), native, 48000

    def _freeze_audio(self, lat4: torch.Tensor) -> None:
        p = self.pipe
        packed = p._pack_audio_latents(lat4)
        self.patch.clean_audio = p._normalize_audio_latents(packed, p.audio_vae.latents_mean, p.audio_vae.latents_std)
        self.patch.routing = True

    def _decode_tae(self, lat5: torch.Tensor) -> np.ndarray:
        from ..tae import load_tae, tae_source

        if self.tae is None:
            path = None if self.recipe.get("synthetic") else weights.resolve(tae_source(self.recipe["decoder"]))
            self.tae = load_tae(path, self.recipe["decoder"], self.dev, self.dtype)
        vae = self.pipe.vae
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(lat5)
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(lat5)
        z = (lat5 - mean) * vae.config.scaling_factor / std  # the DiT's normalised space
        from ..tae import decode_video

        rgb = decode_video(self.tae, z.transpose(1, 2).to(self.dtype))
        return to_uint8_frames(rgb[0])

    def _decode_audio(self, a4: torch.Tensor) -> np.ndarray:
        p = self.pipe
        mel = p.audio_vae.decode(a4.to(p.audio_vae.dtype), return_dict=False)[0]
        return p.vocoder(mel)[0].float().cpu().numpy()

    # -- jobs --------------------------------------------------------------

    def generate(self, job: Job, progress: Progress) -> Result:
        r = self.recipe
        if job.task in ("extend", "retake"):
            raise JobError(f"{job.task} is not ported to TPU yet (it needs ltx_core's temporal region masks)", where="engine")
        timer = runtime.Timer(self.dev)
        self.patch.reset()
        fps = float(job.options.get("fv.fps") or job.model.fps)
        two = bool(r.get("two_stage"))
        W, H = pad64(job.width, job.height) if two else (job.width, job.height)
        F = job.frames
        guided = r.get("guided")
        progress.set("encoding")
        with timer.span("encode_s"):
            text = self._prompt(job, cfg=bool(guided))
        runtime.release(self.dev)
        runtime.report_memory("ltx encoded", {})
        passthrough = None
        audio4 = None
        if job.task == "a2v":
            with timer.span("audio_s"):
                audio4, wav, wsr = self._audio_latents(job, F, fps)
            passthrough = (wav, wsr)
            self._freeze_audio(audio4)
        conds = None
        if job.task in ("i2v", "fl2v") or (job.task == "a2v" and job.inputs.get("first_image")):
            from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition

            conds = [LTX2VideoCondition(frames=load_image(job.inputs["first_image"]), index=0, strength=1.0, crf=LTX25_IMAGE_CRF)]
            if job.inputs.get("last_image"):
                # diffusers indexes conditions by latent frame: the last reachable pixel is 8·(T−1)−7 (113 of 121), not F−1.
                conds.append(LTX2VideoCondition(frames=load_image(job.inputs["last_image"]), index=-1, strength=1.0, crf=LTX25_IMAGE_CRF))
            self.patch.routing = True
        Euler, Ancestral = _scheduler_classes()
        gen = lambda: torch.Generator().manual_seed(job.seed)  # noqa: E731
        common = dict(num_frames=F, frame_rate=fps, **text)
        state = {"t": time.perf_counter(), "i": 0}
        n_total = (len(DISTILLED) if not guided else int(guided["steps"])) + (len(STAGE2) if two else 0)

        def cb(pipe, i, t, kwargs):  # noqa: ANN001
            now = time.perf_counter()
            timer.step(now - state["t"])
            state["t"] = now
            state["i"] += 1
            progress.set("denoising", step=state["i"], total_steps=n_total, detail=f"step {state['i']}/{n_total}")
            return kwargs

        def scheduler(ancestral: bool):
            if ancestral:
                s = Ancestral.from_config(self.pipe.scheduler.config)
                s.set_noise_generator(torch.Generator().manual_seed(job.seed + 10000))
            else:
                s = Euler.from_config(self.pipe.scheduler.config)
            s.freeze_copies = audio4 is not None
            return s

        progress.set("denoising", step=0, total_steps=n_total)
        with timer.span("denoise_s"), torch.no_grad():
            # ---- stage 1
            h1, w1 = (H // 2, W // 2) if two else (H, W)
            extra = {}
            if audio4 is not None:
                extra["audio_latents"] = audio4
            if guided:
                sig = ltx_core_sigmas(int(guided["steps"]))
                gkw = dict(guidance_scale=float(job.options.get("fv.guidance") or guided.get("cfg", 3.0)), stg_scale=float(guided.get("stg", 1.0)),
                           modality_scale=float(guided.get("modality", 3.0)), guidance_rescale=float(guided.get("rescale", 0.7)),
                           audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)
                ancestral = True
            else:
                sig, gkw = DISTILLED, UNGUIDED
                ancestral = two and job.task != "ref2v"  # ltx-rs (single stage) and the IC-LoRA run plain Euler
            self.pipe.scheduler = scheduler(ancestral)
            self._adapters("ic" if job.task == "ref2v" and "ic" in self.adapters else None)
            call = dict(height=h1, width=w1, sigmas=sig, num_inference_steps=len(sig), generator=gen(), callback_on_step_end=cb,
                        output_type="latent" if (two or r.get("decoder", "vae") != "vae") else "np", **common, **gkw, **extra)
            if job.task == "ref2v":
                out1 = self._ref2v_stage1(job, call)
            elif conds is not None:
                cp = self._condition_pipe()
                cp.scheduler = self.pipe.scheduler
                capture_condition_mask(cp)
                out1 = cp(conditions=conds, noise_scale=1.0, **call)
            else:
                out1 = self.pipe(**call)
            # ---- stage 2
            if two:
                v_up = self.ups(latents=out1.frames, latents_normalized=False, height=H, width=W, num_frames=F, output_type="latent").frames
                self.pipe.scheduler = scheduler(False)
                self._adapters("stage2" if "stage2" in self.adapters else None)
                a_in = audio4 if audio4 is not None else out1.audio
                call2 = dict(height=H, width=W, latents=v_up, audio_latents=a_in, noise_scale=STAGE2[0], sigmas=STAGE2,
                             num_inference_steps=len(STAGE2), generator=gen(), callback_on_step_end=cb,
                             output_type="latent" if r.get("decoder", "vae") != "vae" else "np", **common, **UNGUIDED)
                c2 = conds
                if conds is not None and os.environ.get("FVTPU_LTX_STAGE2_KEYFRAMES") == "0":
                    c2 = [c for c in conds if c.index == 0] or None  # diagnosis: stage 2 without appended keyframes
                if c2 is not None:
                    cp = self._condition_pipe()
                    cp.scheduler = self.pipe.scheduler
                    out = cp(conditions=c2, **call2)
                else:
                    out = self.pipe(**call2)
            else:
                out = out1
        runtime.sync(self.dev)
        progress.set("decoding")
        with timer.span("decode_s"), torch.no_grad():
            if r.get("decoder", "vae") != "vae":
                frames = self._decode_tae(out.frames)[:F]
                audio = self._decode_audio(out.audio) if passthrough is None else None
            else:
                frames = to_uint8_frames(np.asarray(out.frames)[0])
                audio = out.audio[0].float().cpu().numpy() if passthrough is None else None
        if two:
            frames = center_crop(frames, job.width, job.height)
        sr = int(self.pipe.vocoder.config.output_sampling_rate) if audio is not None else None
        if passthrough is not None:
            audio, sr = passthrough
        self.patch.reset()
        timings = {k: round(v, 3) for k, v in timer.spans.items()}
        timings["steps_s"] = timer.steps
        return Result(Clip(frames, int(round(fps)), audio, sr), timings, self.command(job))

    def _ref2v_stage1(self, job: Job, call: dict):
        """Ingredients IC-LoRA: the first reference sheet looped as a static
        video at the stage-1 size, appended as clean tokens (mask 1 − strength)."""
        from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import LTX2ReferenceCondition

        refs = job.inputs.get("references") or []
        if not refs:
            raise JobError("ref2v needs a reference sheet", where="engine")
        sheet = load_image(refs[0]).resize((call["width"], call["height"]))
        strength = float(job.options.get("fv.reference_strength") or 1.0)
        ic = self._ic_pipe()
        ic.scheduler = self.pipe.scheduler
        self.patch.routing = True
        return ic(reference_conditions=[LTX2ReferenceCondition(frames=[sheet] * job.frames, strength=strength)], reference_downscale_factor=1, **call)
