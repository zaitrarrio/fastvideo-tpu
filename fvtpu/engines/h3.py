"""MiniMax-H3 and its students (FastH3, LightX2V turbo, LongLive-Plug, Pika-H3-Flex,
FastH3 Omni / Trim) through diffusers 0.43.0's modular pipelines.

diffusers has the model (`MiniMaxH3Transformer3DModel`, the video / audio VAEs,
`MiniMaxH3Scheduler`, Qwen3-VL conditioning) and the T2VA / FL2VA / Ref2VA
workflows. What it lacks, this module adds as replacement blocks swapped in by
name (`patch_blocks`; an unknown name would add a block, so names are checked):

- explicit per-modality sigma lists (DMD rungs, PDD nodes, LongLive-Plug knots):
  `SigmaListSetTimestepsStep`;
- seeded re-noise (`stochastic_sampling`): `SeededLoopSchedulerStep`;
- FastH3 Omni's widened PDD heads, fused per step: `pdd_plan`, `fuse_pdd_head`,
  `pdd_denoiser`;
- FastH3 Trim's rank-16 factorized AdaLN: `make_trim_transformer`;
- FastVideo `fastvideo-lora-v2` adapters (`.diff` / `.set_weight`):
  `merge_fastvideo_lora_v2`; LightX2V files with per-module `.alpha`: stripped.

Recipe (`tpu` in the catalog):
    kind: "h3"
    pipeline: "minimax" | "pika"
    base: {repo, revision}                         components not overridden
    transformer?: {"type": "repo" | "omni" | "trim", repo, revision, subfolder}
    adapters?: [{repo, revision, file, format: "peft" | "lightx2v" | "plug_pt" | "fastvideo_v2", scale?}]
    schedule: {"type": "uniform", "points": n}
            | {"type": "dmd", "rungs": [...]}
            | {"type": "renoise", "knots": [...]}
            | {"type": "pdd", "indices": [...]}
            | {"type": "pika"}                     the pipeline's own list, re-noised
    decoder?: "vae" | "taeh3"                     TAEH3 replaces the video decode
    video_shift, audio_shift: scheduler shifts
    text_layers: 51                                 Qwen3-VL truncated after the tap
    workflows: {"t2v": "t2va", "i2v": "fl2va", "fl2v": "fl2va", "ref2v": "ref2va"}

No CFG at run time in any H3 recipe: one forward per step.
"""

from __future__ import annotations

import gc
import logging
import time

import numpy as np
import torch

from .. import attention, runtime, weights
from ..catalog import Job, JobError
from ..media import Clip, load_audio, load_image, load_video, to_uint8_frames
from .base import Engine, Progress, Result, register

log = logging.getLogger("fvtpu.h3")

TASK_WORKFLOW = {"t2v": "t2va", "i2v": "fl2va", "fl2v": "fl2va", "ref2v": "ref2va"}
PDD_MAX_T = 0.999


# --------------------------------------------------------------------------
# Schedules (fastvideo-rs crates/fastvideo-models/src/h3/schedule.rs: f32 shift)


def shift_f32(base, s):
    b = torch.as_tensor(base, dtype=torch.float32)
    s32 = torch.tensor(float(s), dtype=torch.float32)
    return s32 * b / (1 + (s32 - 1) * b)


def dmd_sigmas(rungs, shift) -> torch.Tensor:
    """FastVideo DMD ladder: rung/1000 in f32, shifted in f32, terminal 0 appended."""
    base = torch.tensor([r / 1000.0 for r in rungs], dtype=torch.float32)
    return torch.cat([shift_f32(base, shift), torch.zeros(1)])


def pdd_plan(indices, video_shift, audio_shift) -> dict:
    """FastH3 Omni: node sigmas (f32) and per-fine-interval weights (f64)
    (h3-rs crates/h3-core/src/schedule.rs)."""
    steps = indices[-1]
    u = [min(PDD_MAX_T + (0.0 - PDD_MAX_T) * k / steps, PDD_MAX_T) for k in range(steps + 1)]

    def f(x, s):
        return x if s == 1.0 else s * x * PDD_MAX_T / (x * (s - 1.0) + PDD_MAX_T)

    def delta(a, b, s):  # f(b) - f(a) without cancellation
        da, db = PDD_MAX_T + (s - 1.0) * a, PDD_MAX_T + (s - 1.0) * b
        return s * PDD_MAX_T * PDD_MAX_T * (b - a) / (da * db)

    out = {}
    for name, s in (("video", float(video_shift)), ("audio", float(audio_shift))):
        out[name + "_sigmas"] = torch.tensor([f(u[i], s) for i in indices], dtype=torch.float32)
        out[name + "_weights"] = [delta(u[j], u[j + 1], s) for j in range(steps)]
    return out


def fuse_pdd_head(wide_w, wide_b, weights_, start, end):
    """Widened head [steps*out, d] -> [out, d]: Σ_j w_j/Σw · head_j over [start, end), in f64."""
    steps = len(weights_)
    out = wide_w.shape[0] // steps
    total = sum(weights_[start:end])
    w = torch.zeros(out, wide_w.shape[1], dtype=torch.float64)
    b = torch.zeros(out, dtype=torch.float64)
    for j in range(start, end):
        w += (weights_[j] / total) * wide_w[j * out:(j + 1) * out].double()
        b += (weights_[j] / total) * wide_b[j * out:(j + 1) * out].double()
    return w.float(), b.float()


# --------------------------------------------------------------------------
# Replacement blocks


def _set_timesteps_cls():
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    class SigmaListSetTimestepsStep(MiniMaxH3SetTimestepsStep):
        """Explicit per-modality sigma grids ending in 0 (the stock block takes a step count)."""

        def __init__(self, video_sigmas, audio_sigmas):
            super().__init__()
            self._video_sigmas = [float(x) for x in video_sigmas]
            self._audio_sigmas = [float(x) for x in audio_sigmas]

        @torch.no_grad()
        def __call__(self, components, state):
            bs = self.get_block_state(state)
            device = components._execution_device
            components.scheduler.set_timesteps(sigmas=self._video_sigmas, device=device)
            components.audio_scheduler.set_timesteps(sigmas=self._audio_sigmas, device=device)
            bs.timesteps = components.scheduler.timesteps
            bs.audio_timesteps = components.audio_scheduler.timesteps
            bs.row_timestep_plan = [
                tuple(
                    x.to(device)
                    for x in self.build_row_timesteps(
                        bs.video_indices, bs.audio_indices, bs.num_condition_video_rows, bs.num_condition_audio_rows,
                        bs.text_indices.numel(), float(t), float(ta), max(float(t), components.keyframe_noise_aug), 1.0,
                    )
                )
                for t, ta in zip(bs.timesteps, bs.audio_timesteps)
            ]
            self.set_block_state(state, bs)
            return components, state

    return SigmaListSetTimestepsStep


def _scheduler_step_cls():
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep

    class SeededLoopSchedulerStep(MiniMaxH3LoopSchedulerStep):
        """The stock update with `generator=`, so re-noise draws are seeded.

        `generator` is a function returning the generator: diffusers deep-copies
        blocks, which would copy a Generator object and orphan the engine's seeding."""

        def __init__(self, generator):
            super().__init__()
            self._gen_fn = generator if callable(generator) else (lambda g=generator: g)

        def __call__(self, components, block_state, i, t):
            self._gen = self._gen_fn()
            cv, ca = block_state.num_condition_video_rows, block_state.num_condition_audio_rows
            block_state.latents[cv:] = components.scheduler.step(
                block_state.noise_pred[0, cv:].float(), t, block_state.latents[cv:], generator=self._gen, return_dict=False
            )[0]
            block_state.audio_latents[ca:] = components.audio_scheduler.step(
                block_state.audio_noise_pred[0, ca:].float(), block_state.audio_timesteps[i], block_state.audio_latents[ca:],
                generator=self._gen, return_dict=False,
            )[0]
            return components, block_state

    return SeededLoopSchedulerStep


def _copy_into(param: torch.Tensor, value: torch.Tensor) -> None:
    """Copy `value` into `param` in place; an FSDP-sharded parameter (a DTensor)
    gets `value` distributed to its own mesh and placements first."""
    from torch.distributed.tensor import DTensor, distribute_tensor

    data = param.data
    if isinstance(data, DTensor):
        value = distribute_tensor(value.to(data.device, data.dtype), data.device_mesh, data.placements)
    else:
        value = value.to(data.device, data.dtype)
    data.copy_(value)


def pdd_denoiser(orig, wide, plan: dict, indices):
    """Wraps a loop denoiser (t2va / fl2va / ref2va class alike): fused PDD heads
    swapped into proj_out / audio_proj_out before each forward; the target rows
    scaled by the first node sigma before the first one. `wide` is a function
    returning the heads (blocks are deep-copied; the heads must not be)."""
    base = type(orig)

    class PddDenoiser(base):
        def __call__(self, components, block_state, i, t):
            heads = wide()
            tr = getattr(components, self.transformer_name)
            if i == 0:
                cv, ca = block_state.num_condition_video_rows, block_state.num_condition_audio_rows
                block_state.latents[cv:] *= plan["video_sigmas"][0]
                block_state.audio_latents[ca:] *= plan["audio_sigmas"][0]
            s, e = indices[i], indices[i + 1]
            for head, key in ((tr.proj_out, "video"), (tr.audio_proj_out, "audio")):
                w, b = fuse_pdd_head(*heads[key], plan[key + "_weights"], s, e)
                _copy_into(head.weight, w)
                _copy_into(head.bias, b)
            return super().__call__(components, block_state, i, t)

    new = PddDenoiser.__new__(PddDenoiser)
    new.__dict__.update(orig.__dict__)
    return new


def iter_blocks(blk, path=""):
    for k, v in (getattr(blk, "sub_blocks", None) or {}).items():
        yield blk, k, v, f"{path}/{k}"
        yield from iter_blocks(v, f"{path}/{k}")


def _tae_decode_cls():
    from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep

    class TaeH3VideoDecodeStep(MiniMaxH3VideoDecodeStep):
        """TAEH3 in place of the video VAE: it takes the denoiser's latents as they
        are (before `latents_mean` / `latents_std`) and emits H3's 17n+5 frames in
        [0, 1] (fastvideo-rs `rt/taehv.rs`, taehv.py `_decode_h3_video`)."""

        def __init__(self, tae_fn):
            super().__init__()
            self._tae_fn = tae_fn

        def __call__(self, components, state):
            block_state = self.get_block_state(state)
            tae = self._tae_fn()
            z = block_state.latents.to(next(tae.parameters()).dtype)
            from .. import tae as tae_mod

            frames = tae_mod.decode_video(tae, z.transpose(1, 2))
            video = frames.transpose(1, 2).float().clamp(0, 1)
            block_state.videos = components.video_processor.postprocess_video(video, output_type=block_state.output_type)
            self.set_block_state(state, block_state)
            return components, state

    return TaeH3VideoDecodeStep


def patch_blocks(blocks, *, set_timesteps=None, scheduler_step=None, denoiser=None, video_decode=None) -> int:
    """Replace, by name and in place, every `…set_timesteps`, loop `update`, loop
    `denoiser` and video-decode block. Returns how many blocks were replaced;
    never adds one."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep

    n = 0
    for parent, key, blk, _ in list(iter_blocks(blocks)):
        if set_timesteps is not None and key.split(".")[-1] == "set_timesteps" and isinstance(blk, MiniMaxH3SetTimestepsStep):
            parent.sub_blocks[key] = set_timesteps()
            n += 1
        elif scheduler_step is not None and key == "update" and isinstance(blk, MiniMaxH3LoopSchedulerStep):
            parent.sub_blocks[key] = scheduler_step()
            n += 1
        elif denoiser is not None and key == "denoiser":
            parent.sub_blocks[key] = denoiser(blk)
            n += 1
        elif video_decode is not None and key.split(".")[-1] == "video" and isinstance(blk, MiniMaxH3VideoDecodeStep):
            parent.sub_blocks[key] = video_decode()
            n += 1
    return n


# --------------------------------------------------------------------------
# Transformers and adapters


class FactorizedAdaLnLinear(torch.nn.Module):
    """FastH3 Trim's AdaLN: y = proj(basis(fp16(silu(temb)))) in float16, cast to bf16.
    The caller's silu and the cast to this module's first parameter dtype (float16)
    are diffusers' own code."""

    def __init__(self, basis: torch.nn.Linear, rank: int, out_features: int, out_dtype=torch.bfloat16):
        super().__init__()
        self.proj = torch.nn.Linear(rank, out_features, bias=True, dtype=torch.float16)
        object.__setattr__(self, "_basis", basis)  # shared, registered once on the model
        self.out_dtype = out_dtype

    def forward(self, x):
        return self.proj(self._basis(x.to(torch.float16))).to(self.out_dtype)


def make_trim_transformer(config: dict, rank: int):
    from diffusers import MiniMaxH3Transformer3DModel

    cfg = {k: v for k, v in config.items() if k not in ("adaln_rank", "source_num_layers", "kept_block_indices") and not k.startswith("_")}
    model = MiniMaxH3Transformer3DModel(**cfg)
    model.adaln_basis = torch.nn.Linear(cfg["time_embed_dim"], rank, bias=False, dtype=torch.float16)
    for blk in model.transformer_blocks:
        blk.adaln_proj.linear = FactorizedAdaLnLinear(model.adaln_basis, rank, blk.adaln_proj.linear.out_features)
    model.norm_out.linear = FactorizedAdaLnLinear(model.adaln_basis, rank, model.norm_out.linear.out_features)
    return model


def trim_state_rename(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if ".adaln_proj.linear." in k or k.startswith("norm_out.linear."):
            k = k.replace(".linear.weight", ".linear.proj.weight").replace(".linear.bias", ".linear.proj.bias")
        out[k] = v
    return out


def merge_fastvideo_lora_v2(transformer, sd: dict, strength: float = 1.0, keep_set_weight: bool = False) -> None:
    """W += s·B@A (alpha = rank) in f32, then `.diff` / `.diff_b` added, then
    `.set_weight` assigned (VSA gates: dropped under dense attention)."""
    params = dict(transformer.named_parameters())
    done = set()
    for k in sd:
        name = k.removeprefix("diffusion_model.")
        if name.endswith(".lora_A.weight"):
            mod = name[: -len(".lora_A.weight")]
            kb = k.replace(".lora_A.", ".lora_B.")
            a, b = sd[k].float(), sd[kb].float()
            p = params[mod + ".weight"]
            p.data.copy_((p.data.float() + strength * (b @ a)).to(p.dtype))
            done |= {k, kb}
    for k in sd:
        name = k.removeprefix("diffusion_model.")
        if name.endswith(".diff_b") or name.endswith(".diff"):
            target = name[: -len(".diff_b")] + ".bias" if name.endswith(".diff_b") else name[: -len(".diff")] + ".weight"
            p = params[target]
            p.data.copy_((p.data.float() + strength * sd[k].float()).to(p.dtype))
            done.add(k)
        elif name.endswith(".set_weight"):
            done.add(k)
            if keep_set_weight:
                params[name[: -len(".set_weight")]].data.copy_(sd[k])
    left = set(sd) - done
    if left:
        raise KeyError(f"unapplied adapter keys: {sorted(left)[:3]}")


def lightx2v_state(sd: dict) -> dict:
    """Per-module `.alpha` tensors stripped (each equals its rank: scale 1, exact),
    `transformer.` prefixed, PEFT `default.` dropped."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".alpha"):
            continue
        k = k.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.").removeprefix("diffusion_model.")
        out["transformer." + k if not k.startswith("transformer.") else k] = v
    return out


def omni_load(path, config: dict, dtype: torch.dtype):
    """FastH3 Omni `transformer_ref`: the widened PDD heads kept aside, the 50 VSA gates dropped."""
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import load_file

    cfg = {k: v for k, v in config.items() if k != "pdd_steps" and not k.startswith("_")}
    sd = {}
    for f in sorted(path.glob("*.safetensors")):
        sd.update(load_file(str(f)))
    wide = {"video": (sd.pop("proj_out.weight"), sd.pop("proj_out.bias")), "audio": (sd.pop("audio_proj_out.weight"), sd.pop("audio_proj_out.bias"))}
    sd = {k: v for k, v in sd.items() if "to_gate_compress" not in k}
    steps = int(config.get("pdd_steps", 32))
    from ..convert import assert_materialized, empty_params

    with empty_params():
        model = MiniMaxH3Transformer3DModel(**cfg)
    sd["proj_out.weight"] = wide["video"][0][: wide["video"][0].shape[0] // steps].clone()
    sd["proj_out.bias"] = wide["video"][1][: wide["video"][1].shape[0] // steps].clone()
    sd["audio_proj_out.weight"] = wide["audio"][0][: wide["audio"][0].shape[0] // steps].clone()
    sd["audio_proj_out.bias"] = wide["audio"][1][: wide["audio"][1].shape[0] // steps].clone()
    model.load_state_dict(sd, strict=True, assign=True)
    return _cast_keep_fp32(assert_materialized(model), dtype), wide


def _cast_keep_fp32(model, dtype):
    keep = getattr(model, "_keep_in_fp32_modules", None) or []
    for name, p in model.named_parameters():
        if p.dtype == torch.float16:
            continue  # Trim's factors stay float16 (norm_out's too, whose name has no "adaln")
        p.data = p.data.float() if any(k in name.split(".") for k in keep) else p.data.to(dtype)
    return model.eval().requires_grad_(False)


def _load_sd(path):
    from safetensors.torch import load_file

    if str(path).endswith(".safetensors"):
        return load_file(str(path))
    return torch.load(str(path), map_location="cpu", weights_only=True)


# --------------------------------------------------------------------------


def schedulers(recipe: dict):
    from diffusers import MiniMaxH3Scheduler

    sch = recipe.get("schedule", {"type": "uniform"})
    vs, as_ = float(recipe.get("video_shift", 12.0)), float(recipe.get("audio_shift", 3.0))
    if sch["type"] in ("renoise", "pika"):  # Pika's config: re-noise on its own step list
        kw = dict(stochastic_sampling=True, shift_provided_sigmas=True)
    elif sch["type"] in ("dmd", "pdd"):
        kw = dict(shift_provided_sigmas=False)
    else:
        kw = {}
    return MiniMaxH3Scheduler(shift=vs, **kw), MiniMaxH3Scheduler(shift=as_, **kw)


def num_inference_steps(recipe: dict, job: Job | None) -> int | None:
    sch = recipe.get("schedule", {"type": "uniform"})
    if sch["type"] != "uniform":
        return None
    if job is not None and job.options.get("fv.steps"):
        return int(job.options["fv.steps"]) + 1
    if job is not None and job.options.get("h3.steps"):
        return int(job.options["h3.steps"]) + 1
    return int(sch.get("points", 50))


@register
class H3Engine(Engine):
    kind = "h3"

    def __init__(self, model, dev=None, dtype=None, components=None):
        super().__init__(model, dev, dtype)
        self.components = components  # tests' tiny models (no text encoder)
        self.shared: dict = {}
        self.pipes: dict[str, object] = {}
        self.wide = None
        self.tae = None
        self.gen = torch.Generator()

    # -- loading ---------------------------------------------------------

    def _blocks(self, workflow: str):
        r = self.recipe
        if r.get("pipeline") == "pika":
            from diffusers.modular_pipelines.pika_h3_flex import PikaH3FlexBlocks as Blocks
        else:
            from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks as Blocks
        blocks = Blocks().get_workflow(workflow)
        if self.components is not None:  # precomputed embeddings: drop the encoders
            for k in [k for k in blocks.sub_blocks if k.split(".")[0] in ("before_encode", "text_encoder", "vae_encoder")]:
                del blocks.sub_blocks[k]
        sch = r.get("schedule", {"type": "uniform"})
        vs, as_ = float(r.get("video_shift", 12.0)), float(r.get("audio_shift", 3.0))
        st_cls = _set_timesteps_cls()
        kw = {}
        if sch["type"] == "dmd":
            v, a = dmd_sigmas(sch["rungs"], vs), dmd_sigmas(sch["rungs"], as_)
            kw["set_timesteps"] = lambda: st_cls(v, a)
        elif sch["type"] == "renoise":
            knots = [k / 1000.0 for k in sch["knots"]] + [0.0]
            kw["set_timesteps"] = lambda: st_cls(knots, knots)
            step_cls = _scheduler_step_cls()
            kw["scheduler_step"] = lambda: step_cls(lambda: self.gen)
        elif sch["type"] == "pdd":
            plan = pdd_plan(sch["indices"], vs, as_)
            kw["set_timesteps"] = lambda: st_cls(plan["video_sigmas"], plan["audio_sigmas"])
            kw["denoiser"] = lambda blk: pdd_denoiser(blk, lambda: self.wide, plan, sch["indices"])
        if r.get("decoder", "vae") != "vae":
            dec_cls = _tae_decode_cls()
            kw["video_decode"] = lambda: dec_cls(lambda: self.tae)
        if kw:
            n = patch_blocks(blocks, **kw)
            if n == 0:
                raise RuntimeError(f"{workflow}: no block to patch for schedule {sch['type']}")
        return blocks

    def _shared_components(self, progress: Progress) -> dict:
        """Components that differ from the base repo's (loaded once)."""
        r = self.recipe
        out = {}
        t = r.get("transformer")
        if t:
            from diffusers import MiniMaxH3Transformer3DModel

            progress.set("staging", detail="fetching the transformer")
            root = weights.resolve(t)
            sub = root / t.get("subfolder", "transformer")
            if t["type"] == "omni":
                cfg = MiniMaxH3Transformer3DModel.load_config(str(sub))
                out["transformer_ref"], self.wide = omni_load(sub, dict(cfg), self.dtype)
            elif t["type"] == "trim":
                from safetensors.torch import load_file

                cfg = dict(MiniMaxH3Transformer3DModel.load_config(str(sub)))
                model = make_trim_transformer(cfg, int(cfg.get("adaln_rank", 16)))
                sd = {}
                for f in sorted(sub.glob("*.safetensors")):
                    sd.update(load_file(str(f)))
                sd = trim_state_rename({k: v for k, v in sd.items() if "to_gate_compress" not in k})
                sd = {k: (v.half() if ("adaln" in k and k.endswith(("proj.weight", "proj.bias", "adaln_basis.weight"))) else v) for k, v in sd.items()}
                model.load_state_dict(sd, strict=True)
                out["transformer"] = _cast_keep_fp32(model, self.dtype)
                vae_dir = root / "vae"
                if vae_dir.is_dir():
                    from diffusers import AutoencoderKLMiniMaxH3

                    out["vae"] = AutoencoderKLMiniMaxH3.from_pretrained(str(root), subfolder="vae", torch_dtype=torch.float32)
            else:
                from safetensors.torch import load_file

                cfg = MiniMaxH3Transformer3DModel.load_config(str(sub))
                from ..convert import assert_materialized, empty_params

                with empty_params():
                    model = MiniMaxH3Transformer3DModel.from_config(cfg)
                sd = {}
                for f in sorted(sub.glob("*.safetensors")):
                    sd.update(load_file(str(f)))
                sd = {k: v for k, v in sd.items() if "to_gate_compress" not in k}  # VSA gates: dense here
                model.load_state_dict(sd, strict=True, assign=True)
                out[t.get("component", "transformer")] = _cast_keep_fp32(assert_materialized(model), self.dtype)
        tl = r.get("text_layers")
        if tl:
            from transformers import AutoConfig, Qwen3VLForConditionalGeneration

            base = weights.resolve_parts(r["base"], ["text_encoder"])
            cfg = AutoConfig.from_pretrained(str(base), subfolder="text_encoder")
            cfg.text_config.num_hidden_layers = int(tl)  # keep hidden_states[50] exact: 51 layers, not 50
            out["text_encoder"] = Qwen3VLForConditionalGeneration.from_pretrained(str(base), subfolder="text_encoder", config=cfg, torch_dtype=self.dtype)
        return out

    def _pipeline(self, workflow: str, progress: Progress):
        if workflow in self.pipes:
            return self.pipes[workflow]
        blocks = self._blocks(workflow)
        if self.components is not None:
            pipe = blocks.init_pipeline()
            comps = dict(self.components)
            if workflow == "ref2va" and "transformer_ref" not in comps:
                comps["transformer_ref"] = comps["transformer"]
            vs, as_ = schedulers(self.recipe)
            comps.update(scheduler=vs, audio_scheduler=as_)
            pipe.update_components(**{k: v for k, v in comps.items() if k in pipe.component_names})
        else:
            base = weights.resolve_parts(self.recipe["base"])  # configs first: the pipeline names its components
            pipe = blocks.init_pipeline(str(base))
            # One copy of each component across workflows: t2va and fl2va share
            # the 66 GB transformer (a second copy ran the chips out of HBM).
            # A workflow that needs a transformer the loaded ones do not share
            # (ref2va's transformer_ref after t2va) evicts them first: two
            # 66 GB transformers do not fit a v6e-8's HBM beside the rest.
            if self._evict_for(pipe):
                self.pipes.clear()
                gc.collect()
                runtime.release(self.dev)
            have = dict(self.shared)
            for other in self.pipes.values():
                for n in other.component_names:
                    m = getattr(other, n, None)
                    if isinstance(m, torch.nn.Module):  # models only, not guiders / processors
                        have.setdefault(n, m)
            names = [n for n in pipe.pretrained_component_names if n not in have and n not in ("scheduler", "audio_scheduler")]
            base = weights.resolve_parts(self.recipe["base"], names)  # then only the folders this workflow loads
            progress.set("loading", detail=f"loading {workflow}")
            # diffusers loads each component by the repo id in the modular index, at main unless told:
            # the recipe's pinned revision keeps it on the snapshot fetched above.
            rev = weights.Source.parse(self.recipe["base"]).revision
            pipe.load_components(names=names, dtype={"vae": torch.float32, "audio_vae": torch.float32, "default": self.dtype}, **({"revision": rev} if rev else {}))
            vs, as_ = schedulers(self.recipe)
            pipe.update_components(scheduler=vs, audio_scheduler=as_, **{k: v for k, v in have.items() if k in pipe.component_names})
            self._adapters(pipe, workflow)
            self._place(pipe)
        self.pipes[workflow] = pipe
        return pipe

    def _evict_for(self, pipe) -> bool:
        """True when `pipe` needs a transformer that neither the shared
        components nor the loaded pipelines hold, while some pipeline already
        holds one."""
        heavy = ("transformer", "transformer_ref")
        held = {n for other in self.pipes.values() for n in heavy if isinstance(getattr(other, n, None), torch.nn.Module)}
        need = {n for n in heavy if n in pipe.pretrained_component_names and n not in self.shared}
        return bool(held) and bool(need - held)

    def _adapters(self, pipe, workflow: str) -> None:
        tname = "transformer_ref" if workflow == "ref2va" else "transformer"
        tr = getattr(pipe, tname, None)
        if tr is None or getattr(tr, "_fvtpu_adapted", False):
            return
        for ad in self.recipe.get("adapters") or []:
            if ad.get("workflows") and workflow not in ad["workflows"]:
                continue
            path = weights.resolve(ad)
            f = path / ad["file"] if path.is_dir() else path
            fmt = ad.get("format", "peft")
            scale = float(ad.get("scale", 1.0))
            ref = tname == "transformer_ref"
            if fmt == "fastvideo_v2":
                merge_fastvideo_lora_v2(tr, _load_sd(f), scale)
                continue
            if fmt == "lightx2v":
                sd = lightx2v_state(_load_sd(f))
                pipe.load_lora_weights(sd, adapter_name="a", load_into_transformer_ref=ref) if ref else pipe.load_lora_weights(sd, adapter_name="a")
            elif fmt == "plug_pt":
                sd = torch.load(str(f), map_location="cpu", weights_only=True)
                sd = sd.get("student_lora", sd)
                sd = {("transformer." + k if not k.startswith("transformer.") else k): v for k, v in sd.items()}
                pipe.load_lora_weights(sd, adapter_name="a", load_into_transformer_ref=ref) if ref else pipe.load_lora_weights(sd, adapter_name="a")
            else:
                kw = {"load_into_transformer_ref": True} if ref else {}
                pipe.load_lora_weights(str(path), weight_name=ad["file"], adapter_name="a", **kw)
            pipe.fuse_lora(components=[tname], lora_scale=scale)
            pipe.unload_lora_weights()
        tr._fvtpu_adapted = True

    def _place(self, pipe) -> None:
        for name in ("transformer", "transformer_ref", "text_encoder"):
            m = getattr(pipe, name, None)
            if m is not None and not getattr(m, "_fvtpu_placed", False):
                runtime.place(m, self.dev, context=name != "text_encoder")
                m._fvtpu_placed = True
                if name != "text_encoder":
                    runtime.compile_module(m, self.dev)
        for name in ("vae", "audio_vae"):
            m = getattr(pipe, name, None)
            if m is not None:
                m.to(self.dev)

    def load(self, progress: Progress) -> None:
        attention.install()
        if self.recipe.get("unsupported"):
            self.loaded = True
            return
        self.shared = {} if self.components is not None else self._shared_components(progress)
        dec = self.recipe.get("decoder", "vae")
        if dec != "vae":
            from ..tae import load_tae, tae_source

            path = None if self.recipe.get("synthetic") else weights.resolve(tae_source(dec))
            self.tae = load_tae(path, dec, self.dev, self.dtype)
        first = TASK_WORKFLOW[self.model.tasks[0]]
        self._pipeline(first, progress)
        self.loaded = True

    def unload(self) -> None:
        self.pipes.clear()
        self.shared = {}
        self.wide = None
        self.tae = None
        super().unload()

    # -- jobs --------------------------------------------------------------

    def _references(self, job: Job):
        # Pika's blocks refuse MiniMax-H3's reference classes (same fields, own types).
        if self.recipe.get("pipeline") == "pika":
            from diffusers.modular_pipelines.pika_h3_flex.references import (
                PikaH3FlexAudioReference as MiniMaxH3AudioReference,
                PikaH3FlexImageReference as MiniMaxH3ImageReference,
                PikaH3FlexVideoReference as MiniMaxH3VideoReference,
            )
        else:
            from diffusers.modular_pipelines.minimax_h3.references import (
                MiniMaxH3AudioReference,
                MiniMaxH3ImageReference,
                MiniMaxH3VideoReference,
            )

        out = []
        for ref in job.inputs.get("references") or []:
            kind = ref.get("type", "image") if isinstance(ref, dict) else "image"
            if kind == "video":
                frames, fps = load_video(ref)
                out.append(MiniMaxH3VideoReference(frames, fps=fps))
            elif kind == "audio":
                out.append(MiniMaxH3AudioReference(torch.from_numpy(load_audio(ref, 32000, 2)), sample_rate=32000))
            else:
                out.append(MiniMaxH3ImageReference(load_image(ref)))
        return out

    def generate(self, job: Job, progress: Progress) -> Result:
        if self.recipe.get("unsupported"):
            raise JobError(f"{job.model.id}: {self.recipe['unsupported']}", where="engine")
        workflow = self.recipe.get("workflows", TASK_WORKFLOW).get(job.task) or TASK_WORKFLOW[job.task]
        timer = runtime.Timer(self.dev)
        with timer.span("load_workflow_s"):
            pipe = self._pipeline(workflow, progress)
        kw = dict(height=job.height, width=job.width, num_frames=job.frames, output_type="np")
        steps = num_inference_steps(self.recipe, job)
        if steps is not None:
            kw["num_inference_steps"] = steps
        self.gen.manual_seed(job.seed + 1)  # re-noise draws (h3-rs seeds them seed+1 too)
        kw["generator"] = torch.Generator().manual_seed(job.seed)
        if self.components is not None:
            kw.update(prompt_embeds=job.inputs["_prompt_embeds"], text_token_tags=job.inputs["_text_token_tags"])
        else:
            kw["prompt"] = job.prompt
        if workflow == "fl2va":
            kw["image"] = load_image(job.inputs["first_image"])
            if job.inputs.get("last_image"):
                kw["last_image"] = load_image(job.inputs["last_image"])
        elif workflow == "ref2va":
            kw["references"] = self._references(job)
        total = len(self.recipe["schedule"].get("rungs") or self.recipe["schedule"].get("knots") or [None] * ((steps or 1) - 1)) if self.recipe["schedule"]["type"] != "pdd" else len(self.recipe["schedule"]["indices"]) - 1
        progress.set("denoising", step=0, total_steps=total, detail=f"{workflow}")
        t0 = time.perf_counter()
        with timer.span("pipeline_s"), torch.no_grad():
            state = pipe(**kw)
        runtime.sync(self.dev)
        progress.set("decoding", step=total, total_steps=total)
        videos, audio, sr = state.get("videos"), state.get("audio"), state.get("sampling_rate")
        frames = to_uint8_frames(np.asarray(videos)[0])
        a = audio[0].float().cpu().numpy() if audio is not None else None
        timings = {k: round(v, 3) for k, v in timer.spans.items()}
        timings["denoise_decode_s"] = round(time.perf_counter() - t0, 3)
        return Result(Clip(frames, job.model.fps, a, int(sr) if sr else None), timings, self.command(job))
