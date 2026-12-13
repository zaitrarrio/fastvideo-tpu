#!/usr/bin/env python3
"""Write `catalog/recipes.json`: the TPU recipe of every FastVideo Studio model.

    python3 scripts/make_recipes.py && python3 scripts/build_catalog.py

One place for the Hub sources, schedules and deviations; the JSON is what the
catalog builder reads. Revisions are pinned where a full commit is recorded
(fastvideo-rs `scripts/gpu/weights-manifest.tsv`, the H3 / LTX specs);
the rest follow the repo's main branch (`docs/models.md` lists which).
"""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# -- sources ---------------------------------------------------------------
H3_BASE = {"repo": "MiniMaxAI/MiniMax-H3", "revision": "42ed227ee7df40d41602854ae760620d6eb651fe"}
TURBO = {"repo": "lightx2v/Minimax-h3-Turbo", "revision": "3ec17a324ced54151364f24f8b5fb6bf7e26414f"}
FASTH3_V2 = {"repo": "FastVideo/FastVideo-FastH3-8-Step-V2"}
PREVIEW_LORA = {"repo": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA"}
LTX_BASE = {"repo": "Lightricks/LTX-2.5-Diffusers", "revision": "426936f8b22dc28e4def61e515478b0b7e4a53cc"}
LTX_ALLOW = ["model_index.json", "tokenizer/*", "text_encoder/*", "connectors/*", "vae/*", "audio_vae/*", "vocoder/*", "scheduler/*"]
WAN21_13B = {"repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"}
WAN22_5B = {"repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"}

H3_FRAMES = {"grid": "17n+5", "min": 124, "max": 345, "default": 124, "choices": [124, 158, 192, 243, 294, 345]}
H3_SIZES = [[1344, 768], [768, 1344], [768, 768], [832, 480], [480, 832], [480, 288], [288, 480]]
DMD_V2 = [999, 874, 749, 624, 500, 375, 250, 125]


def adapter(src, file, fmt="peft", **kw):
    return dict(src, allow=[file], file=file, format=fmt, **kw)


def h3(schedule, **kw):
    r = {"kind": "h3", "pipeline": "minimax", "base": H3_BASE, "schedule": schedule, "video_shift": 12.0, "audio_shift": 3.0, "text_layers": 51}
    r.update(kw)
    return r


def uniform(points):
    return {"type": "uniform", "points": points}


PREVIEW_DENSE = adapter(PREVIEW_LORA, "dense-datafree/adapter_model.safetensors", "fastvideo_v2")
TURBO4_V10 = adapter(TURBO, "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors")
TURBO4_V12 = adapter(TURBO, "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors")
TURBO8_V12 = adapter(TURBO, "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", "lightx2v")
REF_TURBO4 = adapter(TURBO, "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors")
REF_TURBO8 = adapter(TURBO, "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors")

H3_STEPS = {"knobs": ["h3.steps"], "knob_defaults": {"h3.steps": 49}}
FV_H3 = {"frames": H3_FRAMES}
H3_ENGINE = {"frames": H3_FRAMES, "sizes": H3_SIZES}

V2 = h3({"type": "dmd", "rungs": DMD_V2}, base=FASTH3_V2, video_shift=10.0,
        blurb="FastH3 V2: DMD rungs 999…125 at shifts 10 / 3, dense attention (the release's VSA has no TPU kernel; its gates are dropped).")
TRIM = h3({"type": "dmd", "rungs": DMD_V2}, video_shift=10.0,
          transformer={"type": "trim", "repo": "FastVideo/FastVideo-FastH3-Trim-8-Step", "allow": ["transformer/*", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]},
          blurb="FastH3 Trim: 42 of 50 blocks with rank-16 factorized AdaLN, bf16 weights (the NVFP4 file is a Blackwell format), V2's rungs.")
PREVIEW = h3(uniform(5), adapters=[PREVIEW_DENSE],
             blurb="FastH3 Preview v1 LoRA on the uniform 5-point grid. The TPU build merges the dense-datafree adapter: the VSA one replaces attention gates dense SDPA does not have.")

MODELS = {
    # ---- h3-rs entries
    "fasth3-v2": dict(V2, label="FastH3 V2 · 8 steps", **H3_ENGINE),
    "fasth3-v1": dict(h3({"type": "dmd", "rungs": [999, 749, 500, 250]}, adapters=[PREVIEW_DENSE],
                         blurb="FastH3 Preview v1 on h3-rs's DMD rungs 999 / 749 / 500 / 250. Dense-datafree adapter (see docs/models.md)."), **H3_ENGINE),
    "h3-plug4": dict(h3({"type": "renoise", "knots": [1000, 750, 500, 250]},
                        adapters=[adapter({"repo": "Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step"}, "generator_lora.pt", "plug_pt")],
                        blurb="LongLive-Plug few-step adapter: 4 forwards re-noised at knots 1000 / 750 / 500 / 250 (seeded)."), **H3_ENGINE),
    "h3-turbo4": dict(h3(uniform(5), adapters=[TURBO4_V10], video_shift=6.0,
                         blurb="LightX2V FL2V Turbo v1.0, 4 forwards at shifts 6 / 3."), **H3_ENGINE),
    "h3-turbo4-ref": dict(h3(uniform(5), adapters=[REF_TURBO4],
                             blurb="LightX2V Ref2V Turbo v0.1 on the reference transformer, 4 forwards."), **H3_ENGINE),
    "h3-turbo8": dict(h3(uniform(9), adapters=[TURBO8_V12],
                         blurb="LightX2V FL2V Turbo 8-step v1.2 (AdaLN pairs included), 8 forwards."), **H3_ENGINE),
    "h3-turbo8-ref": dict(h3(uniform(9), adapters=[REF_TURBO8],
                             blurb="LightX2V Ref2V Turbo 8-step v1.0 on the reference transformer."), **H3_ENGINE),
    "h3": dict(h3(uniform(50), blurb="The base model on its uniform Euler ladder (Steps knob, 49 forwards by default)."), **H3_ENGINE, **H3_STEPS),
    "h3-cfg": dict(h3(uniform(50), adapters=[adapter({"repo": "Efficient-Large-Model/LongLive-Plug-MiniMax-H3-cfg"}, "adapter_model.safetensors")],
                      blurb="LongLive-Plug CFG adapter: guidance folded into the weights, one forward per step."), **H3_ENGINE, **H3_STEPS),
    "fasth3-omni": dict(h3({"type": "pdd", "indices": [0, 4, 8, 12, 16, 20, 24, 28, 32]},
                           transformer={"type": "omni", "repo": "FastVideo/FastVideo-FastH3-Omni-8-Step-V1", "allow": ["transformer_ref/*"], "subfolder": "transformer_ref"},
                           blurb="FastH3 Omni: progressive-distillation heads fused per step, 8 forwards, reference-to-video. Dense attention."), **H3_ENGINE),
    "fasth3-trim": dict(TRIM, label="FastH3 Trim · 8 steps", **H3_ENGINE),
    "pika-flex": dict(h3({"type": "pika"}, pipeline="pika", base={"repo": "Pika-Labs/Pika-H3-Flex"},
                         adapters=[dict(adapter({"repo": "Pika-Labs/Pika-H3-Flex"}, "fl2va/adapter.safetensors"), workflows=["fl2va"]),
                                   dict(adapter({"repo": "Pika-Labs/Pika-H3-Flex"}, "ref2va/adapter.safetensors"), workflows=["ref2va"])],
                         text_layers=None,
                         blurb="Pika-H3-Flex: diffusers' Pika blocks with their 6-step re-noised list and the workflow's adapter."),
                      frames=H3_FRAMES),
    "regen-2k": h3(uniform(4), unsupported="Open-H3 Regenerate 2K is not ported to TPU yet: diffusers has no pipeline for its latent upscaler, sharp-curve branches or fast decoder.",
                   blurb="Not available on TPU yet (see docs/models.md)."),
    # ---- fastwan-rs entries
    "fastwan-1.3b": {"kind": "wan", "sources": {"base": {"repo": "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"}},
                     "sampler": {"type": "dmd", "timesteps": [1000, 757, 522], "rule": "table", "shift": 8.0}, "decoder": "taew2_1",
                     "blurb": "FastWan 2.1 1.3B: 3 DMD steps, decoded by TAEHV (taew2_1). Dense attention."},
    "self-forcing-1.3b": {"kind": "causal", "preset": "self_forcing", "base": WAN21_13B, "decoder": "taew2_1",
                          "transformer": {"type": "release", "repo": "gdhe17/Self-Forcing", "allow": ["checkpoints/self_forcing_dmd.pt"], "file": "checkpoints/self_forcing_dmd.pt", "prefer": "ema"},
                          "knobs": ["fw.cache_frames", "fw.sink_frames"],
                          "blurb": "Self-Forcing: 3-frame blocks, 4 DMD steps each, over a K/V cache; long videos with shots."},
    "history-forcing-1.3b": {"kind": "causal", "preset": "history_forcing_plain", "base": WAN21_13B, "decoder": "taew2_1",
                             "transformer": {"type": "release", "repo": "xzxxntxdy/History-Forcing", "allow": ["dmd/model.pt"], "file": "dmd/model.pt", "prefer": "ema"},
                             "knobs": ["fw.cache_frames", "fw.sink_frames"],
                             "blurb": "History Forcing (evaluation only: the weights carry no licence): Self-Forcing's rollout with its checkpoint."},
    # ---- fastvideo-rs H3 entries
    "fasth3-4step-vsa": dict(PREVIEW, label="MiniMax-H3 Turbo · 4 steps", **FV_H3),
    "sol-h3": dict(PREVIEW, label="MiniMax-H3 Max · 4 steps", **FV_H3),
    "fasth3-4step-vsa-480p-taeh3": dict(PREVIEW, label="MiniMax-H3 Draft · 480p TAEH3", decoder="taeh3",
                                        blurb="The Turbo recipe at 480p, decoded by TAEH3 (tiny decoder, draft quality).", **FV_H3),
    "h3-ref2v-turbo": dict(h3(uniform(5), adapters=[REF_TURBO4], blurb="LightX2V Ref2V Turbo v0.1, 4 forwards."), label="MiniMax-H3 Ref2V Turbo", **FV_H3),
    "h3-ref2v-max": dict(h3(uniform(50), blurb="The base model's reference-to-video workflow, 49 forwards."), label="MiniMax-H3 Ref2V Max", **FV_H3),
    "fasth3-trim-nvfp4": dict(TRIM, label="MiniMax-H3 Trim · 8 steps (bf16)", **FV_H3),
    "fasth3-v2-nvfp4": dict(V2, label="FastH3 V2 · 8 steps (bf16)", **FV_H3),
    "h3-lightx2v-turbo": dict(h3(uniform(5), adapters=[TURBO4_V12], video_shift=6.0, blurb="LightX2V FL2V Turbo v1.2 (alpha 8), 4 forwards at shifts 6 / 3."),
                              label="MiniMax-H3 Turbo LightX2V", **FV_H3),
    # ---- LTX-2.5
    "ltx25-distill-sol": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer/*", "latent_upsampler/*"]), "two_stage": True, "decoder": "vae",
                          "label": "LTX-2.5 Turbo (distilled, two stages)", "tasks": ["t2v", "i2v", "fl2v", "a2v"], "knobs": ["fv.fps"],
                          "blurb": "LTX-2.5 distilled: 8 steps at half size, ×2 latent upsample, 3 refine steps. Dense attention (the GPU build's sparse attention has no TPU kernel)."},
    "ltx25-distill-dense": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer/*", "latent_upsampler/*"]), "two_stage": True, "decoder": "vae",
                            "label": "LTX-2.5 Max (distilled, dense)", "tasks": ["t2v", "i2v", "fl2v"], "knobs": ["fv.fps"],
                            "blurb": "LTX-2.5 distilled, two stages, dense attention."},
    "ltx25-distill-sol-nvfp4-taehv": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer/*", "latent_upsampler/*"]), "two_stage": True, "decoder": "taeltx2_3_wide",
                                      "label": "LTX-2.5 Draft (TAEHV)", "tasks": ["t2v", "i2v", "fl2v", "a2v"], "knobs": ["fv.fps"],
                                      "blurb": "LTX-2.5 distilled, two stages, decoded by the wide TAEHV (bf16 weights: NVFP4 is a Blackwell format)."},
    "ltx25-ref2v": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer/*", "latent_upsampler/*"]), "two_stage": True, "decoder": "vae",
                    "ic_lora": {"repo": "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", "allow": ["ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"], "file": "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"},
                    "knobs": ["fv.fps", "fv.reference_strength"],
                    "blurb": "LTX-2.5 with the Ingredients IC-LoRA: a reference sheet conditions stage 1 (the repo is gated: accept its terms on the Hub)."},
    "ltx25-a2v-guided": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer_full/*", "latent_upsampler/*", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"]),
                         "transformer_subfolder": "transformer_full", "two_stage": True, "decoder": "vae",
                         "stage2_lora": dict(LTX_BASE, allow=["ltx-2.5-22b-distilled-lora-450-bf16.safetensors"], file="ltx-2.5-22b-distilled-lora-450-bf16.safetensors"),
                         "guided": {"steps": 30, "cfg": 3.0, "stg": 1.0, "modality": 3.0, "rescale": 0.7},
                         "knobs": ["fv.fps", "fv.guidance"],
                         "blurb": "Audio-to-video: the dev transformer guided for 30 steps with the input audio frozen, then the distilled LoRA refines."},
    "ltx25-rs": {"kind": "ltx", "base": dict(LTX_BASE, allow=LTX_ALLOW + ["transformer/*"]), "two_stage": False, "decoder": "vae",
                 "label": "LTX-2.5 · 8 steps", "blurb": "LTX-2.5 distilled in one stage at the requested size (ltx-rs's recipe)."},
    # ---- Wan
    "fastwan22-ti2v-5b": {"kind": "wan", "sources": {"base": {"repo": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"}}, "ti2v": True,
                          "sampler": {"type": "dmd", "timesteps": [1000, 757, 522], "rule": "table", "shift": 5.0}, "decoder": "vae",
                          "blurb": "FastWan 2.2 TI2V 5B: 3 DMD steps, text or first frame."},
    "wan22-ti2v-5b": {"kind": "wan", "sources": {"base": WAN22_5B}, "ti2v": True,
                      "sampler": {"type": "scheduler", "steps": 50, "shift": 5.0, "guidance": 5.0, "sigmas": "wan_release"}, "decoder": "vae",
                      "knobs": ["fv.steps", "fv.guidance"], "text_device": "cpu",
                      "blurb": "Wan 2.2 TI2V 5B: UniPC, 50 steps, CFG 5, the release's sigma grid."},
    "fastwan22-ti2v-5b-taehv": {"kind": "wan", "sources": {"base": {"repo": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"}}, "ti2v": True,
                                "sampler": {"type": "dmd", "timesteps": [1000, 757, 522], "rule": "table", "shift": 5.0}, "decoder": "taew2_2",
                                "blurb": "FastWan 2.2 TI2V 5B, decoded by TAEHV (taew2_2)."},
    "wan14b-plug-4step": {"kind": "wan",
                          "sources": {"base": {"repo": "Wan-AI/Wan2.1-T2V-14B-Diffusers"},
                                      "few": {"repo": "Efficient-Large-Model/LongLive-Plug-Wan2.1-T2V-14B-few-step", "allow": ["generator_lora_lightx2v.safetensors"]},
                                      "cfg": {"repo": "Efficient-Large-Model/LongLive-Plug-Wan2.1-T2V-14B-cfg", "allow": ["adapter_model.safetensors", "adapter_config.json"]}},
                          "loras": [{"source": "few", "file": "generator_lora_lightx2v.safetensors", "scale": 1.0, "format": "merge"},
                                    {"source": "cfg", "file": "adapter_model.safetensors", "scale": 0.5, "format": "merge"}],
                          "sampler": {"type": "euler_distill", "timesteps": [1000, 750, 500, 250], "shift": 5.0}, "decoder": "vae",
                          "blurb": "Wan 2.1 14B with LongLive-Plug: few-step ×1.0 + CFG ×0.5 merged, 4 steps."},
    "fastwan21-1.3b": {"kind": "wan", "sources": {"base": {"repo": "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"}},
                       "sampler": {"type": "dmd", "timesteps": [1000, 757, 522], "rule": "table", "shift": 8.0}, "decoder": "vae",
                       "blurb": "FastWan 2.1 1.3B: 3 DMD steps, Wan VAE. Dense attention."},
    "sfwan21-1.3b": {"kind": "causal", "preset": "sfwan_clip", "base": WAN21_13B, "decoder": "taew2_1",
                     "transformer": {"type": "diffusers", "repo": "wlsaidhi/SFWan2.1-T2V-1.3B-Diffusers", "allow": ["transformer/*"]},
                     "blurb": "Self-Forcing Wan 2.1 as a short clip: block-causal rollout over a K/V cache."},
    "longlive-1.3b": {"kind": "causal", "preset": "longlive", "base": WAN21_13B, "decoder": "taew2_1",
                      "transformer": {"type": "release", "repo": "Efficient-Large-Model/LongLive-1.3B", "allow": ["models/longlive_base.pt", "models/lora.pt"], "file": "models/longlive_base.pt", "prefer": "longlive"},
                      "lora": {"repo": "Efficient-Large-Model/LongLive-1.3B", "allow": ["models/lora.pt"], "file": "models/lora.pt"},
                      "blurb": "LongLive 1.0 (CC BY-NC-SA 4.0, non-commercial) as a short clip."},
    "longlive2-rs": {"kind": "causal", "preset": "longlive2", "base": WAN22_5B, "decoder": "taew2_2",
                     "transformer": {"type": "release", "repo": "Efficient-Large-Model/LongLive-2.0-5B", "allow": ["model_bf16.pt"], "file": "model_bf16.pt", "prefer": "longlive"},
                     "label": "LongLive 2.0 · long video",
                     "blurb": "LongLive 2.0 (NVIDIA Open Model License): 8-frame blocks, UniPC 4 steps, shot cuts with pinned sinks."},
    "longlive-rs-1.0": {"kind": "causal", "preset": "longlive", "base": WAN21_13B, "decoder": "taew2_1",
                        "transformer": {"type": "release", "repo": "Efficient-Large-Model/LongLive-1.3B", "allow": ["models/longlive_base.pt", "models/lora.pt"], "file": "models/longlive_base.pt", "prefer": "longlive"},
                        "lora": {"repo": "Efficient-Large-Model/LongLive-1.3B", "allow": ["models/lora.pt"], "file": "models/lora.pt"},
                        "label": "LongLive 1.0 · long video",
                        "blurb": "LongLive 1.0 (CC BY-NC-SA 4.0, non-commercial): prompt switches with a K/V recache."},
}

# Knobs with a TPU meaning (the Studio's GPU-only ones are dropped).
KNOB_IDS = ["h3.steps", "fw.cache_frames", "fw.sink_frames", "fv.steps", "fv.guidance", "fv.fps", "fv.reference_strength"]


def main():
    studio = json.loads((ROOT / "catalog" / "studio-catalog.json").read_text())
    knobs = {}
    for k in KNOB_IDS:
        spec = {kk: vv for kk, vv in studio["knobs"][k].items() if kk not in ("cli", "field")}
        knobs[k] = spec
    knobs["h3.steps"]["help"] = "Forwards on the uniform Euler ladder."
    models = {}
    for mid, r in MODELS.items():
        r = copy.deepcopy(r)
        if r.get("text_layers") is None:
            r.pop("text_layers", None)
        models[mid] = r
    out = {"version": 1, "knobs": knobs, "models": models}
    (ROOT / "catalog" / "recipes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"recipes.json: {len(models)} models")


if __name__ == "__main__":
    main()
