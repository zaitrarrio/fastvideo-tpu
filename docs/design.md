# Design

## The aim

Fast Video Studio TPU offers every model in FastVideo Studio's catalog, under
the same ids, tasks, sizes and frame grids, on Google Cloud TPUs. It is meant
to be a host the Studio can drive. On the GPU, the Studio runs Rust engines:
fastvideo-rs, h3-rs, fastwan-rs, ltx-rs and longlive-rs. Here, every model is
PyTorch on TorchTPU. The upstream implementations already exist in diffusers
0.43.0 (MiniMax-H3, LTX-2.5, Wan 2.1 / 2.2), so the work is in three places:
- what diffusers lacks: distilled schedules, adapters, causal rollouts;
- keeping the forward one static-shape graph for `torch.compile(backend="tpu")`;
- splitting the models over chips.

## TorchTPU

- The `"tpu"` device registers only when `torch_tpu` finds TPU hardware.
  `runtime.device()` probes for it; `FVTPU_DEVICE=cpu|tpu` forces the choice.
  Off a TPU, everything runs on the CPU in f32, which is how the tests run.
- `runtime.compile_module` wraps each DiT in `torch.compile(backend="tpu")`
  (`FVTPU_COMPILE=0` stays eager). Text encoders and VAEs stay eager: they
  run once per clip.
- Attention (`attention.py`): TorchTPU's SDPA by default (faster than splash
  on v6e at every studio shape measured, `docs/runs/2026-12-13-*`). With
  `FVTPU_SPLASH=1`, diffusers' `native` backend is wrapped: on a
  TPU tensor, a mask-free call goes to `torch.tpu.ops.splash_sdpa`, padded to
  multiples of 128 with a segment per real sequence and one for the padding.
  Every other call goes to the original backend unchanged.
- bf16 weights and activations, with the f32 islands diffusers keeps
  (`_keep_in_fp32_modules`, the VAEs where the pipelines ask for f32).

## Chips

- `FVTPU_PARALLEL=none`: one chip. A v5p chip (95 GB) or a v7 chip
  (Ironwood, 192 GB) holds any catalog model in bf16.
- `fsdp`: FSDP2 per transformer block over every rank. This lets a v6e-8
  (8 × 32 GB) hold the 22B LTX and the H3 DiTs.
- `cp`: diffusers' Ulysses context parallelism on top of `fsdp`.
- Under `torchrun`, `spmd.py` keeps the ranks in step. Rank 0 takes HTTP jobs
  and broadcasts each job's input over a gloo group. The other ranks run the
  same job and drop the result. Only rank 0 writes files.

None of this has run on a TPU yet. The open questions are listed in
`docs/runbook.md`.

## Engines

Each catalog model names its engine kind in `tpu.kind`. Engines are imported
lazily (`engines/__init__.py`). A worker holds one resident model and swaps
it when a job names another.

### `h3`: MiniMax-H3 and its students

diffusers has the model, the VAEs, the scheduler, Qwen3-VL conditioning and
the T2VA / FL2VA / Ref2VA workflows. The engine builds those workflows and
swaps blocks in by name (`patch_blocks`). It refuses a patch that would add a
block, because assigning an unknown key to `sub_blocks` adds a step silently.
The replacement blocks:
- `SigmaListSetTimestepsStep`: explicit sigma lists.
  - DMD rungs are shifted in f32 as in fastvideo-rs, then passed with
    `shift_provided_sigmas=False`.
  - LongLive-Plug knots are shifted by the scheduler.
- `SeededLoopSchedulerStep`: seeded re-noise (seed + 1, as h3-rs does).
- `pdd_denoiser`: FastH3 Omni's widened heads, fused per step with the PDD
  interval weights.
- `TaeH3VideoDecodeStep`: TAEH3 in place of the video VAE.

diffusers deep-copies blocks when it builds a pipeline. Anything the
replacement blocks need (the generator, the widened heads, the TAE) is passed
as a getter function, never as an object.

Adapters, all fused at load:
- PEFT, through `load_lora_weights`.
- LightX2V: the per-module `.alpha` tensors are dropped (alpha = rank).
- LongLive-Plug `.pt` files: `student_lora`.
- FastVideo `fastvideo-lora-v2`: pairs, then `.diff` / `.diff_b`, then
  `.set_weight`. The VSA gates are dropped under dense attention.

FastH3 Trim gets its rank-16 factorized AdaLN from `make_trim_transformer`.

### `ltx`: LTX-2.5

- `LTX2Pipeline` for one stage.
- Two stages:
  - Stage 1 runs at half size on sizes padded to multiples of 64.
  - The latent is upsampled ×2.
  - Stage 2 re-noises at σ 0.909375 and runs three steps.
  - The result is center-cropped back to the request.
- The distilled stage 1 uses ancestral Euler, with noise seeded `seed + 10000`.
- i2v and fl2v use `LTX2VideoCondition` (CRF 18).
- ref2v uses `LTX2InContextPipeline` with the Ingredients IC-LoRA on stage 1.
- a2v freezes the input audio's latents: clean tokens at audio timestep 0, and
  a frozen copy of the audio scheduler. The input waveform passes through to
  the output.
- The guided recipe runs ltx_core's 30-step sigmas with CFG, STG and modality
  guidance, then the distilled LoRA on stage 2.
- `ForwardPatch` routes conditioned tokens' timesteps as ltx_core does.

### `wan`: bidirectional Wan

diffusers' `WanPipeline` loads UMT5, the VAE and the DiT. The engine runs its
own loop so the DiT forward stays one graph:
- DMD students: the training table at the recipe's shift.
- LongLive-Plug's distilled Euler: warped timesteps.
- The diffusers UniPC scheduler, with the Wan release's double-shifted sigma
  grid (`wan_release_sigmas`).

TI2V clamps the first latent frame to the image latent. Adapters with
original Wan names go through `convert.merge_lora_state` (f32 merge,
per-module alpha, `.diff` deltas).

### `causal`: Self-Forcing family and LongLive

`causal.py` is a block-causal rollout over `WanTransformer3DModel`:
- A K/V ring with sinks.
- Per-block RoPE offsets, kept on the host so frame positions never retrace.
- DMD or UniPC per block.
- Shot plans per longlive-rs `script.rs`.

Prompt changes:
- LongLive 1.0 switches prompts with a recache.
- LongLive 2.0 cuts with `SCENE_CUT_PREFIX`, a pinned shot sink and a RoPE
  offset φ.
- The other models switch the prompt alone.

Release checkpoints (`.pt`) are converted to diffusers names by `convert.py`,
LoRAs merged in f32. The result is cached as safetensors under
`$FVTPU_CONVERT_CACHE`.

## Weights

A recipe names Hub sources (`repo`, `revision`, `allow`). `weights.resolve`
downloads only the allowed globs. `FVTPU_WEIGHTS=/dir` points at a local tree
instead, laid out as the Hub cache or `files/<name>`. TAEHV files come from
GitHub at pinned commits, checked by SHA-256. The Studio's quantized files
(MXFP8, NVFP4, INT8) are never used: they are GPU tensor-core formats, so
the bf16 trees are used instead.

## The catalog

- `scripts/make_recipes.py` writes `catalog/recipes.json`.
- `scripts/build_catalog.py` merges it with the Studio catalog
  (`catalog/studio-catalog.json` at `catalog/STUDIO_REV`) into
  `catalog/catalog.json`.

A Studio model without a recipe, or a recipe without a Studio model, is an
error. GPU-only knobs are dropped. Blurbs are the TPU build's own, because the
Studio's numbers were measured on GPUs. `tests/test_recipes.py` constructs
every model's engine, parses every source and builds every H3 workflow's
patched blocks, all without weights.
