# CLAUDE.md: fastvideo-tpu

State and invariants only; the reasoning is in `docs/design.md`.

## What this is

- Fast Video Studio TPU: every FastVideo Studio model (39 ids, same tasks,
  sizes and grids) in PyTorch on Cloud TPUs through TorchTPU
  (`torch_tpu` 0.3.0, torch 2.15, `torch.compile(backend="tpu")`).
- Upstream models come from diffusers 0.43.0. Four engines:
  - `h3`: modular MiniMax-H3 / Pika blocks with replacement blocks.
  - `ltx`: the LTX2 pipelines.
  - `wan`: diffusers parts with our own sampling loop.
  - `causal`: the block-causal K/V rollout in `fvtpu/causal.py`.

## The catalog

- `catalog/catalog.json` is built by `scripts/build_catalog.py` from:
  - `catalog/studio-catalog.json` (the Studio's catalog, commit in `STUDIO_REV`);
  - `catalog/recipes.json`, written by `scripts/make_recipes.py`.
- Edit the script, then run both. Studio models and recipes are one for one.
- GPU-only knobs are dropped.
- Blurbs are ours, never the Studio's GPU numbers.
- `tests/test_recipes.py` builds every model's engine and every H3 workflow's
  patched blocks without weights.

## H3 block patches

- Blocks are swapped by name (`patch_blocks`). Never assign an unknown
  `sub_blocks` key: that adds a step.
- diffusers deep-copies blocks. State they need (generator, PDD heads, TAE)
  goes in as getter functions.

## Deviations from the GPU build

Listed per model in `docs/models.md`; change them only together with that
file.
- Dense attention (TorchTPU SDPA; splash with `FVTPU_SPLASH=1`) instead of
  VSA / Sol / INT8 / FP8.
- bf16 trees instead of MXFP8 / NVFP4 / INT8.
- FastH3 Preview's dense-datafree adapter for the vsa-datafree ids.
- H3 frames 124-345 (diffusers' 5-15 s check); 480×288 for 480×272.
- regen-2k is refused.
- LTX extend / retake are not offered.

## Weights

- Hub sources with `allow` globs; full 40-character revisions only (the test
  enforces it).
- `FVTPU_WEIGHTS` points at a local tree.
- The TAEHV files are pinned GitHub commits checked by SHA-256.
- Release `.pt` checkpoints convert through `convert.py`: restricted
  `torch.load(weights_only=True)`, f32 LoRA merges, cached as safetensors.
- Large downloads need the owner's approval.

## TPU runs and claims

- Ten wan / causal models have run on one v6e chip on real weights
  (`docs/runs/2026-12-13-*`); every h3 model but `regen-2k`
  (refused) and all six ltx models, every task, on a v6e-8 (FSDP over eight
  chips; `docs/runs/2026-12-13-v6e8-h3`, `docs/runs/2026-12-13-v6e8-ltx`).
- H3 on FSDP: a workflow needing an unloaded transformer partition evicts
  the loaded pipelines (two 66 GB transformers do not fit); odd-dtype
  submodules (Trim's float16 factors) are FSDP units of their own; PDD heads
  are copied into DTensors with `_copy_into`.
- LTX conditions (first frame, appended keyframes) stay clean under the
  ancestral sampler: the scheduler gets the condition pipeline's mask
  (`capture_condition_mask`); without it fl2v's last frames melt.
- Engines generate under `no_grad` (the worker). Gemma: sharded on several
  chips, streamed from the host on one (`text_device`).
- TPU VMs cost money: create one only with the owner's approval, always with
  `--hours` (the deadline label + startup `shutdown`), and delete it when
  done (`vm.py delete` / `reap`).
- No speed or memory claim without a run recorded under `docs/runs/`
  (hardware, chips, versions).

## Security

- `fvtpu serve` binds 127.0.0.1.
- Bearer token at least 24 characters, compared in constant time; read from
  VM metadata, never written into scripts.
- Media by path only from the local CLI.
- Never log URL query strings or tokens.

## Licences

- LongLive-1.3B: CC BY-NC-SA 4.0.
- LongLive-2.0: NVIDIA Open Model License.
- History Forcing: no licence (evaluation only).
- MiniMax-H3: its community license.

## Tests

`python -m pytest -q` (CPU, tiny models, no network).
