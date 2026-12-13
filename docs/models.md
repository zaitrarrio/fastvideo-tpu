# Models

Every FastVideo Studio model by id, as `catalog/recipes.json` runs it on TPU.

**Status:**
- Every recipe parses and builds its pipeline blocks (`tests/test_recipes.py`).
- Each engine's paths run end to end on tiny random-weight models on the CPU.
- On one v6e chip (32 GB HBM), real weights, 2026-12-13
  (`docs/runs/2026-12-13-*`), clean clips and warm timings:
  - wan: `fastwan-1.3b`, `fastwan21-1.3b`, `fastwan22-ti2v-5b`,
    `fastwan22-ti2v-5b-taehv`, `wan22-ti2v-5b`;
  - causal: `self-forcing-1.3b`, `history-forcing-1.3b`, `sfwan21-1.3b`,
    `longlive-1.3b`, `longlive-rs-1.0`.
- `longlive2-rs` does not fit one v6e chip: its K/V cache is ~52 GB at
  1280×704 (a v5p chip, or the cache sharded across chips).
- Every h3 model except `regen-2k` (refused) ran on a v6e-8 (FSDP over
  eight chips), each task it offers: 124 frames at 832×480 with audio, clean
  (`docs/runs/2026-12-13-v6e8-h3`; few-step models 19-75 s warm, `h3` /
  `h3-cfg` ~215 s, `h3` ref2v and `h3-ref2v-max` ~355 s). Switching a
  loaded model between t2v / fl2v and ref2v reloads the transformer (the two
  partitions do not fit HBM together).
- All six ltx models ran on a v6e-8, every task they offer (t2v, i2v,
  fl2v, a2v, ref2v), clean (`docs/runs/2026-12-13-v6e8-ltx`; `ltx25-rs`
  14.0 s warm with Gemma sharded, the distilled two-stage models 17-20 s,
  `ltx25-ref2v` 33 s, `ltx25-a2v-guided` 128 s). Gemma 3 12B is sharded on several chips and streamed from the host on
  one (`text_device` "tpu" / "stream" / "cpu"). `Lightricks/LTX-2.5-Diffusers` is
  gated: rounds read it from a GCS mirror (`scripts/tpu/mirror.py`,
  `vm.py --mirror`), SHA-256 checked against the Hub's LFS ids.
- Peak HBM has not been read on any run.

Revisions:
- Pinned: MiniMax-H3 `42ed227e…`, LightX2V Turbo `3ec17a32…`, LTX-2.5 `426936f8…`.
- Every other source follows its repo's main branch until a TPU round records
  the commit it used.

## Common deviations from the GPU build

- **Attention:** dense attention everywhere (TorchTPU SDPA; splash with `FVTPU_SPLASH=1`). VSA, Sol,
  INT8 Q·Kᵀ and FP8 P·V have no TPU kernels. FastH3's VSA gate tensors are
  dropped.
- **Weights:** bf16 trees. The Studio's MXFP8 / NVFP4 / INT8 files are GPU
  formats. The `-nvfp4` ids run the bf16 network they were quantized from.
- **Prompt expansion:** no prompt expansion (`expand.prompt`).
- **Upscaling and tables:** no Real-ESRGAN upscale, no AdaLN tables (they only
  save time on the GPU).
- **H3 frame counts:** 124-345 frames. diffusers' H3 workflows refuse clips
  shorter than 5 s or longer than 15 s, which rules out the Studio's 107 and
  362.
- **H3 sizes:** 480×272 becomes 480×288, because the H3 VAE needs multiples
  of 32.

## H3 (`h3` engine; base `MiniMaxAI/MiniMax-H3`, shifts 12 / 3 unless noted)

| id | tasks | TPU recipe | notes |
|---|---|---|---|
| `h3` | t2v fl2v ref2v | uniform ladder, Steps knob (49 forwards) | |
| `h3-cfg` | t2v fl2v | + LongLive-Plug CFG adapter (PEFT), uniform 49 | |
| `h3-plug4` | t2v fl2v ref2v | + LongLive-Plug few-step `generator_lora.pt`; re-noise at knots 1000/750/500/250 | adapter on `transformer_ref` for ref2v: UNVERIFIED that it suits it |
| `h3-turbo4` | t2v fl2v | + LightX2V FL2V 4-step v1.0; 4 forwards; shift 6 / 3 | |
| `h3-turbo8` | t2v fl2v | + LightX2V FL2V 8-step v1.2 (`.alpha` stripped); 8 forwards | |
| `h3-turbo4-ref`, `h3-ref2v-turbo` | ref2v | + LightX2V Ref2V 4-step v0.1 on `transformer_ref`; 4 forwards | |
| `h3-turbo8-ref` | ref2v | + LightX2V Ref2V 8-step v1.0; 8 forwards | |
| `h3-lightx2v-turbo` | t2v i2v fl2v | + LightX2V FL2V 4-step v1.2 (alpha 8); 4 forwards; shift 6 / 3 | |
| `h3-ref2v-max` | ref2v | base, uniform 49 | |
| `fasth3-v2`, `fasth3-v2-nvfp4` | t2v | `FastVideo/FastVideo-FastH3-8-Step-V2` tree; DMD rungs 999…125; shift 10 / 3 | dense, not VSA 0.8 |
| `fasth3-v1` | t2v | + FastH3 Preview v1 LoRA; DMD rungs 999/749/500/250 | **dense-datafree adapter, not the catalog's vsa-datafree** (the VSA adapter replaces attention gates dense SDPA lacks) |
| `fasth3-4step-vsa`, `sol-h3` | t2v i2v fl2v | + FastH3 Preview v1 dense-datafree; uniform 4 forwards | both ids run the same recipe on TPU |
| `fasth3-4step-vsa-480p-taeh3` | t2v i2v fl2v | as above, 480p sizes, decoded by TAEH3 | TAEH3 takes the denoiser's latents before `latents_mean` / `latents_std`, as fastvideo-rs does |
| `fasth3-omni` | ref2v | `FastVideo-FastH3-Omni-8-Step-V1` `transformer_ref` (widened PDD heads); 8 forwards, heads fused per step | the heads' storage layout follows h3-rs's reader, UNVERIFIED on the real file |
| `fasth3-trim`, `fasth3-trim-nvfp4` | t2v | `FastVideo-FastH3-Trim-8-Step` (42 blocks, rank-16 factorized AdaLN in fp16, its own VAE); V2's rungs | bf16 tree, not the NVFP4 ComfyUI file. fastvideo-rs rounds `norm_out`'s 1+scale to bf16; upstream (and this build) keeps fp16 |
| `pika-flex` | fl2v ref2v | `Pika-Labs/Pika-H3-Flex` modular blocks + the workflow's adapter; its own 6-step re-noised list | the Pika repo's index points at Hub components it downloads itself (unpinned) |
| `regen-2k` | regen2k | **refused** | no diffusers pipeline for Open-H3 Regenerate 2K's latent upscaler, sharp-curve branches and fast decoder; porting them is open work |

## LTX-2.5 (`ltx` engine; `Lightricks/LTX-2.5-Diffusers` @ 426936f8)

| id | tasks | TPU recipe | notes |
|---|---|---|---|
| `ltx25-distill-sol` | t2v i2v fl2v a2v | two stages (8 + 3 steps), VAE | dense, not Sol sparse attention |
| `ltx25-distill-dense` | t2v i2v fl2v | two stages, VAE | |
| `ltx25-distill-sol-nvfp4-taehv` | t2v i2v fl2v a2v | two stages, wide TAEHV decoder (`taeltx2_3_wide`) | bf16 |
| `ltx25-ref2v` | ref2v | two stages, Ingredients IC-LoRA on stage 1 | gated repo |
| `ltx25-a2v-guided` | a2v | `transformer_full`, 30 guided steps, then the distilled LoRA on stage 2 | |
| `ltx25-rs` | t2v | one stage at the requested size | |

Extend and retake are not offered: they need ltx_core's temporal region masks,
which are not ported. Two-stage sizes are padded to multiples of 64, then
center-cropped. That the GPU build crops at the center is UNVERIFIED. fl2v's
last image is placed at the last latent frame (`index=-1`, pixel 8·(T−1)−7).

## Wan (`wan` engine)

| id | tasks | TPU recipe |
|---|---|---|
| `fastwan-1.3b` | t2v | FastWan 2.1 1.3B, DMD 1000/757/522 at shift 8, TAEHV `taew2_1` |
| `fastwan21-1.3b` | t2v | the same, Wan VAE |
| `fastwan22-ti2v-5b` | t2v i2v | FastWan 2.2 TI2V 5B FullAttn, DMD 1000/757/522 at shift 5, Wan VAE |
| `fastwan22-ti2v-5b-taehv` | t2v i2v | the same, TAEHV `taew2_2` |
| `wan22-ti2v-5b` | t2v i2v | Wan 2.2 TI2V 5B, UniPC 50 steps, CFG 5, the release's double-shifted sigmas; Steps / Guidance knobs |
| `wan14b-plug-4step` | t2v | Wan 2.1 14B + LongLive-Plug few-step ×1.0 + CFG ×0.5 (f32 merge), distilled Euler 1000/750/500/250 at shift 5 |

The GPU build's VSA on FastWan is dense here.

## Causal (`causal` engine)

| id | tasks | TPU recipe |
|---|---|---|
| `self-forcing-1.3b` | long | `gdhe17/Self-Forcing` `self_forcing_dmd.pt` (EMA), 3-frame blocks, cache 12, sink 3; cache / sink knobs |
| `history-forcing-1.3b` | long | `xzxxntxdy/History-Forcing` `dmd/model.pt` (EMA). The weights state no licence (evaluation only) |
| `sfwan21-1.3b` | t2v | `wlsaidhi/SFWan2.1-T2V-1.3B-Diffusers`, one clip |
| `longlive-1.3b` | t2v | LongLive 1.0 base + LoRA (merged), one clip. CC BY-NC-SA 4.0 |
| `longlive-rs-1.0` | long | LongLive 1.0, prompt switches with recache |
| `longlive2-rs` | long | LongLive 2.0 `model_bf16.pt` on Wan 2.2 TI2V 5B, 8-frame blocks, UniPC 4 steps, cuts with pinned shot sinks. NVIDIA Open Model License |

longlive-rs's `ll.weights` (NVFP4 / MXFP8) and `ll.attn8` knobs are dropped.
Anchor memory and memory pictures are not in this build.
