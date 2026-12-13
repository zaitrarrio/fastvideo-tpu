# 2026-12-13: rounds 3 and 5, the 5B models on one v6e chip

- **Hardware and software:** as in round 1 (`v6e-1`, 32 GB HBM, on demand,
  asia-northeast1-b; torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54,
  diffusers 0.43.0). TorchTPU's SDPA (splash off) in both rounds.
- **Round 3:** code at f383f62, node `fvtpu-1797125378`, results
  `gs://fastvideo-fast-video-517513/fastvideo-tpu/runs/20261213-0129-v6e1c/`.
- **Round 5:** code at eae6f99 (VAE tiling, `FVTPU_TEXT_DEVICE`), node
  `fvtpu-1797126716`, results `…/runs/20261213-0151-v6e1d/`.
- Both nodes deleted themselves at the end.
- Hub revisions (`revisions.txt`):
  - `Wan-AI/Wan2.2-TI2V-5B-Diffusers` b8fff7315c768468a5333511427288870b2e9635
  - `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` 3e187042a324f6f5fb68fd22110a78725253de8f
  - `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` 0fad780a534b6463e45facd96134c9f345acfa5b
  - `gdhe17/Self-Forcing` 2f8b779212da279d212c22a509b66ad6552f350e
  - `Efficient-Large-Model/LongLive-2.0-5B` 8521079b863720a57c1a8d9b19c8d9e6ccb04c0f

## Generations (seed 7, the fox prompt, two runs per process)

| model | frames, size | first run total (load) | warm denoise | warm decode | warm total |
|---|---|---|---|---|---|
| `fastwan22-ti2v-5b-taehv` (3 steps, TAEHV) | 121, 832×480 | 157.3 s (102.1 s) | 1.39 s (0.46 s a step) | 0.13 s | 2.74 s |
| `fastwan22-ti2v-5b` (3 steps, Wan 2.2 VAE, tiled) | 121, 1280×704 | 201.2 s (103.0 s) | 5.33 s (1.77 s a step) | 33.1 s | 41.1 s |
| `wan22-ti2v-5b` (UniPC 50 steps, CFG 5, UMT5 on the host) | 49, 1280×704 | 209.5 s (84.6 s) | 44.7 s (0.89 s a step) | 10.9 s | 61.5 s (encode 4.7 s) |
| `self-forcing-1.3b` (14 blocks) | 165, 832×480 | 194.4 s (151.8 s) | 18.9 s (1.35 s a block) | 0.56 s | 21.2 s |

- `self-forcing-1.3b` matches round 1 (1.36 s a block with splash on): the
  causal rollout's cached attention has query and key lengths that differ, so
  it never took the splash path.
- Every clip that finished is clean (frame strips): the 5B clips are the
  sharpest of the day.

## Failures and what changed

- `fastwan22-ti2v-5b` (round 3): out of HBM in the Wan 2.2 VAE's one-shot f32
  decode (`float32[4, 512, 352, 640]`). Since: spatial tiling on TPU
  (`runtime.vae_tiling`, `FVTPU_VAE_TILING=0` turns it off); round 5 ran it.
  The tiled decode is slow (33 s against 5.3 s of denoising): the next thing
  to look at.
- `wan22-ti2v-5b` (round 3): out of HBM on the first CFG step with UMT5
  (11 GB in bf16) resident on the chip. Round 5 ran it with
  `FVTPU_TEXT_DEVICE=cpu`; the recipe now sets `text_device: cpu`.
- `longlive2-rs` (round 3, 125 frames at 1280×704): out of HBM in the DiT.
  Its K/V cache (cache 32 + block 8 latent frames × 3520 tokens × 30 layers,
  K and V, bf16) is about 52 GB: it needs a bigger chip (v5p, 95 GB) or the
  cache sharded across chips. Not run.
- Peak HBM was not read.
