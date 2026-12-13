# 2026-12-13: LTX-2.5 on a v6e-8 (eight chips, FSDP)

- **Hardware:** Cloud TPU `v6e-8` (8 × 32 GB HBM, 2×4), on demand,
  asia-northeast1-b; host 180 vCPUs, 1.4 TB RAM.
- **Software:** Python 3.13, torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54,
  diffusers 0.43.0, transformers 5.27.1.
- **Weights:** `Lightricks/LTX-2.5-Diffusers` 426936f8b22dc28e4def61e515478b0b7e4a53cc,
  read from the GCS mirror (`scripts/tpu/mirror.py`, 46 files, 153.4 GB,
  SHA-256 checked against the Hub's LFS ids) into a tmpfs (copy 133-140 s).
- **Run:** `torchrun --nproc-per-node 8`, `FVTPU_PARALLEL=fsdp`: the DiT and
  the text connectors sharded; the video / audio VAEs and the vocoder
  replicated; Gemma 3 12B (the text encoder) as noted per row.
- Seed 7, the fox prompt, two runs per process; the tables give the second
  (warm) run. Host-CPU runs `20261213-0424-ltx` (code 1dcd8b1, connectors
  replicated: `ltx25-rs`) and `20261213-0521-ltx` (code ccf3676, connectors
  sharded: the two distilled models).

## Results (round 8: run `20261213-0622-ltx`, code 74fec72)

Every generation under `no_grad`; Gemma streamed layer by layer from the
host (`text_device` "stream") unless marked sharded (FSDP over the chips,
now the default on several chips).

| model | output | Gemma | warm total | encode | denoise | first run (load) |
|---|---|---|---|---|---|---|
| `ltx25-rs` (one stage, 8 steps, the VAE) | 121 frames 832×480, 48 kHz audio | sharded | 14.0 s | 0.66 s | 12.4 s | 51.8 s (26.0 s) |
| `ltx25-rs` | same | streamed | 28.0 s | 6.6 s | 20.5 s | 84.8 s (21.3 s) |
| `ltx25-distill-sol-nvfp4-taehv` (two stages, TAEHV, dense bf16 for SOL / NVFP4) | 121 frames 832×480, audio | streamed | 22.7 s | 5.8 s | 15.4 s | 81.0 s (19.5 s) |
| `ltx25-distill-dense` (two stages, 8 + 3 steps, ×2 upsampler) | 121 frames 1280×704, audio | streamed | 37.0 s | 5.5 s | 29.8 s | 90.8 s (20.2 s) |

- All clips are clean: the fox trotting through snow between birches at
  sunset, the camera tracking it; the same scene as the host-CPU runs below.
  Audio present (mean −23 to −26 dB, peak −7 to −11 dB; not listened to).
- `denoise_s` is synced; the per-step times in the JSON are not device times
  (TorchTPU runs work lazily and the steps are not synced).
- Memory (rank 0): 9.5 GB allocated after loading with Gemma streamed;
  the two-stage 1280×704 job peaked at the chip's 32 GB in round 6.
- The distilled models with Gemma sharded have not been timed.

## Every task (round B: run `20261213-1018-ltxb`; round D: run `20261213-1152-ltxd`, code 6fb408f)

Gemma streamed; 121 frames unless noted; the inputs are `scripts/tpu/assets/`
(the first and last frames of the `ltx25-rs` fox clip, a 512×512 crop of the
fox, 5 s of 24 kHz audio). Warm totals:

| model | task | output | warm total | first run | round |
|---|---|---|---|---|---|
| `ltx25-distill-sol` | t2v | 832×480, audio | 18.25 s | 93.9 s | B |
| `ltx25-distill-sol` | a2v | 97 frames 832×480 | 17.11 s | | B |
| `ltx25-distill-dense` | i2v | 832×480 | 19.48 s | | B |
| `ltx25-ref2v` (Ingredients IC-LoRA) | ref2v | 1280×720 | 33.33 s | | B |
| `ltx25-a2v-guided` (30 guided steps) | a2v | 97 frames 832×480 | 127.89 s | 223 s | B |
| `ltx25-distill-sol-nvfp4-taehv` | fl2v | 832×480 | 19.59 s | 111.6 s | D |
| `ltx25-distill-dense` | fl2v | 832×480 | 19.88 s | 76.4 s | D |
| `ltx25-distill-sol` | fl2v | 832×480 | 19.86 s | 71.3 s | D |
| `ltx25-distill-sol` | i2v | 832×480 | 19.49 s | 97.9 s | D |

- Every clip is clean (frame strips checked, the last frames of fl2v
  included). Audio mean −23 to −28 dB (not listened to).
- fl2v in round B (and in the diagnosis round C, `20261213-1050-ltxc`)
  melted from about frame 104 on into a noisy texture of leaves and
  branches, with either decoder and with or without the keyframe in stage 2.
  The cause: stage 1's euler-ancestral step re-noised the condition tokens
  (the first frame and the appended last-frame keyframe) that the
  transformer is told are clean. ltx_core blends the condition back in after
  every step (`post_process_latent`); the scheduler now does too (6fb408f).

## Earlier: Gemma on the host CPU (rounds 4 and 6, `FVTPU_TEXT_DEVICE=cpu`)


| model | output | warm total | of which the Gemma encode |
|---|---|---|---|
| `ltx25-rs` (one stage, 8 steps, the VAE) | 121 frames 832×480, 48 kHz audio | 144.3 s | 129.3 s |
| `ltx25-distill-dense` (two stages, 8 + 3 steps, ×2 upsampler) | 121 frames 1280×704, audio | 154.6 s | 126.6 s |
| `ltx25-distill-sol-nvfp4-taehv` (two stages, TAEHV decode, dense bf16 for SOL / NVFP4) | 121 frames 832×480, audio | 147.6 s | 126.3 s |

- All three clips are clean: the fox trotting through snow between birches
  at sunset, the camera tracking it. Audio is present (mean −23 to −26 dB,
  peak −7 to −11 dB; not listened to).
- What is not the encode: ~15-28 s. The per-step times in the JSON are not
  device times (TorchTPU runs eagerly-issued work lazily; the steps are not
  synced), so no per-step claim.
- Memory (rank 0, `torch.accelerator.memory_stats`): 7.4 GB allocated after
  loading with the connectors sharded; the two-stage 1280×704 job peaked at
  32.3 GB allocated (the chip's whole HBM).
- The first `ltx25-distill-sol-nvfp4-taehv` run failed: eight ranks raced
  on downloading `taeltx2_3_wide.safetensors` (fixed: rank 0 fetches first).

## What it took

1. Gemma ties `lm_head` to its embedding: FSDP2 refuses a parameter in two
   groups (`_tied_groups` shards them as one unit).
2. diffusers' `apply_split_rotary_emb` ends in a `reshape` of a transposed
   tensor that TorchTPU's compiler lowers as a `view` (a contiguous copy,
   `ltx.split_rotary_emb`).
3. The prompt encode ran with autograd on (diffusers' `encode_prompt`
   is called directly, outside the pipeline's `no_grad`): the embeddings
   kept Gemma's graph alive, ~20 GB per chip after one encode (30.8 GB in
   all, sharded or streamed alike), and the DiT ran out of HBM. The worker
   now runs every generation under `no_grad`. On the host CPU an encode
   takes ~127-131 s.
4. The connectors (6.3 GB) were copied onto every chip; now sharded.
