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
- Seed 7, the fox prompt, two runs per process; the table gives the second
  (warm) run. Runs `20261213-0424-ltx` (code 1dcd8b1, connectors
  replicated: `ltx25-rs`) and `20261213-0521-ltx` (code ccf3676, connectors
  sharded: the two distilled models).

## Results (Gemma on the host CPU, `FVTPU_TEXT_DEVICE=cpu`)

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
3. Gemma sharded on the chips: its encode left ~20 GB of gathered layers
   allocated (30.8 GB after one encode, a sync after every layer did not
   help), so the DiT ran out of HBM. On the host CPU an encode takes
   ~127-131 s.
4. The connectors (6.3 GB) were copied onto every chip; now sharded.
