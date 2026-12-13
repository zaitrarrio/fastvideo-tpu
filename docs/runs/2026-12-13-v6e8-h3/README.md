# 2026-12-13: H3 on a v6e-8 (eight chips, FSDP)

- **Hardware:** Cloud TPU `v6e-8` (eight Trillium chips, 8 × 32 GB HBM, topology
  2×4×1), on demand, asia-northeast1-b. Host: 180 vCPUs, 1.4 TB RAM, 97 GB
  boot disk.
- **Software:** Python 3.13.18 (uv), torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu
  0.0.54, diffusers 0.43.0, transformers 5.27.1, peft 0.22, torchvision
  0.29.2+cpu.
- **Code:** branch `claude/intelligent-noether-7nyuxs` at 6b331de; node
  `fvtpu-1797132267`, deleted itself at the end. Results:
  `gs://fastvideo-fast-video-517513/fastvideo-tpu/runs/20261213-0324-v6e8/`.
- **Run:** `torchrun --nproc-per-node 8` (one process per chip, torch_tpu's
  launch variables exported first), `FVTPU_PARALLEL=fsdp`: FSDP2 over the
  H3 DiT's blocks and Qwen3-VL's layers, every other parameter-owning module
  its own unit; the VAEs replicated in f32. The weight caches were on a
  472 GB tmpfs.
- **Hub revisions:** `MiniMaxAI/MiniMax-H3` 42ed227ee7df40d41602854ae760620d6eb651fe,
  `lightx2v/Minimax-h3-Turbo` 3ec17a324ced54151364f24f8b5fb6bf7e26414f.

## Generation (seed 7, the fox prompt, two runs in one process)

| model | frames, size | first run (load) | warm total |
|---|---|---|---|
| `h3-turbo4` (LightX2V FL2V Turbo v1.0 fused, 4 forwards, TAE off: the H3 VAE) | 124 at 24 fps, 832×480, with audio | 461.6 s (load 406.3 s: ~144 GB fetched, sharded) | 29.2 s (pipeline 28.3 s, mux 0.7 s) |

- The clip is clean: a red fox walking through snow between birches, sharp,
  the same animal throughout; the audio track is AAC at 32 kHz, 5.2 s
  (mean −32 dB, peak −17 dB: quiet ambience, not listened to).
- The engine reports the pipeline as one span (text encoding, 4 forwards,
  video and audio decode); no per-step numbers yet.
- Peak HBM was not read.

## What it took (rounds 4-8, the same day)

1. `torchrun` needs torch_tpu's launch variables exported
   (`python -m torch.tpu.distributed` prints them without `export`).
2. The H3 base repo is 355 GB: fetched component by component
   (`weights.resolve_parts`, ~144 GB for T2VA), the caches on a tmpfs (the
   boot disk is 97 GB).
3. `peft` (adapter fusing) and `torchvision` (Qwen3-VL's video processor).
4. FSDP from the host: `runtime.place` moved the whole model to each chip
   before sharding (out of HBM), and only top-level block lists were sharded.
5. diffusers calls Qwen3-VL's embedding past the root module, so every
   parameter-owning module outside the block stacks is its own FSDP unit.
6. Eight ranks downloading at once drew 429s from the Hub: rank 0 downloads,
   the others wait at a barrier.
