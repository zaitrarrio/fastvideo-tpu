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

## Every H3 workflow (the same day, rounds `h3a` to `h3g`)

Runs `20261213-1013-h3a`, `-1108-h3b`, `-1212-h3c`, `-1230-h3d`, `-1248-h3e`,
`-1320-h3f`, `-1325-h3g` under `gs://fastvideo-fast-video-517513/fastvideo-tpu/runs/`;
code from 79918cd (h3a) to b86c848 (h3g); the same v6e-8 setup as above,
`lightx2v/Minimax-h3-Turbo` now at ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e.
124 frames at 832×480 with audio, seed 7, the fox prompt; image inputs from
`scripts/tpu/assets/` (`first.jpg` / `last.jpg`: the first and last frames
of an LTX fox clip; `ref-fox.jpg`: a 512×512 crop of it). First run includes
loading (weights fetched to a tmpfs and sharded); warm is the second run in
the same process.

| model | task | first run | warm total |
|---|---|---|---|
| `fasth3-v1` | t2v | 247.4 s | 28.7 s |
| `fasth3-v2` | t2v | 396.4 s | 45.9 s |
| `fasth3-v2-nvfp4` (bf16 here) | t2v | 96.8 s | 45.2 s |
| `fasth3-4step-vsa` (dense here) | t2v | 213.6 s | 28.6 s |
| `fasth3-4step-vsa-480p-taeh3` | t2v | 211.9 s | 19.0 s |
| `fasth3-trim` | t2v | 311.9 s | 33.0 s |
| `fasth3-trim-nvfp4` (bf16 here) | t2v | 179.3 s | 33.0 s |
| `h3` (full steps, CFG) | t2v | 261.5 s | 214.5 s |
| `h3` | ref2v | 870.7 s | 357.3 s |
| `h3-cfg` | t2v | 303.3 s | 214.1 s |
| `h3-plug4` | t2v | 445.2 s | 28.8 s |
| `h3-plug4` | ref2v | 411.8 s | 45.8 s |
| `h3-turbo8` | t2v | 497.4 s | 45.5 s |
| `h3-turbo4` | fl2v | 236.0 s | 32.5 s |
| `h3-lightx2v-turbo` | i2v | 213.2 s | 30.0 s |
| `sol-h3` (dense here) | fl2v | 218.8 s | 32.4 s |
| `h3-turbo4-ref` | ref2v | 399.7 s | 44.9 s |
| `h3-turbo8-ref` | ref2v | 249.8 s | 72.1 s |
| `h3-ref2v-turbo` | ref2v | 183.2 s | 44.5 s |
| `h3-ref2v-max` | ref2v | 405.7 s | 355.3 s |
| `fasth3-omni` | ref2v | 176.2 s | 75.2 s |
| `pika-flex` | fl2v | 419.0 s | 42.3 s |
| `pika-flex` | ref2v | in progress (`h3g`) | |

- Every clip is clean (frame strips at frames 0, 40, 80, 123): the fox in
  snow between birches; the image- and reference-conditioned ones in the
  sunset scene of their inputs, the last frame of fl2v included. Audio not
  listened to.
- `h3` ref2v's first run includes loading t2va, evicting it and loading
  transformer_ref (below).
- The nvfp4 / VSA / SOL ids run bf16 dense weights here (`docs/models.md`),
  so they match their dense siblings' speed.
- With `h3-turbo4` above, every H3 model in the catalog has run except
  `regen-2k`, which is refused on TPU.

What each first failure needed:

1. Workflows of one model loaded the 66 GB transformer twice (fl2v / i2v
   after t2v): they share loaded components (79918cd).
2. `h3-turbo8`: the Turbo revision lacked the 8-step file; pinned to
   ff0edf44.
3. ref2va's `transformer_ref` next to t2va's `transformer` ran out of HBM
   (`h3`, `h3-plug4`): a workflow needing an unloaded transformer evicts the
   loaded pipelines (cbdb788). Switching between t2v and ref2v reloads.
4. `fasth3-omni`: the fused PDD heads are copied into `proj_out` each step;
   under FSDP that is a DTensor (47672c7).
5. `fasth3-trim*`: the float16 AdaLN factors were cast to bf16 in
   `norm_out` (be29c7c); odd-dtype submodules get FSDP units of their own
   (ed820d2).
6. `pika-flex`: the full 64-layer Qwen3-VL left no HBM for the VAE decode;
   it keeps 51 layers like every H3 recipe, the same `hidden_states[50]`
   (8448cf2). Its ref2v needs Pika's own reference classes (b86c848).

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
