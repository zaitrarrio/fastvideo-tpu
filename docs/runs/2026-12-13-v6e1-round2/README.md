# 2026-12-13: second TPU round, one v6e chip

- **Hardware and software:** as in round 1
  (`docs/runs/2026-12-13-v6e1-round1`): `v6e-1` on demand in
  asia-northeast1-b, torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54,
  diffusers 0.43.0.
- **Code:** branch `claude/intelligent-noether-7nyuxs` at b25299a (splash
  still on by default, except where the table says `FVTPU_SPLASH=0`); node
  `fvtpu-1797124057`, deleted itself at the end. Results:
  `gs://fastvideo-fast-video-517513/fastvideo-tpu/runs/20261213-0107-v6e1b/`.
- Hub revisions were not recorded (from round 3 on, `revisions.txt`).
- `pytest` on the VM: 125 passed. Checks as in round 1 (splash timings
  repeat within a few percent).

## Generations (seed 7, the fox prompt, two runs per process)

Warm = the second run in the same process (compiled, weights resident).

| model | frames, size | attention | first run total (load) | warm denoise | warm decode | warm total |
|---|---|---|---|---|---|---|
| `fastwan-1.3b` (3 steps, TAEHV) | 81, 832×480 | SDPA (`FVTPU_SPLASH=0`) | 190.1 s (142.3 s) | 2.84 s (0.945 s a step) | 0.28 s | 4.28 s |
| `fastwan21-1.3b` (3 steps, Wan VAE) | 81, 832×480 | splash | 68.0 s (14.1 s) | 4.47 s (1.47 s a step) | 4.40 s | 9.94 s |
| `sfwan21-1.3b` (7 blocks) | 81, 832×480 | splash | 114.6 s (84.8 s) | 10.8 s (1.54 s a block) | 0.34 s | 12.2 s |
| `longlive-1.3b` (7 blocks) | 81, 832×480 | splash | 85.5 s (57.4 s) | 9.58 s (1.37 s a block) | 0.28 s | 10.9 s |
| `history-forcing-1.3b` (14 blocks) | 165, 640×352 | splash | 98.7 s (66.4 s) | 10.9 s (0.78 s a block) | 0.28 s | 12.3 s |
| `longlive-rs-1.0` (20 blocks) | 237, 832×480 | splash | 68.7 s (15.7 s) | 27.3 s (1.36 s a block) | 0.80 s | 30.3 s |
| `fastwan22-ti2v-5b-taehv` | 121, 832×480 | splash | failed: the boot disk (97 GB) filled with the earlier models' Hub caches | | | |

- **Splash against SDPA on a real model:** the same FastWan job at
  832×480×81 took 1.47 s a step with splash (round 1) and 0.945 s with
  TorchTPU's SDPA, and the clips show the same scene. SDPA is the default
  since (`FVTPU_SPLASH=1` turns splash on).
- First-run load times include the Hub download (the text encoder and VAE
  were already cached for the later models) and release-checkpoint
  conversion; the first step or block includes compilation.
- Every clip that finished is clean: the fox in snow under birches,
  coherent through the clip, including the 165- and 237-frame causal
  rollouts (checked by eye on frame strips).
- The disk failure is fixed in `round.sh`: revisions are recorded after
  each model and the weight caches are dropped under 60 GB free.
- Peak HBM was not read.
