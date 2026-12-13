# 2026-12-13: first TPU round, one v6e chip

- **Hardware:** Cloud TPU `v6e-1` (one Trillium chip, 32 GB HBM), on demand,
  asia-northeast1-b. Host: 44 vCPUs, 172 GB RAM, Ubuntu 22.04 (kernel
  6.8.0-1015-gcp), TPU VM image `v2-alpha-tpuv6e`.
- **Software:** Python 3.13.18 (uv; the image's 3.10 cannot install
  diffusers 0.43.0), torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54,
  jax / jaxlib 0.12.1, diffusers 0.43.0, transformers 5.27.1; tcmalloc
  preloaded.
- **Code:** branch `claude/intelligent-noether-7nyuxs` at a7fe59a, run by
  `scripts/tpu/round.sh` (node `fvtpu-1797123350`, deleted itself at the
  end). Results: `gs://fastvideo-fast-video-517513/fastvideo-tpu/runs/20261213-0050-v6e1/`
  (`round.log`, `checks.jsonl`, `steps.txt`, `out/`).
- Hub revisions were not recorded in this round (the sources follow main).

## Checks

- `pytest` on the VM: 125 passed (CPU, tiny models).
- `checks.py device`: `torch.accelerator` sees one `tpu` device.
- `checks.py tiny_wan`: the tiny Wan DiT on the TPU, eager and
  `torch.compile(backend="tpu")`, max error 0.0087 against the f32 CPU run
  (bf16); compile 2.25 s, warm call 1 ms.
- `checks.py splash`: the Pallas splash kernel (`fvtpu/attention.py`) is
  correct (worst error 0.0069 against f32 CPU SDPA), but slower than
  TorchTPU's own SDPA at every shape except the smallest one:

  | (B, H, L, D) | splash | TorchTPU SDPA |
  |---|---|---|
  | 1, 12, 1024, 128 | 0.33 ms | 0.40 ms |
  | 1, 12, 1000, 128 (padded) | 0.52 ms | 0.33 ms |
  | 1, 24, 4680, 128 | 20.9 ms | 1.20 ms |
  | 1, 40, 32760, 128 | 137.8 ms | 74.4 ms |

  Both generations below ran with splash on (the default then).

## Generations (seed 7, the fox prompt in `round.sh`, two runs per process)

| model | size | first run | warm run |
|---|---|---|---|
| `fastwan-1.3b` (3 DMD steps, TAEHV) | 832×480×81 | load 152.8 s, steps 34.3 / 1.47 / 1.47 s, decode 10.8 s, total 203.6 s | denoise 4.42 s (1.47 s a step), decode 0.28 s, total 5.71 s |
| `self-forcing-1.3b` (14 blocks of 3 latent frames) | 832×480×165 | load 70.8 s, first block 7.0 s, then 1.36-1.66 s, decode 14.0 s, total 114.3 s | denoise 19.1 s (1.35-1.38 s a block), decode 0.56 s, total 21.4 s |

- The first run's extra time is compilation (`torch.compile` on the first
  step / block, the TAEHV decode) and the download / conversion in `load`.
- Both clips are clean: a red fox in snow under birches, the same scene
  through the clip (checked by eye on frame strips).
- The TAEHV decode runs in time chunks of 4 latent frames
  (`FVTPU_TAE_CHUNK`): the one-shot decode ran the chip out of HBM at
  832×480×81 in an earlier attempt.
- Peak HBM was not read.

## Earlier attempts the same day

- Spot v6e-1 in us-east1-d: preempted during setup.
- On-demand v6e-1: no quota in us-east1-d and us-central1-b; no capacity at
  times in us-east5-a/b, us-south1-a, europe-west4-a.
- `torch.tpu.is_available()` raised on torch 2.15 (internal in torch_tpu
  0.3.0): `runtime.py` probes through `torch.accelerator` since.
- Self-Forcing failed on meta RoPE buffers left by `init_empty_weights`;
  `convert.empty_params` keeps buffers real since.
