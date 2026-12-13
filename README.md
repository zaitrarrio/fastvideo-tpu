# Fast Video Studio TPU

FastVideo Studio's model catalog in PyTorch on Google Cloud TPUs, through
[TorchTPU](https://docs.pytorch.org/tpu) (`torch_tpu`, the native `"tpu"`
device, `torch.compile(backend="tpu")`).

All 39 Studio models are in the catalog (`catalog/catalog.json`). Each one
runs on one of four engines built on diffusers 0.43.0:

| engine | models | built on |
|---|---|---|
| `h3` | MiniMax-H3, FastH3 V1 / V2 / Omni / Trim, LightX2V Turbo, LongLive-Plug, Pika-H3-Flex (24 models) | diffusers' MiniMax-H3 and Pika modular pipelines, plus replacement blocks |
| `ltx` | LTX-2.5 distilled (one and two stages), IC-LoRA reference, guided audio-to-video (6) | `LTX2Pipeline` / `LTX2ConditionPipeline` / `LTX2InContextPipeline` |
| `wan` | FastWan 2.1 / 2.2, Wan 2.2 TI2V 5B, Wan 2.1 14B + LongLive-Plug (6) | diffusers' Wan models, sampled by our own loop |
| `causal` | Self-Forcing, History Forcing, SFWan, LongLive 1.0 / 2.0 (6, including the long-video ones) | a block-causal K/V-cache rollout over `WanTransformer3DModel` |

What each model runs, and where it differs from the GPU build, is in
[`docs/models.md`](docs/models.md). Three Studio features have no TPU form:
- Open-H3 Regenerate 2K: listed, but refused with a reason.
- LTX extend / retake: not offered.
- The GPU-only speed recipes (MXFP8 / NVFP4 / INT8 weights, VSA / Sol sparse
  attention, FP8 attention): replaced by the bf16 weights and dense
  attention.

**Status:** everything is tested on the CPU with tiny random-weight models
(`pytest`). Ten wan / causal models have run on one Cloud TPU v6e chip on
real weights with clean clips (`docs/runs/2026-12-13-*`; for example FastWan
1.3B, 81 frames at 832×480, in 4.3 s warm). Every H3 model but
`regen-2k` (refused on TPU) has run on a v6e-8 with FSDP over eight chips,
each task it offers: 124 frames at 832×480 with audio in 19-75 s warm for
the few-step models, ~215 s for full-step H3 and 355 s for its ref2v
(`docs/runs/2026-12-13-v6e8-h3`), and all six LTX-2.5 models on a
v6e-8, every task they offer (`ltx25-rs` 121 frames at 832×480 with audio in
14 s warm; fl2v, i2v, a2v and ref2v around 17-33 s warm,
`docs/runs/2026-12-13-v6e8-ltx`). Per-model status is in
[`docs/models.md`](docs/models.md); `docs/runbook.md` describes a TPU round,
which costs money.

## Use

```sh
pip install -e .[test]                       # CPU: tests and tiny runs
pip install -e .[tpu] --extra-index-url https://download.pytorch.org/whl/cpu   # on a TPU VM

fvtpu models                                  # the catalog
fvtpu fetch fasth3-v2 --dry-run               # what a model downloads
fvtpu generate --model fasth3-v2 --prompt "a red fox in the snow" --out out/
fvtpu generate --model self-forcing-1.3b --shots shots.json --frames 321
FVTPU_TOKEN=... fvtpu serve --host 127.0.0.1 --port 8000   # the Studio's jobs API
```

`fvtpu serve` speaks the RunPod queue shape that the Studio Worker already
drives: `/run`, `/runsync`, `/status/<id>`, `/cancel/<id>`, `/files/<id>/<name>`.
Under `torchrun` one process runs per chip; FSDP shards the DiT, and rank 0
takes the HTTP jobs.

## Layout

- `fvtpu/`: the runtime and engines.
  - `runtime.py`: device, dtype, compile, FSDP.
  - `attention.py`: TorchTPU SDPA, optional splash.
  - `catalog.py`, `worker.py`, `server.py`, `spmd.py`, `cli.py`.
  - `engines/`: `h3`, `ltx`, `wan`, `causal`, `flow`.
  - `convert.py`: original Wan checkpoints and LoRAs to diffusers.
  - `tae.py`: TAEHV decoders.
- `catalog/`
  - `studio-catalog.json`: the Studio's catalog, copied at `STUDIO_REV`.
  - `recipes.json`: TPU recipes, written by `scripts/make_recipes.py`.
  - `catalog.json`: the merged catalog, written by `scripts/build_catalog.py`.
- `scripts/tpu/`: `vm.py` creates, inspects and reaps Cloud TPU VMs. `startup.sh` installs and serves.
- `docs/`: [design](docs/design.md), [models](docs/models.md), [runbook](docs/runbook.md).

## Licences

The code is Apache-2.0. Model weights carry their own licences:
- LongLive-1.3B: CC BY-NC-SA 4.0 (non-commercial).
- LongLive-2.0-5B: NVIDIA Open Model License.
- MiniMax-H3 and its adapters: the MiniMax H3 Community License.
- History Forcing's weights state no licence (evaluation only).
- LTX-2.5: the LTX-2 community license.

The vendored `fvtpu/third_party/taehv.py` is MIT (madebyollin/taehv).
