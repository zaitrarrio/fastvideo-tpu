# Runbook

## Tests (any machine)

```sh
python3 -m venv .venv && .venv/bin/pip install -e .[test]
.venv/bin/python -m pytest -q
```

The tests run every engine on tiny random-weight models on the CPU. They also
check the repo catalog and every recipe (`tests/test_recipes.py`). They need
no weights and no network: the TAEHV and diffusers tiny models are built in
place.

## After a catalog change

```sh
python3 scripts/make_recipes.py            # recipes.json from the table in the script
python3 scripts/build_catalog.py --studio ../fastvideo-studio/catalog/catalog.json
```

The second command copies the Studio catalog and records its commit in
`catalog/STUDIO_REV`. It refuses to build unless the Studio models and the
recipes match one for one.

## A TPU round (costs money: the owner approves each one)

A round is one node running `scripts/tpu/round.sh` as its startup script: it
installs, runs `pytest` and `scripts/tpu/checks.py`, generates each model
twice in one process (the second run is the warm number), uploads the log,
timings, clips and Hub revisions to GCS, and deletes its own node.

```sh
scripts/tpu/vm.py create --project P --zone Z --type v6e-1 --hours 2 \
  --ref <branch> --script round.sh --run gs://BUCKET/fastvideo-tpu/runs/<date>-<tag> \
  --service-account SA --models fastwan-1.3b:81:832x480 wan22-ti2v-5b:49::FVTPU_TEXT_DEVICE=cpu
```

- Models are `MODEL[:FRAMES[:WxH[:VAR=V,…]]]`; the environment field names the
  outputs (`out/<model>-<var>-<value>.json`). `FVTPU_PARALLEL=none` there runs
  the model in one process on a multi-chip node.
- `--service-account`: the VM uploads to `--run` and deletes its node with
  it. `--hours` labels the deadline and powers the VM off at it (`vm.py reap`
  deletes nodes past it). Check that the node is gone after `done.txt`.
- Gated Hub repos (LTX-2.5) need `--hf-token-file FILE`: the token goes into
  VM metadata `fvtpu-hf-token`, never into the script or the log.
- Record each round under `docs/runs/<date>-<what>/` (hardware, versions,
  code commit, `revisions.txt`, timings) and update `docs/models.md`.

What the 2026-12-13 rounds taught (`docs/runs/2026-12-13-*`):

- **Python:** the TPU VM image ships Python 3.10, which cannot install
  diffusers 0.43.0: `round.sh` / `startup.sh` install a uv-managed 3.13.
- **Device probe:** with torch ≥ 2.11, `torch.tpu.is_available()` /
  `device_count()` are internal in torch_tpu 0.3.0: `runtime.py` uses
  `torch.accelerator`. One device per process (`torch.device("tpu")`).
- **Multi-chip:** torch_tpu's process group needs `TORCH_TPU_TOPOLOGY` and
  `TORCH_TPU_SLICEBUILDER_ADDRESSES` in the environment before `torchrun`
  spawns; `python -m torch.tpu.distributed` prints them without `export`, so
  the scripts eval it under `set -a`.
- **Attention:** TorchTPU's own SDPA beat the Pallas splash kernel on v6e
  (FastWan 1.3B: 0.95 s a step against 1.47 s), so splash is opt-in
  (`FVTPU_SPLASH=1`).
- **HBM on a 32 GB v6e chip:** TAEHV decodes in time chunks
  (`FVTPU_TAE_CHUNK`); the Wan VAE decodes in spatial tiles
  (`FVTPU_VAE_TILING`); UMT5 can stay on the host (`FVTPU_TEXT_DEVICE=cpu`,
  the recipe's `text_device`). LongLive 2.0's cache does not fit.
- **Disk:** the boot disk is ~97 GB. `round.sh` drops the weight caches below
  60 GB free and, on hosts with ≥ 600 GB RAM (a v6e-8 has 1.4 TB), keeps them
  on a tmpfs. MiniMax-H3 is fetched component by component
  (`weights.resolve_parts`): the repo is 355 GB, a T2VA job needs ~144 GB.
  v2alpha1's `bootDiskConfig.diskSizeGb` was refused (INVALID_ARGUMENT).
- **Capacity:** spot v6e-1 was preempted during setup; on-demand v6e had no
  quota in us-east1-d / us-central1-b and no capacity at times in us-east5,
  us-south1 and europe-west4. asia-northeast1-b gave v6e-1 and v6e-8.

### Open questions

- `torch.compile(backend="tpu")` on the H3 / LTX DiTs: one graph? Do LTX's
  float64 position ids and the H3 RoPE tables retrace?
- FSDP2 over TorchTPU (`FVTPU_PARALLEL=fsdp`) for the 22B LTX and the H3
  DiTs on a v6e-8; diffusers' Ulysses context parallelism (`cp`) on `tpu`.
- The tiled Wan 2.2 VAE decode is slow (33 s for 121 frames at 1280×704
  against 5.3 s of denoising).
- Peak HBM per model.

## Serving to the Studio

`fvtpu serve` (under `torchrun` on the VM, from `startup.sh`) binds
127.0.0.1:8000 and speaks the RunPod queue shape. Put a TLS tunnel in front
of it. Every route except `/health` needs `Authorization: Bearer $FVTPU_TOKEN`.

Jobs read media from URLs or inline data, never from VM paths. Paths are
accepted only by the local CLI (`local_files`).

Pointing the Studio Worker at a TPU host is a Studio-side change (a custom
host URL + token), not made here.

### Compilation cache and warmup

For a serving VM, pass `--compile-cache gs://BUCKET/PREFIX` to `scripts/tpu/vm.py create`.
The VM service account needs read and write access to that prefix. The launcher
passes the root to TorchTPU before importing PyTorch.

Use `--warm MODEL --warm-workloads jobs.json` to execute representative jobs
before binding the HTTP port. `jobs.json` contains an array of job objects for
that model, for example `[{"prompt":"A red fox in fresh snow","width":832,"height":480,"frames":81}]`.
Warmup uses seed 0 if omitted and skips file output and publishing. Select
workloads that match the shapes and workflows the VM will actually serve.

`FVTPU_PARALLEL=cp` requires a model with a Diffusers context-parallel plan.
`FVTPU_CP_DEGREE` defaults to 2 and must divide the world size. The remaining
ranks form the FSDP axis, so check available HBM before increasing the Ulysses
degree. Text encoders and connectors retain their weight-sharded placement.

On supported DiTs, `FVTPU_PARALLEL=tp` uses Diffusers' declared projection plan
with a TorchTPU topology-aware mesh. Start with a small supported H3 shape and
verify peak memory and parity before using this mode for long clips. Early
checkpoint conversion and adapter fusion still happen on the host.

Use `FVTPU_XPROF_DIR` to capture warmup executions and
`FVTPU_COMPILE_DYNAMIC=1` to compare adaptive shape compilation with the default
static shape buckets. Run XProf separately from production latency measurements.
