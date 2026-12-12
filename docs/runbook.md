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

Nothing has run on a TPU yet. A first round should, in order:

1. **Create a VM** with a deadline:

   ```sh
   scripts/tpu/vm.py create --project P --zone Z --type v6e-8 --hours 2 --ref <branch>
   ```

   `--ref` defaults to `main`, which does not exist yet: pass the branch.
   The node is labelled with its deadline. The startup script powers the VM
   off at the deadline, and `vm.py reap` deletes nodes past it. Set the token
   as VM metadata `fvtpu-token` (at least 24 characters): it is never written
   into the script.

2. **Smoke-test TorchTPU:** `python -c "import torch, torch_tpu; print(torch.ones(2, device='tpu'))"`.
   Then run `pytest` with `FVTPU_DEVICE=tpu` on the tiny models.

3. **Check splash attention** against SDPA on the device at the H3 / LTX
   sequence lengths (37k-109k tokens), with `FVTPU_SPLASH=0` as the
   reference.

4. **Run one small model on real weights per engine**, recording the commit of
   every source used:
   - `fastwan-1.3b` (wan)
   - `self-forcing-1.3b` (causal)
   - `ltx25-rs` at 832×480 (ltx)
   - `h3-turbo4` at 832×480 (h3)

   Then compare each clip with the GPU build's clip for the same seed and
   prompt. They are not expected to be byte-identical (different kernels), but
   they should show the same scene.

5. **Record** the hardware, chip count, `torch_tpu` version, times and peak
   HBM under `docs/runs/<date>-<what>/`, and fill in `docs/models.md`. No
   speed claim goes anywhere without such a record.

6. **Delete the node:**

   ```sh
   vm.py delete --project P --zone Z --name <node>
   ```

### Open questions for that round

- `torch.compile(backend="tpu")` on the H3 / LTX DiTs:
  - Do they compile in one graph?
  - Do LTX's float64 position ids and the H3 RoPE tables retrace?
- Does FSDP2 over TorchTPU (`FVTPU_PARALLEL=fsdp`) hold the 22B LTX and the
  H3 DiTs on a v6e-8?
- Does diffusers' Ulysses context parallelism (`cp`) work on the `tpu`
  device?
- Host RAM for the f32 LoRA merges: Wan 14B with LongLive-Plug, H3 adapters.
- Gated repos: LTX IC-LoRA Ingredients. Some Hub trees may need terms
  accepted first.

## Serving to the Studio

`fvtpu serve` (under `torchrun` on the VM, from `startup.sh`) binds
127.0.0.1:8000 and speaks the RunPod queue shape. Put a TLS tunnel in front
of it. Every route except `/health` needs `Authorization: Bearer $FVTPU_TOKEN`.

Jobs read media from URLs or inline data, never from VM paths. Paths are
accepted only by the local CLI (`local_files`).

Pointing the Studio Worker at a TPU host is a Studio-side change (a custom
host URL + token), not made here.
