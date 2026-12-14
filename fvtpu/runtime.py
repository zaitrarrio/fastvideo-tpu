"""Device, dtype, compile and sharding for TorchTPU.

TorchTPU (google-pytorch/torch_tpu) registers the `tpu` device through
PyTorch's PrivateUse1 hook when `torch_tpu` is imported: models move with
`.to("tpu")`, graphs compile with `torch.compile(backend="tpu")` (Dynamo ->
StableHLO -> XLA), collectives go through the `tpu_dist` process group.

Everything here also runs on the CPU (the tests' tiny models), so no module
imports `torch_tpu` at top level. `FVTPU_DEVICE=cpu|tpu` overrides the probe.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

log = logging.getLogger("fvtpu")


@functools.cache
def tpu_available() -> bool:
    """True when torch_tpu imports and sees at least one TPU chip."""
    if os.environ.get("FVTPU_DEVICE") == "cpu":
        return False
    try:
        import torch_tpu  # noqa: F401  (registers torch.tpu and the "tpu" device)
    except Exception as e:  # noqa: BLE001 - no wheel, no libtpu, no chip
        log.debug("torch_tpu unavailable: %s", e)
        return False
    try:
        # torch >= 2.11: torch_tpu makes torch.tpu.{is_available, device_count,
        # synchronize} internal (they raise for callers outside torch) and points
        # to torch.accelerator.
        acc = torch.accelerator.current_accelerator()
        return acc is not None and acc.type == "tpu" and torch.accelerator.device_count() > 0
    except Exception as e:  # noqa: BLE001
        log.warning("TPU probe failed: %s", e)
        return False


def device() -> torch.device:
    want = os.environ.get("FVTPU_DEVICE")
    if want == "tpu" or (want is None and tpu_available()):
        if not tpu_available():
            raise RuntimeError("FVTPU_DEVICE=tpu but torch_tpu sees no TPU (pip install torch_tpu on a TPU VM)")
        return torch.device("tpu")  # one device per process: under torchrun each rank sees only its own chip
    return torch.device("cpu")


def is_tpu(dev: torch.device | str) -> bool:
    return torch.device(dev).type == "tpu"


def default_dtype(dev: torch.device) -> torch.dtype:
    """bf16 on TPU (the MXU's native input); f32 on the CPU, where tests compare
    against references."""
    name = os.environ.get("FVTPU_DTYPE")
    if name:
        return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "f32": torch.float32, "float32": torch.float32}[name]
    return torch.bfloat16 if is_tpu(dev) else torch.float32


def sync(dev: torch.device) -> None:
    """Materialization point: TorchTPU defers eager ops until a host read."""
    if is_tpu(dev):
        torch.accelerator.synchronize()


def compile_module(module: torch.nn.Module, dev: torch.device, *, enabled: bool | None = None) -> torch.nn.Module:
    """`torch.compile(backend="tpu")` on TPU. Shapes are static per job (the
    catalog's sizes and frame grids are fixed lists), so each (size, frames)
    pair compiles once and is served from the cache afterwards.

    `FVTPU_COMPILE=0` keeps eager mode (TorchTPU's DeferAndFuse), useful when a
    graph break hunt is in progress."""
    if enabled is None:
        enabled = os.environ.get("FVTPU_COMPILE", "1" if is_tpu(dev) else "0") == "1"
    if not enabled:
        return module
    backend = "tpu" if is_tpu(dev) else "eager"
    dynamic = None if is_tpu(dev) and os.environ.get("FVTPU_COMPILE_DYNAMIC") == "1" else False
    module.forward = torch.compile(module.forward, backend=backend, dynamic=dynamic)  # type: ignore[method-assign]
    return module


# --------------------------------------------------------------------------
# Multi-chip: one process per chip (torchrun), the `tpu_dist` process group.


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main() -> bool:
    return rank() == 0


@functools.cache
def init_distributed() -> bool:
    """Join the process group when started under torchrun with WORLD_SIZE > 1."""
    if world_size() <= 1:
        return False
    import torch.distributed as dist

    backend = "tpu_dist" if tpu_available() else "gloo"
    dist.init_process_group(backend=backend)
    log.info("rank %d/%d joined %s", rank(), world_size(), backend)
    return True


@dataclass(frozen=True)
class Parallel:
    """How a model's weights and activations are split over the chips.

    - `none`: everything on one chip (v5p 95 GB, v7 Ironwood 192 GB hold any
      model in the catalog in bf16).
    - `fsdp`: FSDP2 (`fully_shard`) per transformer block over all ranks; the
      weights of a 22-70 GB DiT spread over a v6e-8's 8 × 32 GB.
    - `tp`: apply a Diffusers model's declared tensor-parallel projection plan.
    - `cp`: split the video sequence over a Ulysses axis and shard weights
      over an independent FSDP axis. Use FVTPU_CP_DEGREE to set its size.
    """

    mode: str = "none"

    @staticmethod
    def from_env(*, context: bool = True) -> "Parallel":
        mode = os.environ.get("FVTPU_PARALLEL", "fsdp" if world_size() > 1 else "none")
        if mode not in {"none", "fsdp", "cp", "tp"}:
            raise ValueError(f"FVTPU_PARALLEL={mode}: expected none, fsdp, cp or tp")
        return Parallel("fsdp" if mode in {"cp", "tp"} and not context else mode)


BLOCK_LISTS = ("blocks", "transformer_blocks", "single_transformer_blocks", "layers")


def block_lists(model: torch.nn.Module, names: tuple[str, ...] = BLOCK_LISTS) -> list[torch.nn.ModuleList]:
    """Every `ModuleList` named like a block stack, at any depth (a DiT's
    `transformer_blocks`, Qwen3-VL's `model.language_model.layers` and its
    vision `blocks`), outermost first."""
    return [m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.rsplit(".", 1)[-1] in names]


def _odd_dtype_modules(block: torch.nn.Module) -> list[torch.nn.Module]:
    """The largest submodules of `block` whose parameters are all of one dtype
    other than the block's most common one (by element count)."""
    count: dict[torch.dtype, int] = {}
    for p in block.parameters():
        count[p.dtype] = count.get(p.dtype, 0) + p.numel()
    if len(count) < 2:
        return []
    main = max(count, key=count.get)
    out: list[torch.nn.Module] = []
    taken: set[int] = set()
    for _, m in block.named_modules():
        if m is block or id(m) in taken:
            continue
        dts = {p.dtype for p in m.parameters()}
        if len(dts) == 1 and main not in dts:
            out.append(m)
            taken.update(id(x) for x in m.modules())
    return out


@functools.cache
def inference_mesh(shape: tuple[int, ...], names: tuple[str, ...]):
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

    dev = device()
    if is_tpu(dev):
        from torch.tpu.distributed import topology_aware_mesh

        ranks = topology_aware_mesh(mesh_shape=shape)
        return DeviceMesh("tpu", ranks, mesh_dim_names=names, preserve_rank_order=True)
    return init_device_mesh(dev.type, shape, mesh_dim_names=names)


def shard_blocks(model: torch.nn.Module, names: tuple[str, ...] = BLOCK_LISTS, *, mesh=None) -> torch.nn.Module:
    """FSDP2 over every block of every block stack, then the root. A no-op on
    one rank. The model may still be on the host: `fully_shard` moves each
    unit's states to the mesh's device as it shards them, so no chip ever
    holds the whole model (a 66 GB H3 DiT on 32 GB v6e chips)."""
    if not init_distributed():
        return model
    from torch.distributed.fsdp import fully_shard

    if mesh is None:
        mesh = inference_mesh((world_size(),), ("fsdp",))
    inside: set[int] = set()
    for blocks in block_lists(model, names):
        for block in blocks:
            if id(block) not in inside:
                # FSDP2 wants one dtype per unit: submodules in another dtype than
                # the block's (FastH3 Trim's float16 AdaLN factors) get their own.
                for sub in _odd_dtype_modules(block):
                    fully_shard(sub, mesh=mesh, reshard_after_forward=True)
                fully_shard(block, mesh=mesh, reshard_after_forward=True)
                inside.update(id(m) for m in block.modules())
    # Every other module that owns parameters gets a unit of its own, so that a
    # caller reaching past the root (diffusers calls Qwen3-VL's embedding
    # directly) still finds its weights gathered.
    # Modules that share a parameter (Gemma's lm_head is its embedding) must be
    # one unit: FSDP2 refuses a parameter in two groups.
    for group in _tied_groups(model, inside):
        fully_shard(group if len(group) > 1 else group[0], mesh=mesh, reshard_after_forward=True)
        for m in group:
            inside.update(id(x) for x in m.modules())
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    return model


def _tied_groups(model: torch.nn.Module, inside: set[int]) -> list[list[torch.nn.Module]]:
    """The parameter-owning modules outside `inside` (and not the root), in
    module order, those sharing a parameter merged into one group. A module
    under another candidate stays with it (sharding the outer one takes it)."""
    owners: list[torch.nn.Module] = []
    taken: set[int] = set(inside)
    for m in model.modules():
        if m is model or id(m) in taken or not any(True for _ in m.parameters(recurse=False)):
            continue
        owners.append(m)
        taken.update(id(x) for x in m.modules())
    parent = list(range(len(owners)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[int, int] = {}
    for i, m in enumerate(owners):
        for prm in m.parameters():
            j = seen.setdefault(id(prm), i)
            if j != i:
                parent[find(i)] = find(j)
    groups: dict[int, list[torch.nn.Module]] = {}
    for i, m in enumerate(owners):
        groups.setdefault(find(i), []).append(m)
    return list(groups.values())


def stream_blocks(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    """Keep a model's block weights on the host and copy each block to `dev`
    just before it runs, dropping the copy after it (a sync first, so TorchTPU's
    lazy graph is done with it). Everything outside the block stacks moves to
    `dev`. For an encoder run once per prompt that is too big to sit beside the
    DiT: Gemma 3 12B under FSDP left its gathered layers allocated on TorchTPU
    (30.8 of 32 GB after one encode); streamed it holds one layer, ~0.45 GB."""
    blocks = [b for bl in block_lists(model) for b in bl]
    inside = {id(t) for b in blocks for t in list(b.parameters()) + list(b.buffers())}
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) not in inside:
            t.data = t.data.to(dev)
    for block in blocks:
        host = [(t, t.data) for t in list(block.parameters()) + list(block.buffers())]

        def up(_m, _args, host=host):
            for t, h in host:
                t.data = h.to(dev, non_blocking=True)

        def down(_m, _args, _out, host=host):
            sync(dev)
            for t, h in host:
                t.data = h

        block.register_forward_pre_hook(up)
        block.register_forward_hook(down)
    return model


def sync_after_blocks(model: torch.nn.Module, dev: torch.device) -> int:
    """Materialize after every block of a sharded model on TPU. TorchTPU runs
    eager ops lazily, so FSDP's freed all-gathers stay alive until the next
    host read: Gemma's 48 gathered layers (~0.45 GB each) filled a 32 GB v6e
    chip during one prompt encode. Returns the number of hooks."""
    if not is_tpu(dev) or world_size() <= 1:
        return 0
    n = 0
    for blocks in block_lists(model):
        for block in blocks:
            block.register_forward_hook(lambda *_: sync(dev))
            n += 1
    return n


def release(dev: torch.device) -> None:
    """Materialize pending work and hand cached blocks back to the allocator."""
    sync(dev)
    if is_tpu(dev):
        try:
            torch.accelerator.empty_cache()
        except Exception:  # noqa: BLE001 - not every backend has it
            pass


def report_memory(tag: str, modules: dict) -> None:
    """Log what each module holds on this rank's chip (local shards only) and,
    where the backend reports it, the allocator's total. Rank 0 only."""
    if rank() != 0:
        return
    parts = []
    for name, m in modules.items():
        if m is None:
            continue
        n = 0
        for t in list(m.parameters()) + list(m.buffers()):
            local = t.to_local() if hasattr(t, "to_local") else t
            if local.device.type != "cpu":
                n += local.numel() * local.element_size()
        parts.append(f"{name} {n / 1e9:.2f} GB")
    parts = parts or ["-"]
    total = ""
    try:
        total = f"; allocated {torch.accelerator.memory_allocated() / 1e9:.2f} GB"
        stats = torch.accelerator.memory_stats()
        keep = {k: round(v / 1e9, 2) for k, v in stats.items() if v and ("bytes.all" in k or "limit" in k)}
        if keep:
            total += f"; GB {keep}"
    except Exception:  # noqa: BLE001 - not every backend reports it
        pass
    log.info("%s on chip: %s%s", tag, ", ".join(parts), total)


def context_parallel_degree(size: int) -> int:
    degree = int(os.environ.get("FVTPU_CP_DEGREE", "2"))
    if degree < 2 or size % degree:
        raise ValueError(f"FVTPU_CP_DEGREE ({degree}) must be a divisor of WORLD_SIZE ({size}) and at least 2")
    return degree


def place_context_parallel(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    """Shard model weights and sequence on independent TPU mesh axes."""
    if not hasattr(model, "enable_parallelism") or not getattr(model, "_cp_plan", None):
        raise ValueError(f"{type(model).__name__} has no context parallelism plan")
    degree = context_parallel_degree(world_size())
    init_distributed()
    from diffusers import ContextParallelConfig

    fsdp_size = world_size() // degree
    mesh = inference_mesh((fsdp_size, 1, degree), ("fsdp", "ring", "ulysses"))
    model.enable_parallelism(config=ContextParallelConfig(ulysses_degree=degree, mesh=mesh["ring", "ulysses"]))
    log.info("context parallel placement for %s: FSDP=%d, Ulysses=%d", type(model).__name__, fsdp_size, degree)
    if fsdp_size == 1:
        return model.to(dev)
    return shard_blocks(model, mesh=mesh["fsdp"])


def text_device(dev: torch.device, default: str | None = None) -> torch.device:
    """Where UMT5 lives: "cpu" keeps it (11 GB in bf16) on the host, which leaves
    a 32 GB v6e chip room for a 5B DiT with CFG (wan22-ti2v-5b ran out of HBM
    with it on the chip; on the host the encode took 4.7 s). It runs once per
    prompt. `FVTPU_TEXT_DEVICE=cpu|tpu` overrides the recipe's `text_device`."""
    choice = os.environ.get("FVTPU_TEXT_DEVICE") or default or ""
    return torch.device("cpu") if choice == "cpu" else dev


def vae_tiling(vae, dev: torch.device) -> None:
    """Spatial tiling for a diffusers VAE's decode on TPU (`FVTPU_VAE_TILING=0`
    turns it off): the Wan 2.2 VAE's one-shot f32 decode at 1280×704×121 ran a
    v6e chip (32 GB) out of HBM (docs/runs/2026-12-13-v6e1-round3)."""
    if dev.type == "tpu" and os.environ.get("FVTPU_VAE_TILING", "1") != "0" and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()


def place(model: torch.nn.Module, dev: torch.device, parallel: Parallel | None = None, *, context: bool = True) -> torch.nn.Module:
    """Move (and shard) a model loaded with `torch_dtype=`: no dtype cast here,
    so the modules diffusers keeps in f32 (`_keep_in_fp32_modules`: RoPE, time
    embedder, AdaLN tables, norms) stay in f32."""
    parallel = parallel or Parallel.from_env(context=context)
    if parallel.mode == "cp":
        return place_context_parallel(model, dev)
    if parallel.mode == "tp":
        if not is_tpu(dev) or world_size() <= 1 or not getattr(model, "_tp_plan", None):
            raise ValueError(f"tensor parallelism needs multiple TPU ranks and a plan ({type(model).__name__})")
        init_distributed()
        from diffusers import TensorParallelConfig

        mesh = inference_mesh((world_size(),), ("tp",))
        model.enable_parallelism(config=TensorParallelConfig(mesh=mesh))
        log.info("tensor parallel placement for %s: TP=%d", type(model).__name__, world_size())
        return model.to(dev)
    if parallel.mode == "none" or not init_distributed():
        return model.to(dev)
    # Sharded from the host: never `model.to(dev)` first (see shard_blocks).
    return shard_blocks(model)


# --------------------------------------------------------------------------


class Timer:
    """Wall-clock spans that include the device: `sync` before reading."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self.spans: dict[str, float] = {}
        self.steps: list[float] = []

    @contextlib.contextmanager
    def span(self, name: str):
        sync(self.dev)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            sync(self.dev)
            self.spans[name] = self.spans.get(name, 0.0) + time.perf_counter() - t0

    def step(self, seconds: float) -> None:
        self.steps.append(round(seconds, 3))


def warmup_profiler(dev: torch.device):
    """Capture requested startup workloads, with independent traces per rank."""
    output = os.environ.get("FVTPU_XPROF_DIR")
    if not output or not is_tpu(dev):
        return contextlib.nullcontext()
    from torch.tpu.profiler import TpuProfilerConfig

    run_dir = Path(output) / f"rank-{rank()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.TPU],
        experimental_config=TpuProfilerConfig(run_dir=run_dir),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(run_dir)),
    )


def generator(seed: int) -> torch.Generator:
    """Noise is drawn on the CPU so a seed means the same clip on every device."""
    return torch.Generator("cpu").manual_seed(int(seed))


def describe() -> dict:
    dev = device()
    info = {"device": str(dev), "torch": torch.__version__, "world_size": world_size()}
    if is_tpu(dev):
        try:
            import torch_tpu  # noqa: F401

            info["torch_tpu"] = getattr(torch_tpu, "__version__", None) or _dist_version("torch_tpu")
            info["chips"] = torch.accelerator.device_count()
        except Exception as e:  # noqa: BLE001
            info["tpu_error"] = str(e)
    return info


def _dist_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return None
