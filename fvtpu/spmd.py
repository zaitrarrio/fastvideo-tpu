"""Multi-chip serving: rank 0 takes HTTP jobs, every rank runs them.

Under torchrun each chip has its own process; an FSDP-sharded model needs all
of them to run the same forward. Rank 0 broadcasts each job's input over a
CPU (gloo) control group before running it; the other ranks sit in
`follow()`, run the same job and discard the result. Only rank 0 writes files.
"""

from __future__ import annotations

import functools
import logging

from . import runtime

log = logging.getLogger("fvtpu.spmd")
_STOP = {"op": "__stop__"}


@functools.cache
def _control_group():
    import torch.distributed as dist

    runtime.init_distributed()
    return dist.new_group(backend="gloo")


def active() -> bool:
    return runtime.world_size() > 1


def broadcast(inp: dict | None) -> dict:
    """Rank 0 passes the job; every rank returns it."""
    import torch.distributed as dist

    box = [inp]
    dist.broadcast_object_list(box, src=0, group=_control_group())
    return box[0]


def follow(handle) -> None:  # noqa: ANN001 - Worker.run_local
    """The loop of ranks > 0."""
    while True:
        inp = broadcast(None)
        if inp == _STOP:
            return
        try:
            handle(inp)
        except Exception:  # noqa: BLE001 - rank 0 reports the failure
            log.exception("rank %d: job failed", runtime.rank())


def barrier() -> None:
    """All ranks, over the CPU control group (no TPU work involved)."""
    import torch.distributed as dist

    dist.barrier(group=_control_group())


def stop() -> None:
    if active() and runtime.is_main():
        broadcast(_STOP)
