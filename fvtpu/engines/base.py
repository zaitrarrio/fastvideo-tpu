"""The engine interface every model kind implements, and the progress feed."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .. import runtime
from ..catalog import Job, Model
from ..media import Clip

STAGES = ("queued", "staging", "loading", "encoding", "preparing", "denoising", "decoding", "muxing", "uploading", "done", "failed")


@dataclass
class Progress:
    """The job schema's progress object; `emit` is called on every change."""

    engine: str
    model: str
    emit: Callable[[dict], None] = lambda p: None
    stage: str = "queued"
    detail: str = ""
    step: int = 0
    total_steps: int = 0
    frames: int = 0
    total_frames: int = 0
    t0: float = field(default_factory=time.time)

    def set(self, stage: str | None = None, **kw: Any) -> None:
        if stage is not None:
            assert stage in STAGES, stage
            self.stage = stage
        for k, v in kw.items():
            setattr(self, k, v)
        self.emit(self.snapshot())

    def snapshot(self) -> dict:
        return {
            "stage": self.stage,
            "detail": self.detail,
            "step": self.step,
            "total_steps": self.total_steps,
            "frames": self.frames,
            "total_frames": self.total_frames,
            "elapsed_s": round(time.time() - self.t0, 1),
            "engine": self.engine,
            "model": self.model,
        }


@dataclass
class Result:
    clip: Clip
    timings: dict[str, Any]
    command: str


class Engine:
    """One loaded model. `load` once (weights onto the chips, compile caches
    warm on the first job of a shape), `generate` per job.

    Subclasses set `kind` (the catalog's `tpu.kind`)."""

    kind: str = ""

    def __init__(self, model: Model, dev: torch.device | None = None, dtype: torch.dtype | None = None):
        self.model = model
        self.recipe = model.tpu
        self.dev = dev or runtime.device()
        self.dtype = dtype or runtime.default_dtype(self.dev)
        self.loaded = False

    # A pipeline that is handed in (tests' tiny models) skips `load`.
    def load(self, progress: Progress) -> None:
        raise NotImplementedError

    def generate(self, job: Job, progress: Progress) -> Result:
        raise NotImplementedError

    def unload(self) -> None:
        self.loaded = False

    def command(self, job: Job) -> str:
        parts = [f"fvtpu generate --model {job.model.id} --task {job.task}", f"--width {job.width} --height {job.height} --frames {job.frames} --seed {job.seed}"]
        for k, v in sorted(job.options.items()):
            parts.append(f"--option {k}={v}")
        return " ".join(parts) + " --prompt " + repr(job.prompt)


REGISTRY: dict[str, type[Engine]] = {}


def register(cls: type[Engine]) -> type[Engine]:
    REGISTRY[cls.kind] = cls
    return cls


def denoise_callback(progress: Progress, timer: runtime.Timer, total: int):
    """A diffusers `callback_on_step_end` that reports steps and their times."""
    state = {"t": time.perf_counter()}

    def cb(pipe, i, t, kwargs):  # noqa: ANN001 - diffusers' signature
        now = time.perf_counter()
        timer.step(now - state["t"])
        state["t"] = now
        progress.set("denoising", step=i + 1, total_steps=total, detail=f"step {i + 1}/{total}")
        return kwargs

    return cb
