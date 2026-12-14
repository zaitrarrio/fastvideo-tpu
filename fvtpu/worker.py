"""Run jobs: keep one engine resident, validate, generate, mux, return the
job schema's output object.

One model is resident at a time (the TPU's HBM holds one large DiT); a job
for another model unloads it first, the Studio worker's sidecar rule.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable

import torch

from . import media, runtime, spmd
from .catalog import Catalog, Job, JobError
from .engines import load_engine_class
from .engines.base import Engine, Progress

log = logging.getLogger("fvtpu.worker")


class Worker:
    def __init__(self, catalog: Catalog | None = None, out_root: Path | None = None, publish: Callable[[dict[str, Path], str], dict[str, str]] | None = None, local_files: bool = False):
        self.catalog = catalog or Catalog.load()
        self.local_files = local_files  # media by `path`: the CLI only, never the HTTP server
        self.out_root = out_root
        self.engine: Engine | None = None
        self.lock = threading.Lock()
        # publish(files, job_id) -> {"video_url": ..., ...}; default: local paths.
        self.publish = publish or (lambda files, job_id: {f"{k}_url": str(v) for k, v in files.items()})

    # ---------------------------------------------------------------- ops

    def handle(self, inp: dict, job_id: str = "local", emit: Callable[[dict], None] = lambda p: None) -> dict:
        """Rank 0's entry point (and the only one on a single chip)."""
        if spmd.active():
            inp = dict(inp or {})
            if inp.get("op", "generate") == "generate" and inp.get("seed") is None:
                # Every rank must draw the same noise: fix the seed before the broadcast.
                inp["seed"] = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
            spmd.broadcast({"inp": inp, "job": job_id})
        return self._handle(inp, job_id, emit)

    def follow(self) -> None:
        """Ranks > 0: run every job rank 0 broadcasts, write nothing."""
        spmd.follow(lambda msg: self._handle(msg["inp"], msg["job"], lambda p: None))

    def _handle(self, inp: dict, job_id: str, emit: Callable[[dict], None]) -> dict:
        op = (inp or {}).get("op", "generate")
        try:
            if op == "info":
                return self.info()
            if op == "warm":
                model = self.catalog.model(str(inp.get("model", "")))
                progress = Progress(model.engine, model.id, emit)
                workloads = inp.get("workloads", [])
                if not isinstance(workloads, list) or any(not isinstance(item, dict) for item in workloads):
                    raise JobError("warm workloads must be a list of job objects")
                jobs = [
                    self.catalog.validate({**item, "model": model.id, "seed": item.get("seed", 0)},
                                          local_files=self.local_files)
                    for item in workloads
                ]
                engine = self._engine_for(model.id, progress)
                if jobs:
                    dev = runtime.device()
                    with torch.no_grad(), runtime.warmup_profiler(dev):
                        for job in jobs:
                            engine.generate(job, progress)
                        runtime.sync(dev)
                return {"ok": True, "model": model.id, "resident": True, "warmed": len(jobs)}
            if op == "generate":
                return self.generate(self.catalog.validate(inp, local_files=self.local_files), job_id, emit)
            raise JobError(f"unknown op {op!r} (generate, info, warm)")
        except JobError as e:
            return e.payload()
        except Exception as e:  # noqa: BLE001 - a job never takes the worker down
            log.exception("job %s failed", job_id)
            return {"error": f"{type(e).__name__}: {e}", "where": "engine"}

    def info(self) -> dict:
        return {
            "worker": runtime.describe(),
            "catalog": self.catalog.version,
            "resident": self.engine.model.id if self.engine else None,
            "models": sorted(self.catalog.models),
        }

    # ------------------------------------------------------------ generate

    def _engine_for(self, model_id: str, progress: Progress) -> Engine:
        with self.lock:
            if self.engine and self.engine.model.id == model_id and self.engine.loaded:
                return self.engine
            if self.engine:
                self.engine.unload()
                self.engine = None
                gc.collect()
            model = self.catalog.model(model_id)
            cls = load_engine_class(model.tpu["kind"])
            engine = cls(model)
            progress.set("loading", detail=f"loading {model.id}")
            engine.load(progress)
            engine.loaded = True
            self.engine = engine
            return engine

    def generate(self, job: Job, job_id: str = "local", emit: Callable[[dict], None] = lambda p: None) -> dict:
        t0 = time.time()
        progress = Progress(job.model.engine, job.model.id, emit, total_frames=job.frames)
        t_load = time.time()
        engine = self._engine_for(job.model.id, progress)
        load_s = time.time() - t_load
        # Inference only. A prompt encode outside no_grad kept Gemma's whole
        # autograd graph (saved activations and weights) alive through the
        # prompt embeddings: 28 GB of a v6e chip after one LTX encode.
        with torch.no_grad():
            result = engine.generate(job, progress)
        if not runtime.is_main():
            return {}
        progress.set("muxing")
        t_mux = time.time()
        out_dir = (self.out_root / job_id) if self.out_root else media.scratch_dir()
        files = media.write_outputs(result.clip, out_dir)
        mux_s = time.time() - t_mux
        progress.set("uploading")
        urls = self.publish(files, job_id)
        timings = dict(result.timings)
        timings.update({"load_s": round(load_s, 2), "mux_s": round(mux_s, 2), "total_s": round(time.time() - t0, 2)})
        progress.set("done")
        out = {
            "engine": job.model.engine,
            "model": job.model.id,
            "task": job.task,
            "seed": job.seed,
            "width": result.clip.width,
            "height": result.clip.height,
            "frames": int(result.clip.frames.shape[0]),
            "fps": result.clip.fps,
            "audio": result.clip.audio is not None,
            "timings": timings,
            "command": result.command,
            "worker": runtime.describe(),
            "client": job.client,
        }
        out.update(urls)
        return out
