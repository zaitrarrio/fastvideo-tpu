"""`catalog/catalog.json`: FastVideo Studio's model list with a TPU recipe per model.

The file keeps the Studio catalog's shape (`engines`, `families`, `tasks`,
`knobs`, `models`) so the Studio page can build its form from it unchanged;
every model carries `studio` (the GPU catalog's engine and id it mirrors) and
`tpu` (how this package runs it: pipeline kind, Hub repos, schedule).

A job is validated here before anything is loaded: model, task, size, frame
grid, inputs, knobs. A knob the catalog does not list is refused, never
defaulted (the Studio's rule).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

OPS = ("generate", "info", "warm")
PROMPT_MAX_CHARS = 2000
MEDIA_INPUT_KEYS = ("first_image", "last_image", "references", "audio", "video", "draft")
MAX_REFERENCES = 12
PROMPT_OPTIONAL_TASKS = ("extend", "retake", "a2v", "regen2k")


class JobError(ValueError):
    """A refused job: `where` is the stage that refused it (validate, stage, engine, mux)."""

    def __init__(self, message: str, where: str = "validate"):
        super().__init__(message)
        self.where = where

    def payload(self) -> dict:
        return {"error": str(self), "where": self.where}


def default_path() -> Path:
    env = os.environ.get("FVTPU_CATALOG")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "catalog" / "catalog.json"


@dataclass(frozen=True)
class FrameGrid:
    """`"17n+5"`: frames = step·n + offset, within [min, max]."""

    step: int
    offset: int
    min: int
    max: int
    default: int
    choices: tuple[int, ...]

    @staticmethod
    def parse(spec: dict) -> "FrameGrid":
        m = re.fullmatch(r"\s*(\d+)\s*n\s*\+\s*(\d+)\s*", spec["grid"])
        if not m:
            raise ValueError(f"bad frame grid {spec['grid']!r}")
        return FrameGrid(int(m.group(1)), int(m.group(2)), int(spec["min"]), int(spec["max"]), int(spec["default"]), tuple(int(c) for c in spec.get("choices", [])))

    def check(self, frames: int) -> str | None:
        if frames < self.min or frames > self.max:
            return f"frames must be between {self.min} and {self.max}"
        if (frames - self.offset) % self.step != 0:
            return f"frames must be on the {self.step}n+{self.offset} grid (e.g. {', '.join(map(str, self.choices[:4]))})"
        return None


@dataclass(frozen=True)
class Knob:
    id: str
    type: str
    default: Any
    options: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None

    @property
    def short(self) -> str:
        return self.id.split(".", 1)[1]

    @staticmethod
    def parse(kid: str, spec: dict) -> "Knob":
        return Knob(kid, spec["type"], spec.get("default"), tuple(str(o[0]) for o in spec.get("options", [])), spec.get("min"), spec.get("max"))

    def coerce(self, value: Any) -> Any:
        if self.type == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            raise ValueError("expects true or false")
        if self.type == "select":
            s = str(value).lower() if isinstance(value, bool) else str(value)
            if s not in self.options:
                raise ValueError(f"must be one of {', '.join(self.options)}")
            return s
        if self.type == "int":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                raise ValueError("expects an integer")
            v: float = int(value)
        elif self.type == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("expects a number")
            v = float(value)
        else:
            raise ValueError(f"unknown knob type {self.type}")
        if self.min is not None and v < self.min:
            raise ValueError(f"must be at least {self.min}")
        if self.max is not None and v > self.max:
            raise ValueError(f"must be at most {self.max}")
        return v


@dataclass(frozen=True)
class Task:
    id: str
    inputs: tuple[str, ...]
    optional: tuple[str, ...]

    @property
    def required(self) -> tuple[str, ...]:
        return tuple(i for i in self.inputs if i not in self.optional)


@dataclass(frozen=True)
class Model:
    id: str
    engine: str
    family: str
    label: str
    tasks: tuple[str, ...]
    sizes: tuple[tuple[int, int], ...]
    default_size: tuple[int, int]
    frames: FrameGrid
    fps: int
    audio: bool
    knobs: tuple[str, ...]
    tpu: dict[str, Any]
    studio: dict[str, Any]
    steps: int | None = None
    negative_prompt: bool = False
    hbm_gib: float = 0.0
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @staticmethod
    def parse(spec: dict) -> "Model":
        return Model(
            id=spec["id"],
            engine=spec["engine"],
            family=spec["family"],
            label=spec.get("label", spec["id"]),
            tasks=tuple(spec["tasks"]),
            sizes=tuple(tuple(s) for s in spec["sizes"]),  # type: ignore[misc]
            default_size=tuple(spec["default_size"]),  # type: ignore[arg-type]
            frames=FrameGrid.parse(spec["frames"]),
            fps=int(spec["fps"]),
            audio=bool(spec.get("audio", False)),
            knobs=tuple(spec.get("knobs", [])),
            tpu=dict(spec["tpu"]),
            studio=dict(spec.get("studio", {})),
            steps=spec.get("steps"),
            negative_prompt=bool(spec.get("negative_prompt", False)),
            hbm_gib=float(spec.get("hbm_gib", 0)),
            raw=spec,
        )


@dataclass(frozen=True)
class Job:
    """A validated `generate` request."""

    model: Model
    task: str
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    frames: int
    seed: int
    inputs: dict[str, Any]
    options: dict[str, Any]
    client: dict[str, Any]
    shots: tuple[dict, ...] = ()

    @property
    def seconds(self) -> float:
        return self.frames / self.model.fps


class Catalog:
    def __init__(self, data: dict):
        self.data = data
        self.version = data.get("version")
        self.tasks = {k: Task(k, tuple(v.get("inputs", [])), tuple(v.get("optional", []))) for k, v in data["tasks"].items()}
        self.knobs = {k: Knob.parse(k, v) for k, v in data["knobs"].items()}
        self.models = {m["id"]: Model.parse(m) for m in data["models"]}
        self.aliases: dict[str, str] = {}
        for m in data["models"]:
            for a in m.get("aliases", []):
                self.aliases[a] = m["id"]
            st = m.get("studio") or {}
            if st.get("id") and st["id"] != m["id"]:
                self.aliases.setdefault(st["id"], m["id"])
        self._check()

    @staticmethod
    def load(path: str | Path | None = None) -> "Catalog":
        return _load(str(path or default_path()))

    def _check(self) -> None:
        for m in self.models.values():
            for t in m.tasks:
                if t not in self.tasks:
                    raise ValueError(f"{m.id}: unknown task {t}")
            for k in m.knobs:
                if k not in self.knobs:
                    raise ValueError(f"{m.id}: unknown knob {k}")
            if m.default_size not in m.sizes:
                raise ValueError(f"{m.id}: default size {m.default_size} not in sizes")
            if m.frames.check(m.frames.default):
                raise ValueError(f"{m.id}: default frames {m.frames.default} off its grid")
            for c in m.frames.choices:
                if m.frames.check(c):
                    raise ValueError(f"{m.id}: frame choice {c} off its grid")
            if "kind" not in m.tpu:
                raise ValueError(f"{m.id}: tpu recipe without kind")

    def model(self, mid: str) -> Model:
        mid = self.aliases.get(mid, mid)
        if mid not in self.models:
            raise JobError(f"unknown model {mid!r}")
        return self.models[mid]

    def validate(self, inp: dict, local_files: bool = False) -> Job:
        """`local_files`: media may name a `path` on this machine (the CLI only; a
        job from the network never reads the VM's files)."""
        if not isinstance(inp, dict):
            raise JobError("input must be an object")
        op = inp.get("op", "generate")
        if op != "generate":
            raise JobError(f"validate() takes generate jobs, got op {op!r}")
        model = self.model(str(inp.get("model", "")))
        task = inp.get("task") or model.tasks[0]
        if task not in model.tasks:
            raise JobError(f"{model.id} does not do {task} (it does {', '.join(model.tasks)})")
        prompt = inp.get("prompt") or ""
        if not isinstance(prompt, str):
            raise JobError("prompt must be a string")
        if len(prompt) > PROMPT_MAX_CHARS:
            raise JobError(f"prompt longer than {PROMPT_MAX_CHARS} characters")
        shots = inp.get("shots") or ()
        if not prompt.strip() and not shots and task not in PROMPT_OPTIONAL_TASKS:
            raise JobError("prompt is empty")
        negative = inp.get("negative_prompt")
        if negative is not None and not model.negative_prompt:
            raise JobError(f"{model.id} takes no negative prompt")
        width = int(inp.get("width") or model.default_size[0])
        height = int(inp.get("height") or model.default_size[1])
        if (width, height) not in model.sizes:
            raise JobError(f"{width}x{height} is not a size of {model.id} ({', '.join(f'{w}x{h}' for w, h in model.sizes)})")
        frames = int(inp.get("frames") or model.frames.default)
        why = model.frames.check(frames)
        if why:
            raise JobError(why)
        seed = inp.get("seed")
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise JobError("seed must be a non-negative integer")
        inputs = dict(inp.get("inputs") or {})
        for k in inputs:
            if k not in MEDIA_INPUT_KEYS:
                raise JobError(f"unknown input {k!r}")
        spec = self.tasks[task]
        for k in spec.required:
            if not inputs.get(k):
                raise JobError(f"{task} needs inputs.{k}")
        for k in inputs:
            if k not in spec.inputs:
                raise JobError(f"{task} takes no inputs.{k}")
        if not local_files:
            for k, v in inputs.items():
                for media in v if isinstance(v, list) else [v]:
                    if isinstance(media, dict) and "path" in media:
                        raise JobError(f"inputs.{k}: media by path is only for the local CLI (send url or b64)")
        refs = inputs.get("references")
        if refs is not None and (not isinstance(refs, list) or len(refs) > MAX_REFERENCES):
            raise JobError(f"references must be a list of at most {MAX_REFERENCES}")
        options = {}
        for key, value in (inp.get("options") or {}).items():
            kid = key if "." in key else next((k for k in model.knobs if k.split(".", 1)[1] == key), None)
            if kid is None or kid not in model.knobs:
                raise JobError(f"{model.id} has no knob {key!r}")
            try:
                options[kid] = self.knobs[kid].coerce(value)
            except ValueError as e:
                raise JobError(f"{key}: {e}") from None
        for kid in model.knobs:
            default = model.raw.get("knob_defaults", {}).get(kid, self.knobs[kid].default)
            options.setdefault(kid, default)
        if shots and model.tpu["kind"] not in ("causal",):
            raise JobError(f"{model.id} takes no shots")
        return Job(model, task, prompt, negative, width, height, frames, int(seed), inputs, options, dict(inp.get("client") or {}), tuple(shots))


@cache
def _load(path: str) -> Catalog:
    with open(path) as f:
        return Catalog(json.load(f))
