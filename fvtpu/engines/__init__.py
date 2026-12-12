"""Engines by the catalog's `tpu.kind`. Imported lazily: an engine module pulls
in its diffusers pipelines only when a model of its kind is loaded."""

from __future__ import annotations

import importlib

from .base import REGISTRY, Engine

KIND_MODULES = {
    "h3": "fvtpu.engines.h3",
    "ltx": "fvtpu.engines.ltx",
    "wan": "fvtpu.engines.wan",
    "causal": "fvtpu.engines.causal",
}


def load_engine_class(kind: str) -> type[Engine]:
    if kind not in KIND_MODULES:
        raise KeyError(f"no engine for kind {kind!r}")
    importlib.import_module(KIND_MODULES[kind])
    return REGISTRY[kind]
