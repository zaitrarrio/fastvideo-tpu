"""Every recipe in the repo catalog is one its engine understands (no weights)."""

import pytest
import torch

from fvtpu import weights
from fvtpu.catalog import Catalog
from fvtpu.engines import load_engine_class

CAT = Catalog.load()
SOURCE_KEYS = ("base", "transformer", "lora", "ic_lora", "stage2_lora")


def _sources(r):
    for k in SOURCE_KEYS:
        if isinstance(r.get(k), dict):
            yield r[k]
    yield from (r.get("sources") or {}).values()
    yield from r.get("adapters") or []


@pytest.mark.parametrize("mid", sorted(CAT.models))
def test_recipe_parses(mid):
    m = CAT.model(mid)
    r = m.tpu
    cls = load_engine_class(r["kind"])
    e = cls(m, dev=torch.device("cpu"), dtype=torch.bfloat16)
    for s in _sources(r):
        src = weights.Source.parse(s)
        assert src.repo or src.url, (mid, s)
        if src.repo:
            assert src.revision and len(src.revision) == 40, (mid, src.repo, "pin full commits only")
    for ad in r.get("adapters") or []:
        assert ad["file"] in ad.get("allow", [ad["file"]])
    if r["kind"] == "h3" and not r.get("unsupported"):
        from fvtpu.engines.h3 import TASK_WORKFLOW

        for t in m.tasks:
            e._blocks(r.get("workflows", TASK_WORKFLOW).get(t) or TASK_WORKFLOW[t])
    if r["kind"] == "causal":
        from fvtpu.engines.causal import PRESETS

        assert r["preset"] in PRESETS
    if r["kind"] == "wan":
        s = r["sampler"]
        assert s["type"] in ("dmd", "euler_distill", "scheduler")
        for lo in r.get("loras") or []:
            assert lo["source"] in r["sources"]
