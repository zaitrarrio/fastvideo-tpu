"""The Wan engine on tiny random-weight pipelines: DMD (Wan 2.1-shaped) and
scheduler + CFG with TI2V first-frame conditioning (Wan 2.2-shaped)."""

import base64
import copy
import io

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import FAKE_CATALOG
from fvtpu.catalog import Catalog
from fvtpu.engines.base import Progress
from fvtpu.engines.flow import DmdLadder, shift_sigma
from fvtpu.engines.wan import WanEngine
from tiny import tiny_wan_pipeline


def _catalog(recipe, size):
    cat = copy.deepcopy(FAKE_CATALOG)
    m = cat["models"][0]
    m["tpu"] = dict(recipe, kind="wan")
    m["sizes"] = [size]
    m["default_size"] = size
    m["knobs"] = ["tpu.decoder"]
    return Catalog(cat)


def _png(color, size):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return {"b64": base64.b64encode(buf.getvalue()).decode()}


def test_dmd_ladder_shift():
    assert DmdLadder((1000, 757, 522)).sigmas == pytest.approx([1.0, 0.757, 0.522])
    lad = DmdLadder((1000, 750, 500, 250), shift=5.0)
    assert lad.sigmas[0] == pytest.approx(1.0)
    assert lad.sigmas[2] == pytest.approx(float(shift_sigma(0.5, 5.0)))
    assert lad.model_t[1] == pytest.approx(1000 * 5 * 0.75 / (1 + 4 * 0.75))


def test_wan21_dmd_is_deterministic():
    c = _catalog({"sampler": {"type": "dmd", "timesteps": [1000, 757, 522]}}, [64, 32])
    e = WanEngine(c.model("fake-a"), pipe=tiny_wan_pipeline())
    e.load(Progress("wan", "x"))
    job = c.validate({"model": "fake-a", "prompt": "a fox runs in snow", "seed": 3})
    steps = []
    a = e.generate(job, Progress("wan", "x", emit=lambda s: steps.append(s["step"])))
    b = e.generate(job, Progress("wan", "x"))
    assert a.clip.frames.shape == (9, 32, 64, 3)
    assert np.array_equal(a.clip.frames, b.clip.frames)
    assert max(steps) == 3 and len(a.timings["steps_s"]) == 3
    other = e.generate(c.validate({"model": "fake-a", "prompt": "a fox runs in snow", "seed": 4}), Progress("wan", "x"))
    assert not np.array_equal(a.clip.frames, other.clip.frames)


def test_wan22_ti2v_keeps_first_frame_latent():
    c = _catalog({"ti2v": True, "sampler": {"type": "scheduler", "steps": 2, "shift": 5.0, "guidance": 3.0}}, [64, 64])
    pipe = tiny_wan_pipeline(wan22=True)
    e = WanEngine(c.model("fake-a"), pipe=pipe)
    e.load(Progress("wan", "x"))
    seen = []
    tr_forward = pipe.transformer.forward

    def spy(*a, **k):
        seen.append(k["timestep"].clone())
        return tr_forward(*a, **k)

    pipe.transformer.forward = spy
    job = c.validate({"model": "fake-a", "task": "i2v", "prompt": "a red scene", "seed": 1, "inputs": {"first_image": _png((200, 10, 10), (64, 64))}})
    r = e.generate(job, Progress("wan", "x"))
    assert r.clip.frames.shape == (9, 64, 64, 3)
    # Per-token timesteps: the first latent frame's 2x2 tokens are at t = 0, the rest at t.
    ts = seen[0]
    tokens_per_frame = (64 // 16 // 2) ** 2
    assert torch.all(ts[0, :tokens_per_frame] == 0) and torch.all(ts[0, tokens_per_frame:] > 0)
    assert len(seen) == 4  # 2 steps x (cond + uncond)
