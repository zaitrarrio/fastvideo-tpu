"""The causal engine on a tiny Wan pipeline (blocks, shots, switches, cuts) and
the release-checkpoint converter (original Wan names, LoRA merge)."""

import copy
import dataclasses
import os

import numpy as np
import pytest
import torch

from conftest import FAKE_CATALOG
from fvtpu import causal, convert
from fvtpu.catalog import Catalog
from fvtpu.engines.base import Progress
from fvtpu.engines.causal import CausalEngine, latent_frames, shot_plan
from tiny import tiny_wan_pipeline, tiny_wan_transformer


def _engine(preset, frames=21, size=(64, 32)):
    cat = copy.deepcopy(FAKE_CATALOG)
    m = cat["models"][1]
    m.update(tpu={"kind": "causal", "preset": preset}, sizes=[list(size)], default_size=list(size),
             frames={"grid": "12n+9", "min": 9, "max": 45, "default": frames}, knobs=[])
    c = Catalog(cat)
    pipe = tiny_wan_pipeline()
    e = CausalEngine(c.model("fake-long"), dev=torch.device("cpu"), dtype=torch.float32, pipe=pipe)
    e.load(Progress("causal", "x"))
    return c, e


def test_shot_plan_rules():
    # Unsized shots share the rest, the first ones take the remainder.
    assert shot_plan([{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}], 7, 16, 3) == [0, 0, 0, 1, 1, 2, 2]
    # Sized: max(1, round(s·fps / (4·block))) blocks; the unsized one takes what is left.
    assert shot_plan([{"prompt": "a", "seconds": 1.5}, {"prompt": "b"}], 5, 16, 3) == [0, 0, 1, 1, 1]
    # A long script is truncated; a short one extends its last shot; zero-length kept as zero.
    assert shot_plan([{"prompt": "a", "seconds": 3}, {"prompt": "b", "seconds": 3}], 3, 16, 3) == [0, 0, 0]
    assert shot_plan([{"prompt": "a", "seconds": 0.75}, {"prompt": "b", "seconds": 0}], 3, 16, 3) == [0, 0, 0]
    assert latent_frames(165) == 42 and latent_frames(253) == 64


def test_self_forcing_rollout_is_deterministic():
    c, e = _engine("self_forcing")
    job = c.validate({"model": "fake-long", "prompt": "a fox in snow", "seed": 2})
    seen = []
    a = e.generate(job, Progress("causal", "x", emit=lambda s: seen.append(s["frames"])))
    b = e.generate(job, Progress("causal", "x"))
    assert a.clip.frames.shape == (21, 32, 64, 3)
    assert np.array_equal(a.clip.frames, b.clip.frames)
    assert len(a.timings["blocks_s"]) == 2 and max(seen) == 21


def test_longlive_switch_recaches_and_changes_the_clip():
    c, e = _engine("longlive", frames=33)
    one = c.validate({"model": "fake-long", "prompt": "a fox", "seed": 1})
    two = dataclasses.replace(one, shots=({"prompt": "a fox"}, {"prompt": "a red car at night"}))
    calls = []
    orig = causal.CausalRollout.switch_prompt

    def spy(self, enc):
        calls.append(self.next_frame)
        return orig(self, enc)

    causal.CausalRollout.switch_prompt = spy
    try:
        a = e.generate(one, Progress("causal", "x"))
        b = e.generate(two, Progress("causal", "x"))
    finally:
        causal.CausalRollout.switch_prompt = orig
    assert calls == [6]  # 9 latent frames, shots of 2 + 1 blocks: the switch before block 3
    assert not np.array_equal(a.clip.frames, b.clip.frames)


def test_history_forcing_and_sfwan_presets_run():
    for preset in ("history_forcing_plain", "history_forcing_memrope", "sfwan_clip", "longlive_infinity"):
        c, e = _engine(preset)
        r = e.generate(c.validate({"model": "fake-long", "prompt": "waves", "seed": 0}), Progress("causal", "x"))
        assert r.clip.frames.shape == (21, 32, 64, 3), preset


def _to_original(sd):
    """Inverse of convert.RENAMES (test helper): diffusers names -> original Wan names."""
    inv = [
        ("condition_embedder.time_embedder.linear_1", "time_embedding.0"), ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
        ("condition_embedder.text_embedder.linear_1", "text_embedding.0"), ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
        ("condition_embedder.time_proj", "time_projection.1"), ("proj_out", "head.head"),
        ("ffn.net.0.proj", "ffn.0"), ("ffn.net.2", "ffn.2"),
        ("attn1.to_q", "self_attn.q"), ("attn1.to_k", "self_attn.k"), ("attn1.to_v", "self_attn.v"), ("attn1.to_out.0", "self_attn.o"),
        ("attn1.norm_q", "self_attn.norm_q"), ("attn1.norm_k", "self_attn.norm_k"),
        ("attn2.to_q", "cross_attn.q"), ("attn2.to_k", "cross_attn.k"), ("attn2.to_v", "cross_attn.v"), ("attn2.to_out.0", "cross_attn.o"),
        ("attn2.norm_q", "cross_attn.norm_q"), ("attn2.norm_k", "cross_attn.norm_k"),
    ]
    out = {}
    for k, v in sd.items():
        if k == "scale_shift_table":
            k = "head.modulation"
        elif k.startswith("blocks.") and k.endswith("scale_shift_table"):
            k = k.replace("scale_shift_table", "modulation")
        for a, b in inv:
            k = k.replace(a, b)
        if ".norm2." in k:
            k = k.replace(".norm2.", ".norm3.")
        out["model." + k] = v
    return out


def test_release_checkpoint_converts_and_merges_lora(tmp_path):
    from diffusers import WanTransformer3DModel

    ref = tiny_wan_transformer()
    cfg_dir = tmp_path / "base" / "transformer"
    ref.save_pretrained(str(cfg_dir))
    original = _to_original(ref.state_dict())
    assert any(".self_attn.q." in k for k in original) and any(".norm3." in k for k in original)
    torch.save({"generator_ema": {k: v.clone() for k, v in original.items()}, "generator": {k: v.clone() * 0 for k, v in original.items()}}, tmp_path / "ckpt.pt")
    # Self-Forcing / History Forcing read generator_ema; LongLive reads generator.
    st = convert.to_diffusers(convert.load_state(tmp_path / "ckpt.pt", convert.PREFER_EMA))
    model = convert.build_transformer(cfg_dir, st, torch.float32)
    for k, v in ref.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k
    # Computed buffers (RoPE tables) are real, not left on meta, and the model runs.
    assert not any(t.is_meta for t in model.buffers())
    for (n, b1), (_, b2) in zip(model.named_buffers(), ref.named_buffers()):
        assert torch.equal(b1, b2), n
    from fvtpu import causal

    causal.keep_host_rope(model)
    # LoRA in PEFT names over original Wan modules: W += (alpha / r) · B @ A.
    a = torch.randn(4, 24)
    b = torch.randn(24, 4)
    lora = {"base_model.model.blocks.0.self_attn.q.lora_A.default.weight": a, "base_model.model.blocks.0.self_attn.q.lora_B.default.weight": b}
    merged = convert.build_transformer(cfg_dir, st, torch.float32, [(lora, 1.0, 8.0)])
    delta = merged.blocks[0].attn1.to_q.weight - ref.blocks[0].attn1.to_q.weight
    assert torch.allclose(delta, 2.0 * (b @ a), atol=1e-5)
    with pytest.raises(KeyError):
        convert.build_transformer(cfg_dir, {k: v for k, v in st.items() if "blocks.0.ffn" not in k}, torch.float32)
    # The cache rebuilds nothing the second time.
    builds = []
    os.environ["FVTPU_CONVERT_CACHE"] = str(tmp_path / "cache")
    try:
        s1 = convert.cached(["k"], lambda: (builds.append(1), {"w": torch.ones(2)})[1], torch.float32)
        s2 = convert.cached(["k"], lambda: (builds.append(1), {"w": torch.zeros(2)})[1], torch.float32)
    finally:
        del os.environ["FVTPU_CONVERT_CACHE"]
    assert builds == [1] and torch.equal(s1["w"], s2["w"])
