"""The LTX engine on tiny LTX-2.5-shaped components: one / two stages, image
conditioning, frozen-audio A2V, Ingredients ref2v, and its numeric pieces."""

import base64
import copy
import dataclasses
import io
import math
import wave

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import FAKE_CATALOG
from fvtpu.catalog import Catalog, JobError
from fvtpu.engines import ltx
from fvtpu.engines.base import Progress
from tiny_ltx import tiny_ltx, tiny_text


def _catalog(recipe, sizes, tasks):
    cat = copy.deepcopy(FAKE_CATALOG)
    cat["tasks"].update({
        "fl2v": {"inputs": ["first_image", "last_image"], "optional": ["last_image"]},
        "a2v": {"inputs": ["audio"]},
        "ref2v": {"inputs": ["references"]},
        "extend": {"inputs": ["video"]},
    })
    m = cat["models"][0]
    m.update(tpu=dict(recipe, kind="ltx"), sizes=sizes, default_size=sizes[0], tasks=tasks, fps=24, audio=True, knobs=[],
             frames={"grid": "8n+1", "min": 9, "max": 17, "default": 17})
    return Catalog(cat)


def _engine(recipe, sizes=([128, 128],), tasks=("t2v",)):
    c = _catalog(recipe, [list(s) for s in sizes], list(tasks))
    pipe, up = tiny_ltx()
    e = ltx.LtxEngine(c.model("fake-a"), dev=torch.device("cpu"), dtype=torch.float32, pipe=pipe, upsampler=up if recipe.get("two_stage") else None)
    e.load(Progress("ltx", "x"))
    return c, e


def _job(c, **kw):
    job = c.validate({"model": "fake-a", "prompt": "a fox", "seed": 3, **kw})
    pe, pm = tiny_text()
    return dataclasses.replace(job, inputs={**job.inputs, "_prompt_embeds": pe, "_prompt_attention_mask": pm})


def _png(color, size=(128, 128)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return {"b64": base64.b64encode(buf.getvalue()).decode()}


def _wav(seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    pcm = (np.sin(2 * math.pi * 440 * t) * 12000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return {"b64": base64.b64encode(buf.getvalue()).decode()}


def test_ltx_core_sigmas_and_pad():
    s = ltx.ltx_core_sigmas(30)
    assert len(s) == 30
    want = [1.0, 0.994957, 0.989603, 0.983908, 0.97784, 0.971358, 0.964421, 0.956978, 0.948972, 0.940336, 0.930994, 0.920854,
            0.90981, 0.897735, 0.884479, 0.869858, 0.853651, 0.835584, 0.815319, 0.792427, 0.766363, 0.736418, 0.701656,
            0.660813, 0.612141, 0.553148, 0.480164, 0.387541, 0.26612, 0.1]
    assert s == pytest.approx(want, abs=2e-6)
    assert ltx.pad64(832, 480) == (832, 512) and ltx.pad64(1280, 720) == (1280, 768) and ltx.pad64(1920, 1080) == (1920, 1088)


def test_mel_front_end():
    assert float(ltx._hz_to_mel_slaney(1000.0)) == pytest.approx(15.0)
    assert float(ltx._mel_to_hz_slaney(ltx._hz_to_mel_slaney(3000.0))) == pytest.approx(3000.0)
    fb = ltx.mel_filterbank(513, 0.0, 8000.0, 64, 16000)
    assert fb.shape == (513, 64) and (fb >= 0).all() and (fb.sum(0) > 0).all()
    wav = torch.randn(1, 16000)
    mel = ltx.waveform_to_mel(wav)
    assert mel.shape == (1, 2, 101, 64)  # center=True: N / hop + 1 frames


def test_single_stage_t2v():
    c, e = _engine({})
    r = e.generate(_job(c), Progress("ltx", "x"))
    assert r.clip.frames.shape == (17, 128, 128, 3)
    assert r.clip.sample_rate == 48000 and r.clip.audio.shape[0] == 2
    assert abs(r.clip.audio.shape[1] - 17 / 24 * 48000) < 0.1 * 48000
    assert len(r.timings["steps_s"]) == len(ltx.DISTILLED)
    r2 = e.generate(_job(c), Progress("ltx", "x"))
    assert np.array_equal(r.clip.frames, r2.clip.frames)


def test_two_stage_pads_and_crops():
    c, e = _engine({"two_stage": True}, sizes=([96, 64],))
    seen = []
    orig = e.patch.orig

    def spy(*a, **k):
        seen.append(tuple(k["hidden_states"].shape))
        return orig(*a, **k)

    e.patch.orig = spy
    r = e.generate(_job(c), Progress("ltx", "x"))
    assert r.clip.frames.shape == (17, 64, 96, 3)  # generated at 128x64, center-cropped
    assert len(seen) == len(ltx.DISTILLED) + len(ltx.STAGE2)
    assert seen[0][1] * 4 == seen[-1][1]  # stage 2 has 4x the tokens of stage 1


def test_i2v_two_stage_routes_timesteps():
    c, e = _engine({"two_stage": True}, tasks=("t2v", "i2v", "fl2v"))
    r = e.generate(_job(c, task="fl2v", inputs={"first_image": _png((200, 20, 20)), "last_image": _png((20, 20, 200))}), Progress("ltx", "x"))
    assert r.clip.frames.shape == (17, 128, 128, 3)
    assert not e.patch.routing  # reset after the job


def test_a2v_freezes_audio_and_passes_it_through():
    c, e = _engine({}, tasks=("a2v",))
    seen = []
    orig = e.patch.orig

    def spy(*a, **k):
        seen.append((k["audio_timestep"].abs().max().item(), k["audio_hidden_states"].clone()))
        return orig(*a, **k)

    e.patch.orig = spy
    r = e.generate(_job(c, task="a2v", inputs={"audio": _wav(1.0)}), Progress("ltx", "x"))
    assert all(t == 0.0 for t, _ in seen)
    assert all(torch.equal(seen[0][1], h) for _, h in seen)  # the same clean tokens every step
    assert r.clip.sample_rate == 48000 and r.clip.audio.shape == (2, round(17 / 24 * 48000))
    # Pass-through: the input tone, not the vocoder.
    spec = np.abs(np.fft.rfft(r.clip.audio[0]))
    assert abs(np.argmax(spec) * 48000 / r.clip.audio.shape[1] - 440) < 5
    with pytest.raises(JobError, match="shorter"):
        e.generate(_job(c, task="a2v", inputs={"audio": _wav(0.2)}), Progress("ltx", "x"))


def test_ref2v_appends_reference_tokens():
    c, e = _engine({"two_stage": True}, tasks=("ref2v",))
    seen = []
    orig = e.patch.orig

    def spy(*a, **k):
        seen.append(k["hidden_states"].shape[1])
        return orig(*a, **k)

    e.patch.orig = spy
    r = e.generate(_job(c, task="ref2v", inputs={"references": [_png((10, 200, 10))]}), Progress("ltx", "x"))
    assert r.clip.frames.shape == (17, 128, 128, 3)
    # Stage 1 carries the target and the reference grid; stage 2 the target alone at 4x.
    assert seen[0] == 2 * (seen[-1] // 4)


def test_edits_refuse():
    c, e = _engine({}, tasks=("t2v", "extend"))
    with pytest.raises(JobError, match="not ported"):
        e.generate(_job(c, task="extend", inputs={"video": {"b64": ""}}), Progress("ltx", "x"))


def test_split_rotary_matches_diffusers():
    import torch
    from diffusers.models.transformers.transformer_ltx2 import apply_split_rotary_emb as ref

    from fvtpu.engines.ltx import split_rotary_emb

    g = torch.Generator().manual_seed(0)
    b, h, t, r = 1, 4, 6, 8
    cos, sin = torch.randn(b, h, t, r, generator=g), torch.randn(b, h, t, r, generator=g)
    x3 = torch.randn(b, t, h * 2 * r, generator=g).bfloat16()
    assert torch.equal(split_rotary_emb(x3, (cos, sin)), ref(x3, (cos, sin)))
    x4 = torch.randn(b, h, t, 2 * r, generator=g)
    assert torch.allclose(split_rotary_emb(x4, (cos, sin)), ref(x4, (cos, sin)), atol=1e-6)


def test_fl2v_ancestral_keeps_keyframe_tokens_clean():
    """Stage 1's ancestral steps must not noise the appended last-frame tokens
    (or the first-frame ones): the transformer is told they are clean."""
    c, e = _engine({"two_stage": True}, tasks=("t2v", "i2v", "fl2v"))
    seen = []
    orig = e.patch.orig

    def spy(*a, **k):
        seen.append(k["hidden_states"].detach().clone())
        return orig(*a, **k)

    e.patch.orig = spy
    e.generate(_job(c, task="fl2v", inputs={"first_image": _png((200, 20, 20)), "last_image": _png((20, 20, 200))}), Progress("ltx", "x"))
    stage1 = seen[: len(ltx.DISTILLED)]
    assert stage1[0].shape[1] == 3 * 2 * 2 + 2 * 2  # 3x2x2 base tokens + the last frame's 2x2 appended
    for h in stage1[1:]:
        torch.testing.assert_close(h[:, -1], stage1[0][:, -1], rtol=0, atol=1e-6)  # last keyframe token
        torch.testing.assert_close(h[:, 0], stage1[0][:, 0], rtol=0, atol=1e-6)  # first-frame token
