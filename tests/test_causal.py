"""fvtpu.causal against longlive-rs's fixtures (tests/fixtures/README.md)."""

from pathlib import Path

import pytest
import torch
from diffusers import WanTransformer3DModel
from safetensors.torch import load_file

from fvtpu.causal import CausalConfig, CausalRollout, LayerCache, Policy, causal_forward, keep_host_rope, wan_flow_unipc, warp_self_forcing

FIX = Path(__file__).parent / "fixtures"
TOL = 1e-4


def _tiny(**kw):
    cfg = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4, out_channels=4, text_dim=16, freq_dim=16,
               ffn_dim=40, num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=64)
    cfg.update(kw)
    return WanTransformer3DModel(**cfg).eval()


def _load(name):
    d = load_file(str(FIX / name))
    tr = _tiny()
    sd = {k: v for k, v in d.items() if k in tr.state_dict()}
    assert not set(tr.state_dict()) - set(sd)
    tr.load_state_dict(sd)
    return tr, d


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def test_schedules():
    assert [round(t, 3) for t in warp_self_forcing()] == [1000.0, 937.5, 833.333, 625.0]
    assert wan_flow_unipc(4, 5.0).timesteps.tolist() == [999, 937, 833, 624]


@pytest.mark.parametrize("static", [False, True])
def test_self_forcing_ring(static):
    tr, d = _load("wan_causal_tiny.safetensors")
    ctx = d["input.context"][None]
    caches = [LayerCache(3, 1, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    pol = Policy(static=static)
    original_buffers = [(cache.k, cache.v) for cache in caches]
    for blk in range(4):
        for i, t in enumerate([757.0, 500.0, 0.0]):
            v = causal_forward(tr, d[f"input.x.{blk}.{i}"][None], [t], ctx, caches, blk, pol)
            assert (v[0] - d[f"expected.v.{blk}.{i}"]).abs().max().item() < TOL
    if static:
        assert all(cache.k is k and cache.v is v for cache, (k, v) in zip(caches, original_buffers))


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("name,cap,sink,mode,v2", [
    ("switch", 4, 1, "window", False), ("infinity", 4, 1, "relative", False),
    ("shots", 6, 2, "window", True), ("i2v", 6, 2, "window", True), ("memory", 6, 2, "window", True)])
def test_longlive_scenarios(static, name, cap, sink, mode, v2):
    tr, d = _load("longlive_tiny.safetensors")
    ctx = [d["input.context.a"][None], d["input.context.b"][None]]
    pol = Policy(mode=mode, v2=v2, static=static)
    caches = [LayerCache(cap, sink, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    k = 0
    while f"{name}.{k}.meta" in d:
        kind, start, frames, prompt, t0, tf0, trest = d[f"{name}.{k}.meta"].tolist()
        kind, start, frames, prompt = int(kind), int(start), int(frames), int(prompt)
        if kind in (0, 1):
            pol.t_offset = t0 - start
            v = causal_forward(tr, d[f"{name}.{k}.x"][None], [tf0] + [trest] * (frames - 1), ctx[prompt], caches, start, pol)
            assert (v[0] - d[f"{name}.{k}.v"]).abs().max().item() < TOL, (name, k)
        elif kind == 2:
            for c in caches:
                c.pinned_start, c.pinned_len = c.local_end - frames * 24, frames * 24
        elif kind == 3:
            for c in caches:
                c.reset()
        k += 1
    assert k > 0


@pytest.mark.parametrize("static", [False, True])
def test_memrope(static):
    tr, d = _load("wan_memrope_tiny.safetensors")
    ctx = d["input.context"][None]
    caches = [LayerCache(7, 1, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    pol = Policy(mode="memrope", static=static)
    for blk in range(6):
        for i, t in enumerate([757.0, 500.0, 0.0]):
            v = causal_forward(tr, d[f"input.x.{blk}.{i}"][None], [t] * 2, ctx, caches, blk * 2, pol, sink_frames=1)
            assert (v[0] - d[f"expected.v.{blk}.{i}"]).abs().max().item() < TOL


def test_unipc_matches_release():
    d = load_file(str(FIX / "unipc.safetensors"))
    k = 0
    while f"case{k}.meta" in d:
        steps, shift, clamp, image = d[f"case{k}.meta"].tolist()
        s = wan_flow_unipc(int(steps), shift)
        assert s.timesteps.float().tolist() == d[f"case{k}.timesteps"].tolist()
        x = d[f"case{k}.x"].view(1, 2, 8).clone()
        for i, t in enumerate(s.timesteps):
            if clamp:
                x[0, 0, 0] = image
            x = s.step(d[f"case{k}.flows"][i].view(1, 2, 8), t, x, return_dict=False)[0]
            if clamp:
                x[0, 0, 0] = image
            assert (x.flatten() - d[f"case{k}.samples"][i]).abs().max().item() < 1e-5
        k += 1


@pytest.mark.parametrize("ch", [4, 48])
def test_first_block_equals_diffusers(ch):
    torch.manual_seed(0)
    tr = _tiny(in_channels=ch, out_channels=ch)
    x, enc = torch.randn(1, ch, 3, 8, 12), torch.randn(1, 8, 16)
    ref = tr(x, torch.tensor([600.0]), enc, return_dict=False)[0]
    caches = [LayerCache(6, 3, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    assert (causal_forward(tr, x, [600.0] * 3, enc, caches, 0, Policy()) - ref).abs().max().item() < TOL


def test_host_rope_survives_cast():
    torch.manual_seed(0)
    tr = _tiny()
    x, enc = torch.randn(1, 4, 3, 8, 12), torch.randn(1, 8, 16)
    caches = [LayerCache(6, 3, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    a = causal_forward(tr, x, [600.0] * 3, enc, caches, 0, Policy())
    keep_host_rope(tr)
    assert tr.rope.freqs_cos.dtype == torch.float32
    caches = [LayerCache(6, 3, 24, 2, 12, torch.float32, "cpu") for _ in tr.blocks]
    b = causal_forward(tr, x, [600.0] * 3, enc, caches, 0, Policy())
    assert torch.equal(a, b)


def test_static_equals_sliced_with_switch():
    out = []
    for static in (False, True):
        torch.manual_seed(5)
        tr = _tiny()
        ea, eb = torch.randn(1, 8, 16), torch.randn(1, 8, 16)
        cfg = CausalConfig(block_frames=2, cap_frames=6, sink_frames=2, timesteps=(1000.0, 937.5, 833.3333, 625.0))
        r = CausalRollout(tr, cfg, (8, 12), torch.Generator().manual_seed(1), static=static)
        lat = []
        for b in range(6):
            lat.append(r.next_block(ea if b < 3 else eb))
            if b == 2:
                r.switch_prompt(eb)
        out.append(torch.cat(lat, 2))
    assert (out[0] - out[1]).abs().max().item() < TOL


def test_longlive2_cut_pins_and_offsets():
    torch.manual_seed(3)
    tr = _tiny(in_channels=48, out_channels=48)
    r = CausalRollout(tr, CausalConfig.longlive2(), (8, 12), torch.Generator().manual_seed(3))
    e1, e2 = torch.randn(1, 8, 16), torch.randn(1, 8, 16)
    blocks = [r.next_block(e1), r.next_block(e1), r.next_block(e2, scene_cut=True), r.next_block(e2)]
    assert torch.cat(blocks, 2).shape == (1, 48, 32, 8, 12)
    assert r.shot == 1 and r.caches[0].pinned_len == 8 * 24
