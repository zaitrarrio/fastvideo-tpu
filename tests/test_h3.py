"""The H3 engine on tiny random-weight MiniMax-H3 components (no Qwen3-VL:
precomputed prompt embeddings), and its schedule / adapter pieces."""

import copy
import dataclasses

import numpy as np
import pytest
import torch

from conftest import FAKE_CATALOG
from fvtpu.catalog import Catalog
from fvtpu.engines.base import Progress
from fvtpu.engines import h3

TEXT_DIM = 24
TINY_TRANSFORMER = dict(
    num_attention_heads=2, attention_head_dim=16, hidden_size=32, num_layers=2, num_refiner_layers=1, ffn_dim=48,
    in_channels=4, audio_in_channels=6, patch_size=(1, 2, 2), text_dim=TEXT_DIM, freq_dim=16,
    time_embed_hidden_dim=32, time_embed_dim=24, rope_freq_dim=2, rope_theta=10000.0,
)
TINY_VAE = dict(
    in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8,) * 6, layers_per_block=1,
    spatial_downsample_factors=(2, 2, 1, 1, 1, 1), temporal_downsample_factors=(1, 2, 2, 1, 1, 1), norm_num_groups=2,
    decoder_num_layers=2, decoder_num_attention_heads=2, decoder_attention_head_dim=16, decoder_num_register_tokens=4,
    decoder_ffn_mult=2, decoder_rope_theta=100.0, decoder_rope_dim_ratio=0.75, decoder_norm_eps=1e-5,
    clip_length=17, token_drop=3, latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4,
)
TINY_AUDIO_VAE = dict(
    encoder_dim=4, encoder_rates=(2, 4, 4, 5, 5), latent_dim=12, latent_channels=6, num_attention_heads=2,
    decoder_dim=128, decoder_rates=(5, 5, 2, 2, 2, 2, 2), decoder_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
    resblock_kernel_sizes=(3, 7, 11), resblock_dilation_sizes=((1, 3, 5),) * 3,
    sampling_rate=32000, latents_mean=[0.0] * 6, latents_std=[1.0] * 6,
)


def tiny_components(seed=0):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Transformer3DModel

    torch.manual_seed(seed)
    return dict(
        transformer=MiniMaxH3Transformer3DModel(**TINY_TRANSFORMER).eval(),
        vae=AutoencoderKLMiniMaxH3(**TINY_VAE).eval(),
        audio_vae=AutoencoderKLMiniMaxH3Audio(**TINY_AUDIO_VAE).eval(),
    )


def _engine(recipe, comps=None):
    cat = copy.deepcopy(FAKE_CATALOG)
    m = cat["models"][0]
    m.update(tpu=dict(recipe, kind="h3"), sizes=[[32, 32]], default_size=[32, 32], fps=24, audio=True,
             frames={"grid": "17n+5", "min": 124, "max": 124, "default": 124}, knobs=[])
    c = Catalog(cat)
    e = h3.H3Engine(c.model("fake-a"), dev=torch.device("cpu"), dtype=torch.float32, components=comps or tiny_components())
    e.load(Progress("h3", "x"))
    return c, e


def _job(c, seed=0):
    job = c.validate({"model": "fake-a", "prompt": "a fox", "seed": seed})
    g = torch.Generator().manual_seed(1234)
    inputs = dict(_prompt_embeds=torch.randn(1, 7, TEXT_DIM, generator=g), _text_token_tags=torch.ones(7, dtype=torch.long))
    return dataclasses.replace(job, inputs=inputs)


def test_dmd_and_pdd_sigmas():
    v = h3.dmd_sigmas([999, 874, 749, 624, 500, 375, 250, 125], 10.0)
    assert [round(float(x), 6) for x in v] == [0.9999, 0.985788, 0.967575, 0.943168, 0.909091, 0.857143, 0.769231, 0.588235, 0.0]
    plan = h3.pdd_plan([0, 4, 8, 12, 16, 20, 24, 28, 32], 12.0, 3.0)
    assert [round(float(x), 6) for x in plan["video_sigmas"]] == [0.999, 0.987247, 0.972, 0.951429, 0.922154, 0.877171, 0.7992, 0.630947, 0.0]
    assert [round(float(x), 6) for x in plan["audio_sigmas"]] == [0.999, 0.953591, 0.8991, 0.8325, 0.74925, 0.642214, 0.4995, 0.2997, 0.0]
    # Fine intervals sum to the whole ladder.
    assert sum(plan["video_weights"]) == pytest.approx(-0.999, abs=1e-9)  # σ falls; normalised per block


def test_uniform_t2va_with_audio():
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "uniform", "points": 3}})
    r = e.generate(_job(c), Progress("h3", "x"))
    assert r.clip.frames.shape == (124, 32, 32, 3)
    assert r.clip.audio.shape == (2, round(124 / 24 * 40) * 800) and r.clip.sample_rate == 32000


def test_dmd_schedule_runs_the_rungs():
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "dmd", "rungs": [999, 749, 500, 250]}, "video_shift": 10.0})
    e.generate(_job(c), Progress("h3", "x"))
    pipe = e.pipes["t2va"]
    assert len(pipe.scheduler.timesteps) == 4
    assert float(pipe.scheduler.sigmas[1]) == pytest.approx(float(h3.shift_f32(0.749, 10.0)), abs=1e-6)


def test_renoise_is_seeded():
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "renoise", "knots": [1000, 750, 500, 250]}})
    a = e.generate(_job(c, 5), Progress("h3", "x"))
    b = e.generate(_job(c, 5), Progress("h3", "x"))
    d = e.generate(_job(c, 6), Progress("h3", "x"))
    assert np.array_equal(a.clip.frames, b.clip.frames)
    assert not np.array_equal(a.clip.frames, d.clip.frames)


def test_pdd_heads_are_fused_per_step():
    comps = tiny_components()
    tr = comps["transformer"]
    g = torch.Generator().manual_seed(3)
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "pdd", "indices": [0, 4, 8]}}, comps)
    e.wide = {
        "video": (torch.randn(8 * tr.proj_out.out_features, tr.proj_out.in_features, generator=g) * 0.05, torch.randn(8 * tr.proj_out.out_features, generator=g) * 0.05),
        "audio": (torch.randn(8 * tr.audio_proj_out.out_features, tr.audio_proj_out.in_features, generator=g) * 0.05, torch.randn(8 * tr.audio_proj_out.out_features, generator=g) * 0.05),
    }
    r = e.generate(_job(c), Progress("h3", "x"))
    assert np.isfinite(r.clip.frames).all()
    w, _ = h3.fuse_pdd_head(*e.wide["video"], h3.pdd_plan([0, 4, 8], 12.0, 3.0)["video_weights"], 4, 8)
    assert torch.allclose(tr.proj_out.weight, w)


def test_patch_never_adds_blocks():
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks

    for wf in ("t2va", "fl2va", "ref2va"):
        blocks = MiniMaxH3Blocks().get_workflow(wf)
        before = [p for *_, p in h3.iter_blocks(blocks)]
        cls = h3._set_timesteps_cls()
        n = h3.patch_blocks(blocks, set_timesteps=lambda: cls([1.0, 0.0], [1.0, 0.0]), scheduler_step=lambda: h3._scheduler_step_cls()(torch.Generator()))
        assert n == 2
        assert [p for *_, p in h3.iter_blocks(blocks)] == before


def test_trim_adaln_and_fastvideo_lora():
    tr = h3.make_trim_transformer(TINY_TRANSFORMER, 4)
    assert isinstance(tr.transformer_blocks[0].adaln_proj.linear, h3.FactorizedAdaLnLinear)
    keys = set(tr.state_dict())
    assert "transformer_blocks.0.adaln_proj.linear.proj.weight" in keys and "adaln_basis.weight" in keys
    assert set(h3.trim_state_rename({"transformer_blocks.0.adaln_proj.linear.weight": 0, "norm_out.linear.bias": 0})) == {
        "transformer_blocks.0.adaln_proj.linear.proj.weight", "norm_out.linear.proj.bias"}

    base = tiny_components()["transformer"]
    q = base.transformer_blocks[0].attn.to_q
    w0 = q.weight.detach().clone()
    sd = {
        "diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight": torch.randn(4, q.in_features),
        "diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight": torch.randn(q.out_features, 4),
        "proj_in.diff_b": torch.ones_like(base.proj_in.bias),
        "transformer_blocks.0.attn.to_gate_compress.set_weight": torch.zeros(1),
    }
    b0 = base.proj_in.bias.detach().clone()
    h3.merge_fastvideo_lora_v2(base, sd)
    ba = sd["diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight"] @ sd["diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight"]
    assert torch.allclose(q.weight - w0, ba, atol=1e-5)
    assert torch.allclose(base.proj_in.bias - b0, torch.ones_like(b0))
    with pytest.raises(KeyError):
        h3.merge_fastvideo_lora_v2(base, {"x.unknown": torch.zeros(1)})


def test_lightx2v_alpha_stripped():
    sd = {"transformer_blocks.0.attn.to_q.lora_A.default.weight": 1, "transformer_blocks.0.attn.to_q.alpha": 2}
    assert h3.lightx2v_state(sd) == {"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": 1}


def test_unsupported_recipe_refuses():
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "uniform"}, "unsupported": "Regenerate-2K is not ported to TPU yet"})
    from fvtpu.catalog import JobError

    with pytest.raises(JobError, match="not ported"):
        e.generate(_job(c), Progress("h3", "x"))


class _FakeTae(torch.nn.Module):
    """Records what it was given; emits 124 grey frames at 16x (taeh3's shape)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = None

    def decode_video(self, x, parallel=True, show_progress_bar=False):
        self.seen = x
        n, t, c, h, w = x.shape
        return torch.full((n, 124, 3, h * 16, w * 16), 0.5)


def test_taeh3_replaces_the_video_decode(monkeypatch):
    from fvtpu import tae as tae_mod

    fake = _FakeTae()
    monkeypatch.setattr(tae_mod, "load_tae", lambda *a, **k: fake)
    monkeypatch.setattr(tae_mod, "decode_video", lambda t, x, chunk=None: t.decode_video(x))
    c, e = _engine({"pipeline": "minimax", "schedule": {"type": "uniform", "points": 2}, "decoder": "taeh3", "synthetic": True})
    r = e.generate(_job(c), Progress("h3", "x"))
    assert fake.seen is not None and fake.seen.shape[2] == 4  # NTCHW, the tiny model's 4 latent channels
    assert r.clip.frames.shape[0] == 124 and int(r.clip.frames[0, 0, 0, 0]) in (127, 128)


def test_a_new_transformer_partition_evicts_the_loaded_one():
    """ref2va's transformer_ref after t2va's transformer: the loaded pipelines
    go first (two 66 GB transformers do not fit a v6e-8 beside the rest)."""

    class Pipe:
        def __init__(self, names, **mods):
            self.pretrained_component_names = names
            for k, v in mods.items():
                setattr(self, k, v)

    eng = h3.H3Engine.__new__(h3.H3Engine)
    eng.shared, eng.pipes = {}, {}
    t2va = Pipe(["text_encoder", "transformer", "vae"])
    ref2va = Pipe(["text_encoder", "transformer_ref", "vae"])
    fl2va = Pipe(["text_encoder", "transformer", "vae"])
    assert not eng._evict_for(t2va)  # nothing loaded yet
    eng.pipes["t2va"] = Pipe([], transformer=torch.nn.Linear(1, 1))
    assert not eng._evict_for(fl2va)  # shares the loaded transformer
    assert eng._evict_for(ref2va)
    eng.shared = {"transformer_ref": torch.nn.Linear(1, 1)}  # an Omni-style shared transformer_ref
    assert not eng._evict_for(ref2va)


def test_pdd_head_copy_into_a_sharded_parameter(tmp_path):
    """PDD heads are copied into proj_out before each step; under FSDP that
    weight is a DTensor and a plain copy_ refuses it."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    own = not dist.is_initialized()
    if own:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        p = torch.nn.Parameter(distribute_tensor(torch.zeros(4, 3), mesh, [Shard(0)]))
        v = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        h3._copy_into(p, v)
        torch.testing.assert_close(p.data.full_tensor(), v)
        q = torch.nn.Parameter(torch.zeros(4, 3, dtype=torch.bfloat16))
        h3._copy_into(q, v)
        torch.testing.assert_close(q.data, v.bfloat16())
    finally:
        if own:
            dist.destroy_process_group()


def test_trim_factors_stay_float16_through_the_cast():
    """Every Trim factor keeps float16 after the bf16 cast, norm_out's
    included (its name has no "adaln"), and a forward runs."""
    tr = h3._cast_keep_fp32(h3.make_trim_transformer(TINY_TRANSFORMER, 4), torch.bfloat16)
    assert tr.norm_out.linear.proj.weight.dtype == torch.float16
    assert tr.transformer_blocks[0].adaln_proj.linear.proj.weight.dtype == torch.float16
    assert tr.adaln_basis.weight.dtype == torch.float16
    ln = tr.norm_out.linear
    temb = torch.randn(1, tr.adaln_basis.in_features, dtype=torch.bfloat16)
    assert ln(temb).dtype == torch.bfloat16


def test_pika_references_use_pikas_classes(tmp_path):
    """Pika's ref2va blocks refuse MiniMax-H3's reference classes."""
    from PIL import Image
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference
    from diffusers.modular_pipelines.pika_h3_flex.references import PikaH3FlexImageReference

    f = tmp_path / "ref.png"
    Image.new("RGB", (8, 8), (200, 20, 20)).save(f)
    job = dataclasses.make_dataclass("J", [("inputs", dict)])({"references": [{"path": str(f)}]})
    eng = h3.H3Engine.__new__(h3.H3Engine)
    eng.recipe = {"pipeline": "pika"}
    assert isinstance(eng._references(job)[0], PikaH3FlexImageReference)
    eng.recipe = {"pipeline": "minimax"}
    assert isinstance(eng._references(job)[0], MiniMaxH3ImageReference)
