"""fvtpu.convert's adapter merge on original Wan / LightX2V key names."""

import pytest
import torch

from fvtpu import convert
from tiny import tiny_wan_transformer


def test_merge_lora_state_pairs_alpha_and_deltas():
    tr = tiny_wan_transformer()
    q = tr.blocks[0].attn1.to_q
    w0, b0 = q.weight.detach().clone(), q.bias.detach().clone()
    k0 = tr.blocks[1].attn2.to_k.weight.detach().clone()
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(4, q.in_features, generator=g), torch.randn(q.out_features, 4, generator=g)
    a2, b2 = torch.randn(4, k0.shape[1], generator=g), torch.randn(k0.shape[0], 4, generator=g)
    db = torch.randn(q.out_features, generator=g)
    sd = {
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight": a,
        "diffusion_model.blocks.0.self_attn.q.lora_up.weight": b,
        "diffusion_model.blocks.0.self_attn.q.alpha": torch.tensor(2.0),
        "diffusion_model.blocks.0.self_attn.q.diff_b": db,
        "diffusion_model.blocks.1.cross_attn.k.lora_A.weight": a2,
        "diffusion_model.blocks.1.cross_attn.k.lora_B.weight": b2,
    }
    n = convert.merge_lora_state(tr, sd, weight=0.5, alpha=8.0)
    assert n == 3
    torch.testing.assert_close(q.weight, w0 + 0.5 * (2.0 / 4) * b @ a)
    torch.testing.assert_close(q.bias, b0 + 0.5 * db)
    torch.testing.assert_close(tr.blocks[1].attn2.to_k.weight, k0 + 0.5 * (8.0 / 4) * b2 @ a2)


def test_merge_lora_state_refuses_unknown_keys():
    tr = tiny_wan_transformer()
    with pytest.raises(KeyError, match="neither"):
        convert.merge_lora_state(tr, {"diffusion_model.blocks.0.self_attn.q.weight": torch.zeros(1)})


def test_resolve_parts_fetches_configs_and_named_components_only(monkeypatch, tmp_path):
    import fnmatch
    import sys
    import types

    from fvtpu import weights

    seen = {}

    def fake_snapshot_download(repo, revision=None, allow_patterns=None):
        seen.update(repo=repo, revision=revision, allow=allow_patterns)
        return str(tmp_path)

    monkeypatch.delenv("FVTPU_WEIGHTS", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    weights.resolve_parts({"repo": "o/r", "revision": "a" * 40}, ["transformer", "vae"])
    assert seen["repo"] == "o/r" and seen["revision"] == "a" * 40

    def fetched(path):
        return any(fnmatch.fnmatch(path, p) for p in seen["allow"])

    for f in ["model_index.json", "transformer/config.json", "transformer/diffusion_pytorch_model-00001-of-00016.safetensors",
              "vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json", "tokenizer/tokenizer.json", "scheduler/scheduler_config.json"]:
        assert fetched(f), f
    for f in ["text_encoder/model-00001-of-00023.safetensors", "Ref2VA/transformer/x.safetensors", "transformer_ref/y.safetensors"]:
        assert not fetched(f), f


def test_block_lists_finds_nested_stacks():
    import torch

    from fvtpu import runtime

    class Lm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])

    class Enc(torch.nn.Module):  # Qwen3-VL's shape: model.language_model.layers, model.visual.blocks
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = Lm()
            self.model.visual = torch.nn.Module()
            self.model.visual.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
            self.heads = torch.nn.ModuleList([torch.nn.Linear(2, 2)])  # not a block stack

    found = runtime.block_lists(Enc())
    assert [len(b) for b in found] == [3, 1]


def test_tied_groups_put_shared_parameters_in_one_unit():
    import torch.nn as nn

    from fvtpu.runtime import _tied_groups

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(10, 4)
            self.norm = nn.LayerNorm(4)

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(4, 10, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    m = Outer()
    groups = _tied_groups(m, set())
    names = [[n for n, x in m.named_modules() if x in g] for g in groups]
    assert names == [["model.embed_tokens", "lm_head"], ["model.norm"]]


def test_stream_blocks_runs_like_the_model_and_keeps_host_weights():
    import torch
    import torch.nn as nn

    from fvtpu.runtime import stream_blocks

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 8)
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])

        def forward(self, ids):
            h = self.embed(ids)
            for layer in self.layers:
                h = layer(h)
            return h

    torch.manual_seed(0)
    m = M()
    ids = torch.arange(5)[None]
    ref = m(ids).detach()
    host = [p.data_ptr() for p in m.layers.parameters()]
    stream_blocks(m, torch.device("cpu"))
    assert torch.equal(m(ids).detach(), ref)
    assert [p.data_ptr() for p in m.layers.parameters()] == host


def test_worker_generates_without_autograd(monkeypatch):
    import torch

    from fvtpu import worker as w

    seen = {}

    class E:
        def generate(self, job, progress):
            seen["grad"] = torch.is_grad_enabled()
            raise RuntimeError("stop")

    wk = w.Worker.__new__(w.Worker)
    monkeypatch.setattr(wk, "_engine_for", lambda *a: E(), raising=False)

    class J:
        class model:
            engine, id = "x", "y"

        frames = 1

    try:
        wk.generate(J())
    except RuntimeError:
        pass
    assert seen["grad"] is False


def test_odd_dtype_submodules_get_their_own_fsdp_unit(tmp_path):
    """FSDP2 wants one dtype per unit: FastH3 Trim's float16 AdaLN factors
    inside a bfloat16 block are sharded as units of their own."""
    import torch.distributed as dist
    import torch.nn as nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from fvtpu.runtime import _odd_dtype_modules

    class Ada(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 4, dtype=torch.float16)

        def forward(self, x):
            return self.proj(x.half()[..., :2]).bfloat16()

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4, dtype=torch.bfloat16)
            self.ada = Ada()

        def forward(self, x):
            return self.a(x) + self.ada(x)

    blk = Block()
    assert _odd_dtype_modules(blk) == [blk.ada]
    assert _odd_dtype_modules(nn.Linear(2, 2)) == []
    own = not dist.is_initialized()
    if own:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        for sub in _odd_dtype_modules(blk):
            fully_shard(sub, mesh=mesh)
        fully_shard(blk, mesh=mesh)  # refused with mixed dtypes without the split
        assert blk(torch.randn(3, 4, dtype=torch.bfloat16)).dtype == torch.bfloat16
    finally:
        if own:
            dist.destroy_process_group()
