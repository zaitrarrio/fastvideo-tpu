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
