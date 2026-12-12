"""Splash padding: real queries never see padded keys, the output matches SDPA."""

import torch
import torch.nn.functional as F

from fvtpu import attention


def fake_splash(q, k, v, *, scale=None, is_causal=False, segment_ids=None):
    # The splash contract: (B, H, L, D) with L a multiple of 128; a query
    # attends only keys of its own segment.
    assert q.shape[2] % 128 == 0 and q.shape == k.shape
    mask = None
    if segment_ids is not None:
        mask = (segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, is_causal=is_causal)


def test_padded_self_attention_matches_sdpa(monkeypatch):
    monkeypatch.setattr(attention, "_splash", lambda: fake_splash)
    torch.manual_seed(0)
    for length in (128, 77, 300):
        q, k, v = (torch.randn(2, 3, length, 16) for _ in range(3))
        got = attention.splash_attention(q, k, v)
        want = F.scaled_dot_product_attention(q, k, v)
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_cross_attention_goes_to_sdpa():
    q, k, v = torch.randn(1, 2, 50, 8), torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8)
    torch.testing.assert_close(attention.sdpa(q, k, v), F.scaled_dot_product_attention(q, k, v))


def test_install_keeps_cpu_path_unchanged():
    attention.install()
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    q, k, v = (torch.randn(1, 40, 2, 8) for _ in range(3))  # diffusers layout (B, L, H, D)
    got = dispatch_attention_fn(q, k, v)
    want = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(got, want)
