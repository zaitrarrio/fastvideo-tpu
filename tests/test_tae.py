"""Chunked TAEHV decoding equals taehv's one-shot parallel decode exactly."""

import pytest
import torch

from fvtpu.tae import decode_video, load_tae


@pytest.mark.parametrize("arch,t,hw", [("taew2_1", 7, 8), ("taew2_2", 6, 8), ("taeh3", 10, 8), ("taeltx2_3_wide", 5, 4)])
@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_chunked_decode_is_exact(arch, t, hw, chunk):
    torch.manual_seed(0)
    tae = load_tae(None, arch, torch.device("cpu"), torch.float64)
    for p in tae.parameters():  # random weights: a non-trivial memory path
        p.data.normal_(0, 0.05)
    x = torch.randn(1, t, tae.latent_channels, hw, hw, dtype=torch.float64)
    with torch.no_grad():
        ref = tae.decode_video(x, parallel=True, show_progress_bar=False)
        got = decode_video(tae, x, chunk)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=0, atol=1e-10)  # f64: conv algorithms vary with batch size in f32
