"""Tiny random-weight pipelines for CPU tests. No downloads: the tokenizer is
built in code, every model from a toy config with seeded weights."""

from __future__ import annotations

import torch


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for i, w in enumerate("a the fox cat runs jumps over in snow forest river city night day red blue scene transitions".split()):
        vocab[w] = i + 3
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>", model_max_length=512)


def tiny_umt5(dim: int = 32):
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(0)
    cfg = UMT5Config(vocab_size=64, d_model=dim, d_kv=8, d_ff=64, num_layers=2, num_heads=4, relative_attention_num_buckets=8)
    return UMT5EncoderModel(cfg).eval()


def tiny_wan_transformer(in_channels=16, out_channels=16, text_dim=32, heads=2, head_dim=12, layers=2, seed=0):
    from diffusers import WanTransformer3DModel

    torch.manual_seed(seed)
    return WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=heads, attention_head_dim=head_dim, in_channels=in_channels,
        out_channels=out_channels, text_dim=text_dim, freq_dim=32, ffn_dim=32, num_layers=layers, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=256,
    ).eval()


def tiny_wan_vae(z_dim=16, wan22=False):
    from diffusers import AutoencoderKLWan

    torch.manual_seed(1)
    if wan22:
        return AutoencoderKLWan(base_dim=16, decoder_base_dim=16, z_dim=z_dim, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True],
                                is_residual=True, in_channels=12, out_channels=12, patch_size=2, scale_factor_temporal=4, scale_factor_spatial=16,
                                latents_mean=[0.0] * z_dim, latents_std=[1.0] * z_dim).eval()
    return AutoencoderKLWan(base_dim=8, z_dim=z_dim, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True],
                            latents_mean=[0.0] * z_dim, latents_std=[1.0] * z_dim).eval()


def tiny_wan_pipeline(wan22=False):
    from diffusers import UniPCMultistepScheduler, WanPipeline

    z = 48 if wan22 else 16
    vae = tiny_wan_vae(z, wan22)
    pipe = WanPipeline(
        tokenizer=tiny_tokenizer(), text_encoder=tiny_umt5(), vae=vae,
        transformer=tiny_wan_transformer(in_channels=z, out_channels=z),
        scheduler=UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0, num_train_timesteps=1000),
        expand_timesteps=wan22,
    )
    return pipe
