"""Tiny LTX-2.5-shaped components (random weights) for CPU tests: the 2.5 flags
(gated attention, cross-attention modulation, prompt AdaLN, split RoPE, BWE
vocoder, the x32 / x8 VAE layout) at tiny widths. Adapted from fastvideo-rs
scripts/gpu/ltx2_tiny_reference.py with the Lightricks/LTX-2.5-Diffusers configs."""

import torch
from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler, LTX2Pipeline, LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2 import LTX2LatentUpsamplerModel, LTX2TextConnectors
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

CAP, FACTOR = 8, 3   # caption_channels, text_proj_in_factor (real: 3840, 49)
VID_C, AUD_LAT_C, MEL = 4, 2, 8  # video latent ch, audio latent ch, mel bins (real 128, 8, 64)

TRANSFORMER = dict(
    in_channels=VID_C, out_channels=VID_C, patch_size=1, patch_size_t=1,
    num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16,
    vae_scale_factors=(8, 32, 32), pos_embed_max_pos=20, base_height=2048, base_width=2048,
    gated_attn=True, cross_attn_mod=True,
    audio_in_channels=AUD_LAT_C * (MEL // 4), audio_out_channels=AUD_LAT_C * (MEL // 4),
    audio_patch_size=1, audio_patch_size_t=1, audio_num_attention_heads=2, audio_attention_head_dim=4,
    audio_cross_attention_dim=8, audio_scale_factor=4, audio_pos_embed_max_pos=20,
    audio_sampling_rate=16000, audio_hop_length=160, audio_gated_attn=True, audio_cross_attn_mod=True,
    num_layers=2, activation_fn="gelu-approximate", qk_norm="rms_norm_across_heads",
    norm_elementwise_affine=False, norm_eps=1e-6, caption_channels=CAP,
    attention_bias=True, attention_out_bias=True, rope_theta=10000.0, rope_double_precision=True,
    causal_offset=1, timestep_scale_multiplier=1000, cross_attn_timestep_scale_multiplier=1000,
    rope_type="split", use_prompt_embeddings=False, perturbed_attn=True, ff_bias=False,
    audio_ff_bias=True, use_prompt_adaln_single=True, use_keyframes_abs_pos_embedding=True,
)
CONNECTORS = dict(
    caption_channels=CAP, text_proj_in_factor=FACTOR,
    video_connector_num_attention_heads=2, video_connector_attention_head_dim=8,
    video_connector_num_layers=1, video_connector_num_learnable_registers=4, video_gated_attn=True,
    audio_connector_num_attention_heads=2, audio_connector_attention_head_dim=4,
    audio_connector_num_layers=1, audio_connector_num_learnable_registers=4, audio_gated_attn=True,
    connector_rope_base_seq_len=16, rope_theta=10000.0, rope_double_precision=True,
    causal_temporal_positioning=False, rope_type="split", per_modality_projections=True,
    video_hidden_dim=16, audio_hidden_dim=8, proj_bias=True,
)
VAE = dict(  # LTX-2.5 vae/config.json layout at tiny widths
    in_channels=3, out_channels=3, latent_channels=VID_C,
    block_out_channels=(8, 16, 16, 16), decoder_block_out_channels=(8, 16, 16, 16),
    layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1, 1),
    down_block_types=("LTX2VideoDownBlock3D",) * 4,
    downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
    spatio_temporal_scaling=(True, True, True, True), decoder_spatio_temporal_scaling=(True, True, True, True),
    decoder_inject_noise=(False,) * 5, upsample_residual=(False,) * 4, upsample_factor=(2, 2, 1, 2),
    upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
    timestep_conditioning=False, patch_size=4, patch_size_t=1, resnet_norm_eps=1e-6, scaling_factor=1.0,
    encoder_causal=True, decoder_causal=False, encoder_spatial_padding_mode="zeros",
    decoder_spatial_padding_mode="zeros", spatial_compression_ratio=32, temporal_compression_ratio=8,
)
AUDIO_VAE = dict(  # ltx2_tiny_reference.py:121-126 (base_channels must equal latent_ch * mel/4)
    base_channels=4, output_channels=2, ch_mult=(1, 2, 4), num_res_blocks=1, attn_resolutions=None,
    in_channels=2, resolution=256, latent_channels=AUD_LAT_C, norm_type="pixel", causality_axis="height",
    dropout=0.0, mid_block_add_attention=False, sample_rate=16000, mel_hop_length=160, is_causal=True,
    mel_bins=MEL, double_z=True,
)
VOCODER = dict(  # 2.5 vocoder/config.json strides and rates, tiny widths
    in_channels=2 * MEL, hidden_channels=64, out_channels=2,
    upsample_kernel_sizes=[11, 4, 4, 4, 4, 4], upsample_factors=[5, 2, 2, 2, 2, 2],
    resnet_kernel_sizes=[3], resnet_dilations=[[1]], act_fn="snakebeta",
    bwe_in_channels=2 * MEL, bwe_hidden_channels=32, bwe_out_channels=2,
    bwe_upsample_kernel_sizes=[12, 11, 4, 4, 4], bwe_upsample_factors=[6, 5, 2, 2, 2],
    bwe_resnet_kernel_sizes=[3], bwe_resnet_dilations=[[1]],
    filter_length=512, hop_length=80, window_length=512, num_mel_channels=MEL,
    input_sampling_rate=16000, output_sampling_rate=48000,
)
SCHEDULER = dict(  # LTX-2.5 scheduler/scheduler_config.json
    base_image_seq_len=1024, base_shift=0.95, invert_sigmas=False, max_image_seq_len=4096, max_shift=2.05,
    num_train_timesteps=1000, shift=1.0, shift_terminal=None, stochastic_sampling=False,
    time_shift_type="exponential", use_dynamic_shifting=False,
)
UPSAMPLER = dict(in_channels=VID_C, mid_channels=32, num_blocks_per_stage=1, dims=3,
                 spatial_upsample=True, temporal_upsample=False, rational_spatial_scale=2.0,
                 use_rational_resampler=False)

def randomise(m, seed, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)




def tiny_ltx(seed=0):
    torch.manual_seed(seed)
    tr = LTX2VideoTransformer3DModel(**TRANSFORMER); randomise(tr, 1)
    co = LTX2TextConnectors(**CONNECTORS); randomise(co, 2)
    vae = AutoencoderKLLTX2Video(**VAE); randomise(vae, 3, 0.02)
    avae = AutoencoderKLLTX2Audio(**AUDIO_VAE); randomise(avae, 4, 0.02)
    voc = LTX2VocoderWithBWE(**VOCODER); randomise(voc, 5, 0.02)
    up = LTX2LatentUpsamplerModel(**UPSAMPLER); randomise(up, 6, 0.02)
    pipe = LTX2Pipeline(scheduler=FlowMatchEulerDiscreteScheduler(**SCHEDULER), vae=vae, audio_vae=avae, text_encoder=None,
                        tokenizer=None, connectors=co, transformer=tr, vocoder=voc)
    for m in (tr, co, vae, avae, voc, up):
        m.eval()
    return pipe, up


def tiny_text(seed=7, length=16):
    g = torch.Generator().manual_seed(seed)
    embeds = torch.randn(1, length, CAP * FACTOR, generator=g)
    mask = torch.ones(1, length, dtype=torch.long)
    mask[:, :4] = 0
    return embeds, mask
