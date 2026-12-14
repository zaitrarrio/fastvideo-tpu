"""Block-causal rollouts over diffusers' `WanTransformer3DModel`: Self-Forcing,
LongLive 1.0 (prompt switches with K/V recache, Infinity-RoPE), LongLive 2.0
(8-frame blocks, shot sinks, per-shot RoPE offset, scene cuts) and History
Forcing (MemRoPE).

Nothing in diffusers is patched: `causal_forward` re-implements
`WanTransformer3DModel.forward` / `WanTransformerBlock.forward`
(transformer_wan.py, diffusers 0.43.0) with a K/V-cached self-attention. The
cache rules are transcribed from longlive-rs's PyTorch references of the
releases (`scripts/reference/make_{causal,longlive,memrope}_fixture.py`), and
`tests/test_causal.py` holds this module to the same fixtures longlive-rs's
Rust is held to (max error 0 in the sliced form, <= 1.4e-6 in the static one).

TPU: `static=True` attends over each cache's full capacity with a boolean mask
for unfilled slots, so a block size has one attention shape however full the
cache is (the sliced form recompiles per fill level). The cache bookkeeping
(`local_end`, roll offsets, pins) is host integers known before each forward.
RoPE tables are built in float64 on the host and handed over as float32:
float64 has no TPU form. Noise is drawn on the CPU so a seed is the same
clip on every device.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import UniPCMultistepScheduler, WanTransformer3DModel

SCENE_CUT_PREFIX = "The scene transitions. "  # longlive-rs script.rs (LongLive 2.0 DEFAULT_SCENE_CUT_PREFIX)


# --------------------------------------------------------------------------- RoPE
def host_rope(tr: WanTransformer3DModel):
    """The float64 RoPE tables on the host. `keep_host_rope` stashes them before
    the model moves to a TPU (whose float64 copies are cast to float32)."""
    return tr.__dict__.get("_fvtpu_host_rope", tr.rope)


def keep_host_rope(tr: WanTransformer3DModel) -> None:
    import copy

    if "_fvtpu_host_rope" not in tr.__dict__:
        tr.__dict__["_fvtpu_host_rope"] = copy.deepcopy(tr.rope).cpu()
        for name, buf in list(tr.rope.named_buffers(recurse=False)):
            if buf.dtype == torch.float64:
                setattr(tr.rope, name, buf.float())


def rope_tables(tr: WanTransformer3DModel, nf: int, pph: int, ppw: int, positions_t, device=None):
    """cos / sin `[1, nf*pph*ppw, 1, head_dim]` (float32) with temporal positions
    `positions_t` (floats, one per latent frame; may be fractional or > rope_max_seq_len)
    and diffusers' spatial table. Equals `WanRotaryPosEmbed.forward` when
    positions_t == range(nf) (diffusers transformer_wan.py:354-416)."""
    rope = host_rope(tr)
    split = [rope.t_dim, rope.h_dim, rope.w_dim]
    fc = rope.freqs_cos.split(split, dim=1)
    fs = rope.freqs_sin.split(split, dim=1)
    d = rope.t_dim
    theta = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64)[: d // 2] / d))
    pos = torch.tensor([float(p) for p in positions_t], dtype=torch.float64)
    ang = (pos[:, None] * theta[None, :]).repeat_interleave(2, dim=1)  # interleaved pairs, as diffusers
    tc, ts = ang.cos().float(), ang.sin().float()

    def build(t, sp):
        f = t.view(nf, 1, 1, -1).expand(nf, pph, ppw, -1)
        h = sp[1][:pph].float().view(1, pph, 1, -1).expand(nf, pph, ppw, -1)
        w = sp[2][:ppw].float().view(1, 1, ppw, -1).expand(nf, pph, ppw, -1)
        return torch.cat([f, h, w], dim=-1).reshape(1, nf * pph * ppw, 1, -1)

    c, s = build(tc, fc), build(ts, fs)
    return (c, s) if device is None else (c.to(device), s.to(device))


def apply_rope(x, cos, sin):
    """diffusers transformer_wan.py:104-116 (interleaved real pairs)."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos[..., 0::2].to(x.dtype if x.dtype == torch.float64 else torch.float32), sin[..., 1::2].to(torch.float32)
    x1f, x2f = x1.float(), x2.float()
    out = torch.empty_like(x)
    out[..., 0::2] = (x1f * c - x2f * s).to(x.dtype)
    out[..., 1::2] = (x1f * s + x2f * c).to(x.dtype)
    return out


# --------------------------------------------------------------------------- cache
class LayerCache:
    """One layer's token buffer `[1, cap_tokens, heads, head_dim]` (LongLive's
    `kv_cache` dict: k, v, global_end_index, local_end_index; plus the
    LongLive 2.0 pin)."""

    def __init__(self, cap_frames, sink_frames, tpf, heads, head_dim, dtype, device):
        self.tpf = tpf
        self.cap = cap_frames * tpf
        self.sink = sink_frames * tpf
        self.k = torch.zeros(1, self.cap, heads, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.reset()

    def reset(self):
        self.global_end = 0
        self.local_end = 0
        self.pinned_start = -1
        self.pinned_len = 0
        self.ema = False  # MemRoPE: memory frames initialised


@dataclasses.dataclass
class Policy:
    mode: str = "window"  # window | relative (Infinity-RoPE) | memrope
    v2: bool = False      # LongLive 2.0: effective sink grows by the pinned shot chunk; no recompute guard
    t_offset: float = 0.0  # added to every temporal RoPE position (LongLive 2.0: shot * phi)
    static: bool = False   # attend over the full buffer with a mask (TPU-friendly shapes)
    memrope_alpha: tuple = (0.01, 0.1)  # (long, short)


def _attend(q, kk, vv, valid=None):
    mask = None
    if valid is not None:
        mask = (torch.arange(kk.shape[1], device=kk.device) < valid).view(1, 1, 1, -1)
    return F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2),
                                          attn_mask=mask).transpose(1, 2)


def cache_for_update(cache: LayerCache, policy: Policy):
    # The static inference path owns its buffers. Keep the functional form
    # for autograd and for callers using the sliced reference path.
    if policy.static and not torch.is_grad_enabled():
        return cache.k, cache.v
    return cache.k.clone(), cache.v.clone()


def self_attn_window(attn, hs, cache: LayerCache, start_frame: int, grid, tr, pol: Policy):
    """LongLive / Self-Forcing cached self-attention + `_apply_cache_updates`
    (make_longlive_fixture.py:114-171)."""
    nf, pph, ppw = grid
    tpf = pph * ppw
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(hs)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(hs).unflatten(2, (attn.heads, -1))
    n = k.shape[1]
    current_start = start_frame * tpf
    current_end = current_start + n
    if pol.mode == "window":  # keys roped at their absolute frame before they are stored
        cos, sin = rope_tables(tr, nf, pph, ppw, [start_frame + j + pol.t_offset for j in range(nf)], device=hs.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    has_pin = cache.pinned_start >= 0 and cache.pinned_len > 0
    g = cache.sink
    eff = g + cache.pinned_len if (pol.v2 and has_pin and cache.pinned_start == g) else g
    is_recompute = (not pol.v2) and current_end <= cache.global_end and current_start > 0
    temp_k, temp_v = cache_for_update(cache, pol)
    if current_end > cache.global_end and n + cache.local_end > cache.cap:
        ev = n + cache.local_end - cache.cap  # roll everything after the protected prefix
        rolled = cache.local_end - ev - eff
        if rolled > 0:
            old_k = cache.k[:, eff + ev:eff + ev + rolled]
            old_v = cache.v[:, eff + ev:eff + ev + rolled]
            # An in-place shift can overlap its source, so stage only the
            # surviving window on eviction.
            if temp_k is cache.k:
                old_k, old_v = old_k.clone(), old_v.clone()
            temp_k[:, eff:eff + rolled] = old_k
            temp_v[:, eff:eff + rolled] = old_v
        local_end = cache.local_end + current_end - cache.global_end - ev
        shift = ev if (has_pin and cache.pinned_start >= eff) else 0
    else:
        local_end = cache.local_end + current_end - cache.global_end
        shift = 0
    local_start = local_end - n
    ws = max(local_start, cache.sink) if is_recompute else local_start  # recache never rewrites the sink
    off = ws - local_start
    if local_end - ws > 0:
        temp_k[:, ws:local_end] = k[:, off:]
        temp_v[:, ws:local_end] = v[:, off:]
    if pol.static:
        kk, vv, valid = temp_k, temp_v, local_end
    else:
        kk, vv, valid = temp_k[:, :local_end], temp_v[:, :local_end], None
    if pol.mode == "relative":  # Infinity-RoPE: rotate the stored (unroped) keys at their slot frame
        nc = kk.shape[1] // tpf
        cos, sin = rope_tables(tr, nc, pph, ppw, list(range(nc)), device=hs.device)
        kk = apply_rope(kk, cos, sin)
        q0 = local_start // tpf
        cos, sin = rope_tables(tr, nf, pph, ppw, list(range(q0, q0 + nf)), device=hs.device)
        q = apply_rope(q, cos, sin)
    out = _attend(q, kk, vv, valid)
    cache.k, cache.v = temp_k, temp_v
    cache.global_end = max(cache.global_end, current_end)
    cache.local_end = local_end
    if shift:
        cache.pinned_start -= shift
    return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))


def self_attn_memrope(attn, hs, cache: LayerCache, start_frame: int, grid, tr, pol: Policy, sink_frames: int):
    """History Forcing's MemRoPE (make_memrope_fixture.py:83-139): cache laid out
    [sink | long EMA frame | short EMA frame | recent | block], keys stored unroped
    and rotated at their slot frame each forward."""
    nf, pph, ppw = grid
    fs = pph * ppw
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(hs)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(hs).unflatten(2, (attn.heads, -1))
    n = k.shape[1]
    cap = cache.cap
    cap_frames = cap // fs
    sink = sink_frames * fs
    current_start = start_frame * fs
    current_end = current_start + n
    g_end, l_end = cache.global_end, cache.local_end
    is_recompute = current_end <= g_end and current_start > 0
    tk, tv = cache_for_update(cache, pol)
    if current_end > g_end and n + l_end > cap:
        evicted = n + l_end - cap
        long_, short_ = slice(sink, sink + fs), slice(sink + fs, sink + 2 * fs)
        recent = sink + 2 * fs
        mk = cache.k[:, recent:recent + evicted].mean(dim=1, keepdim=True).expand(-1, fs, -1, -1)
        mv = cache.v[:, recent:recent + evicted].mean(dim=1, keepdim=True).expand(-1, fs, -1, -1)
        if not cache.ema:
            tk[:, long_], tv[:, long_], tk[:, short_], tv[:, short_] = mk, mv, mk, mv
        else:
            for sl, a in ((long_, pol.memrope_alpha[0]), (short_, pol.memrope_alpha[1])):
                tk[:, sl] = a * mk + (1 - a) * cache.k[:, sl]
                tv[:, sl] = a * mv + (1 - a) * cache.v[:, sl]
        kept_k = cache.k[:, recent + evicted:l_end].clone()
        kept_v = cache.v[:, recent + evicted:l_end].clone()
        tk[:, recent:recent + kept_k.shape[1]] = kept_k
        tv[:, recent:recent + kept_v.shape[1]] = kept_v
        start = recent + kept_k.shape[1]
        new_end = start + n
        tk[:, start:new_end], tv[:, start:new_end] = k, v
        q_frames = list(range(cap_frames - nf, cap_frames))
        cache.ema = True
    else:
        new_end = l_end + current_end - g_end
        start = new_end - n
        ws = max(start, sink) if is_recompute else start
        off = ws - start
        tk[:, ws:new_end], tv[:, ws:new_end] = k[:, off:], v[:, off:]
        q_frames = list(range(start // fs, start // fs + nf))
    cache.k, cache.v = tk, tv
    if not is_recompute:
        cache.global_end = current_end
    cache.local_end = new_end
    qc, qs = rope_tables(tr, nf, pph, ppw, q_frames, device=hs.device)
    if pol.static:
        kc, ks = rope_tables(tr, cap_frames, pph, ppw, list(range(cap_frames)), device=hs.device)
        kr, vv, valid = apply_rope(tk, kc, ks), tv, new_end
    else:
        kc, ks = rope_tables(tr, new_end // fs, pph, ppw, list(range(new_end // fs)), device=hs.device)
        kr, vv, valid = apply_rope(tk[:, :new_end], kc, ks), tv[:, :new_end], None
    out = _attend(apply_rope(q, qc, qs), kr, vv, valid)
    return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))


def cross_attn(attn, hs, enc):
    q = attn.norm_q(attn.to_q(hs)).unflatten(2, (attn.heads, -1))
    k = attn.norm_k(attn.to_k(enc)).unflatten(2, (attn.heads, -1))
    v = attn.to_v(enc).unflatten(2, (attn.heads, -1))
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))


# --------------------------------------------------------------------------- DiT block forward
def causal_forward(tr, x, tframes, enc, caches, start_frame, pol: Policy, sink_frames: int = 0):
    """Flow prediction for one block `x [1, C, nf, h, w]` with one timestep per
    latent frame (`tframes`), the per-layer caches updated in place. The body
    is `WanTransformer3DModel.forward` + `WanTransformerBlock.forward`
    (diffusers transformer_wan.py:462-505, 629-735) with attn1 replaced."""
    b, c, nf, h, w = x.shape
    _, p_h, p_w = tr.config.patch_size
    pph, ppw = h // p_h, w // p_w
    tpf = pph * ppw
    dt = tr.patch_embedding.weight.dtype
    hs = tr.patch_embedding(x.to(dt)).flatten(2).transpose(1, 2)
    ts = torch.tensor(tframes, dtype=torch.float32, device=x.device).repeat_interleave(tpf)
    temb, tproj, enc_, _ = tr.condition_embedder(ts, enc.to(dt), None, timestep_seq_len=nf * tpf)
    tproj = tproj.unflatten(2, (6, -1))
    for blk, cache in zip(tr.blocks, caches):
        sm, scm, gm, cs, csc, cg = (blk.scale_shift_table.unsqueeze(0) + tproj.float()).chunk(6, dim=2)
        sm, scm, gm, cs, csc, cg = (z.squeeze(2) for z in (sm, scm, gm, cs, csc, cg))
        norm = (blk.norm1(hs.float()) * (1 + scm) + sm).type_as(hs)
        if pol.mode == "memrope":
            att = self_attn_memrope(blk.attn1, norm, cache, start_frame, (nf, pph, ppw), tr, pol, sink_frames)
        else:
            att = self_attn_window(blk.attn1, norm, cache, start_frame, (nf, pph, ppw), tr, pol)
        hs = (hs.float() + att * gm).type_as(hs)
        hs = hs + cross_attn(blk.attn2, blk.norm2(hs.float()).type_as(hs), enc_)
        norm = (blk.norm3(hs.float()) * (1 + csc) + cs).type_as(hs)
        hs = (hs.float() + blk.ffn(norm).float() * cg).type_as(hs)
    shift, scale = (tr.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
    hs = (tr.norm_out(hs.float()) * (1 + scale.squeeze(2)) + shift.squeeze(2)).type_as(hs)
    hs = tr.proj_out(hs)
    hs = hs.reshape(b, nf, pph, ppw, 1, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hs.flatten(6, 7).flatten(4, 5).flatten(2, 3).float()


# --------------------------------------------------------------------------- schedules
def warp_self_forcing(steps=(1000, 750, 500, 250), shift=5.0, n=1000):
    """SelfForcingFlowMatchScheduler(num_inference_steps=1000, shift, sigma_min=0,
    extra_one_step=True) table, `warp_denoising_step`: timesteps[n - step]
    (fastvideo-rs schedulers/self_forcing.rs:1-16). sigma(t) = t / 1000 for these."""
    lin = torch.linspace(1.0, 0.0, n + 1)[:-1]
    tab = (shift * lin / (1 + (shift - 1) * lin)) * n
    tab = torch.cat([tab, torch.zeros(1)])
    return [float(tab[n - s]) for s in steps]


def wan_flow_unipc(steps: int, shift: float) -> UniPCMultistepScheduler:
    """Wan's FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1) then
    set_timesteps(steps, shift) (LongLive 2.0, longlive-core unipc.rs:26-52), built
    from diffusers' UniPCMultistepScheduler with the Wan2.2-TI2V-5B scheduler_config
    and explicit unshifted sigmas linspace(0.999, 0, steps+1)[:-1]."""
    s = UniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2, prediction_type="flow_prediction",
                                predict_x0=True, solver_type="bh2", lower_order_final=True,
                                use_flow_sigmas=True, flow_shift=shift, final_sigmas_type="zero",
                                timestep_spacing="linspace")
    smax = float(np.float32(1.0 - 1.0 / 1000))
    s.set_timesteps(sigmas=np.linspace(smax, 0.0, steps + 1)[:-1])
    return s


# --------------------------------------------------------------------------- rollout
@dataclasses.dataclass
class CausalConfig:
    block_frames: int = 3
    cap_frames: int = 12
    sink_frames: int = 3
    sampler: str = "dmd"                # dmd | unipc
    timesteps: tuple = tuple(warp_self_forcing())
    unipc_steps: int = 4
    unipc_shift: float = 5.0
    memory: str = "window"              # window | relative | memrope
    v2: bool = False                    # LongLive 2.0 cache rules
    shot_sink: bool = False
    shot_rope_offset: float = 0.0
    switch_recache: bool = True
    independent_first_frame: bool = False

    # Presets (longlive-rs causal.rs:156-290; fastvideo-rs families/wan.toml).
    @staticmethod
    def self_forcing():  # fastwan engine self-forcing-1.3b; catalog knobs cache 12 / sink 3
        return CausalConfig()

    @staticmethod
    def longlive():  # LongLive 1.0 longlive_inference.yaml
        return CausalConfig()

    @staticmethod
    def longlive_infinity():
        return CausalConfig(memory="relative")

    @staticmethod
    def longlive2():  # LongLive 2.0 inference.yaml (Wan2.2-TI2V-5B)
        return CausalConfig(block_frames=8, cap_frames=32, sink_frames=8, sampler="unipc", unipc_steps=4,
                            unipc_shift=5.0, v2=True, shot_sink=True, shot_rope_offset=8.0, switch_recache=False)

    @staticmethod
    def history_forcing_memrope():  # the release's MemRoPE inference (cache 12 = 3 sink + 2 EMA + 4 recent + 3 block)
        return CausalConfig(memory="memrope", switch_recache=False)

    @staticmethod
    def history_forcing_plain():  # fastvideo-rs / fastwan-rs reading: window 21, sink 3, absolute RoPE
        return CausalConfig(cap_frames=21, sink_frames=3, switch_recache=False)

    @staticmethod
    def sfwan_clip():  # fastvideo sfwan21-1.3b: <= 21 latent frames, window 21 (never rolls)
        return CausalConfig(cap_frames=21, sink_frames=0, switch_recache=False)


class CausalRollout:
    """Block-by-block generation. B = 1, guidance 1 (every catalog causal model)."""

    def __init__(self, tr: WanTransformer3DModel, cfg: CausalConfig, latent_hw, generator: torch.Generator,
                 static: bool = False, device="cpu", kv_dtype=torch.float32):
        self.tr, self.cfg, self.gen, self.device = tr, cfg, generator, torch.device(device)
        self.lh, self.lw = latent_hw
        p = tr.config.patch_size
        self.tpf = (self.lh // p[1]) * (self.lw // p[2])
        heads = tr.config.num_attention_heads
        hd = tr.config.attention_head_dim
        self.caches = [LayerCache(cfg.cap_frames, cfg.sink_frames, self.tpf, heads, hd, kv_dtype, device)
                       for _ in tr.blocks]
        self.pol = Policy(mode=cfg.memory, v2=cfg.v2, static=static)
        self.next_frame = 0
        self.blocks_done = 0
        self.shot = 0
        self.history = []  # (frame, clean latent [1, C, 1, h, w]) for recache, last cap frames
        self.image_latent = None  # LongLive 2.0 I2V: frame 0 held at the image latent
        self.latent_dtype = torch.float32

    def _noise(self, nf):
        c = self.tr.config.in_channels
        return torch.randn(1, c, nf, self.lh, self.lw, generator=self.gen).to(self.device, self.latent_dtype)

    def _forward(self, x, tframes, enc, start):
        self.pol.t_offset = self.shot * self.cfg.shot_rope_offset
        return causal_forward(self.tr, x, tframes, enc, self.caches, start, self.pol, self.cfg.sink_frames)

    def next_block(self, enc, scene_cut: bool = False):
        """Denoise the next block from fresh noise, then the clean pass at t = 0
        on the same slots (its output is discarded; it rewrites the block's K/V).
        `enc`: [1, 512, 4096] UMT5 embeddings (with SCENE_CUT_PREFIX on a cut's
        first block for LongLive 2.0). Returns the clean block latent."""
        cfg = self.cfg
        nf = 1 if (cfg.independent_first_frame and self.image_latent is None and self.next_frame == 0) \
            else cfg.block_frames
        start = self.next_frame
        cut = scene_cut and self.blocks_done > 0
        if cut and cfg.shot_rope_offset:
            self.shot += 1  # positions of this and later blocks: frame + shot * phi
        i2v = self.image_latent is not None and start == 0
        x = self._noise(nf)
        if cfg.sampler == "dmd":
            ts = list(cfg.timesteps)
            for i, t in enumerate(ts):
                v = self._forward(x, [t] * nf, enc, start)
                sigma = t / 1000.0  # warped Self-Forcing timesteps sit on their own table sigma
                x0 = x - sigma * v
                if i + 1 < len(ts):
                    nxt = ts[i + 1] / 1000.0
                    x = (1 - nxt) * x0 + nxt * self._noise(nf)  # fresh noise each step
                else:
                    x = x0
        else:
            sched = wan_flow_unipc(cfg.unipc_steps, cfg.unipc_shift)  # a fresh scheduler per block
            for t in sched.timesteps:
                tf = [float(t)] * nf
                if i2v:
                    x[:, :, :1] = self.image_latent
                    tf[0] = 0.0
                v = self._forward(x, tf, enc, start)
                x = sched.step(v, t, x, return_dict=False)[0]
                if i2v:
                    x[:, :, :1] = self.image_latent
        tf0 = [0.0] * nf
        self._forward(x, tf0, enc, start)  # clean context pass (context_noise = 0)
        if cut and cfg.shot_sink:  # LongLive 2.0 _pin_current_chunk
            ln = min(cfg.sink_frames, nf) * self.tpf
            for c in self.caches:
                c.pinned_start = c.local_end - nf * self.tpf
                c.pinned_len = ln
        for j in range(nf):
            self.history.append((start + j, x[:, :, j:j + 1].clone()))
        self.history = self.history[-cfg.cap_frames:]
        self.next_frame += nf
        self.blocks_done += 1
        return x

    def switch_prompt(self, enc):
        """LongLive 1.0 KV re-cache (`_recache_after_switch`, global sink): the last
        min(cap, done) clean frames run once at t = 0 under the new prompt from their
        own start frame; the sink slots are kept unless the recache starts at 0."""
        if not self.cfg.switch_recache or self.next_frame == 0:
            return
        done = self.next_frame
        n = min(self.cfg.cap_frames, done)
        start = done - n
        x = torch.cat([lat for f, lat in self.history if f >= start], dim=2)
        self._forward(x, [0.0] * n, enc, start)
