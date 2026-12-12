"""Flow-matching sampling shared by the Wan-family engines.

The velocity convention is Wan's: `x0 = x_t - σ·v`, `x_t = (1 - σ)·x0 + σ·ε`.

Two samplers, chosen by the recipe:
- `dmd`: the few-step distilled students (FastWan, Self-Forcing, LongLive):
  predict x0 at each rung of a fixed timestep list, then re-noise it to the
  next rung with fresh Gaussian noise; the last rung's x0 is the sample.
- `scheduler`: a diffusers scheduler (UniPC / Euler flow) for the base models,
  with classifier-free guidance.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def shift_sigma(sigma: torch.Tensor | float, shift: float) -> torch.Tensor:
    """Flow shift: σ' = s·σ / (1 + (s - 1)·σ)."""
    sigma = torch.as_tensor(sigma, dtype=torch.float64)
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def training_table_sigma(t: float, shift: float = 8.0, n: int = 1000) -> float:
    """σ of the entry nearest `t` in `FlowMatchEulerDiscreteScheduler(n, shift)`'s
    training table (s = linspace(1, 1/n, n), σ = shift·s / (1 + (shift-1)·s)):
    the FastWan DMD rule (fastvideo-rs schedulers/dmd.rs, DMD_TRAINING_NOISE_SHIFT
    = 8, whatever the recipe's flow_shift). 757 -> 0.756757, 522 -> 0.521739."""
    s = torch.linspace(1.0, 1.0 / n, n, dtype=torch.float64)
    sig = shift * s / (1.0 + (shift - 1.0) * s)
    i = int(torch.argmin((sig * n - t).abs()))
    return float(sig[i])


def warp_self_forcing(steps, shift: float = 5.0, n: int = 1000) -> list[float]:
    """`SelfForcingFlowMatchScheduler(n, shift, sigma_min=0, extra_one_step)`'s
    `warp_denoising_step`: [1000, 750, 500, 250] -> 1000, 937.5, 833.33, 625
    (σ = t / 1000). fastvideo-rs schedulers/self_forcing.rs; longlive-rs causal.rs."""
    lin = torch.linspace(1.0, 0.0, n + 1)[:-1]
    tab = torch.cat([(shift * lin / (1 + (shift - 1) * lin)) * n, torch.zeros(1)])
    return [float(tab[n - int(s)]) for s in steps]


@dataclass(frozen=True)
class DmdLadder:
    """A distilled student's rungs.

    rule:
      - "table":  timesteps fed as given, σ from the shift-`shift` training table
                  (FastVideo's DMD students: FastWan 2.1 at 8, FastWan 2.2 at 5).
      - "table8": "table" at shift 8 whatever `shift` says.
      - "warp":   timesteps warped onto the shift-`shift` Self-Forcing table,
                  σ = t / 1000 (Self-Forcing, LongLive, LongLive-Plug).
      - "linear": σ = t / 1000 (tests)."""

    timesteps: tuple[float, ...]
    rule: str = "table8"
    shift: float = 5.0
    train_steps: int = 1000

    @property
    def model_t(self) -> list[float]:
        if self.rule == "warp":
            return warp_self_forcing(self.timesteps, self.shift, self.train_steps)
        return [float(t) for t in self.timesteps]

    @property
    def sigmas(self) -> list[float]:
        if self.rule in ("table", "table8"):
            shift = 8.0 if self.rule == "table8" else self.shift
            return [training_table_sigma(t, shift, self.train_steps) for t in self.timesteps]
        return [t / self.train_steps for t in self.model_t]


def dmd_sample(predict_v, x: torch.Tensor, ladder: DmdLadder, generator: torch.Generator, on_step=None, clamp=None) -> torch.Tensor:
    """`predict_v(x_t, t_model) -> v`. `x` is the initial noise (σ = the first
    rung, 1.0 for t = 1000). `clamp(x)` re-imposes conditioning (an I2V first
    frame) after every update. Returns the final x0."""
    sigmas = ladder.sigmas
    ts = ladder.model_t
    for i, (sigma, t) in enumerate(zip(sigmas, ts)):
        v = predict_v(x, t)
        x0 = x.float() - sigma * v.float()
        if clamp is not None:
            x0 = clamp(x0)
        if i + 1 < len(sigmas):
            nxt = sigmas[i + 1]
            noise = torch.randn(x0.shape, generator=generator, dtype=torch.float32).to(x0.device)
            x = ((1.0 - nxt) * x0 + nxt * noise).to(x.dtype)
            if clamp is not None:
                x = clamp(x)
        else:
            x = x0.to(x.dtype)
        if on_step is not None:
            on_step(i, len(sigmas))
    return x


def euler_distill_sample(predict_v, x: torch.Tensor, ladder: DmdLadder, on_step=None) -> torch.Tensor:
    """LongLive-Plug's step-distilled Euler: x <- x + (σ_{i+1} - σ_i)·v, σ_end = 0,
    no re-noising (fastvideo-rs wan/pipeline.rs step_distill_denoise)."""
    sig = ladder.sigmas + [0.0]
    for i, t in enumerate(ladder.model_t):
        v = predict_v(x, t)
        x = (x.float() + (sig[i + 1] - sig[i]) * v.float()).to(x.dtype)
        if on_step is not None:
            on_step(i, len(ladder.model_t))
    return x


def wan_release_sigmas(steps: int, shift: float):
    """The Wan release's (and fastvideo-rs's default) UniPC sigmas before the
    scheduler's own shift: linspace(shift(f32 0.999), 0, steps + 1)[:-1]. A
    `use_flow_sigmas` diffusers scheduler then shifts them again, which is the
    release's double shift (FlowUniPCMultistepScheduler(shift) shifts its
    training sigmas, then set_timesteps shifts once more)."""
    import numpy as np

    smax = float(shift_sigma(float(np.float32(1.0 - 1.0 / 1000)), shift))
    # An ndarray: diffusers multiplies it by the shift.
    return np.linspace(smax, 0.0, steps + 1)[:-1]


def scheduler_sample(predict_v, x: torch.Tensor, scheduler, steps: int, on_step=None, clamp=None, device=None, sigmas=None) -> torch.Tensor:
    """A diffusers flow scheduler (`set_timesteps`, `step`); `sigmas` overrides the grid."""
    if sigmas is not None:
        scheduler.set_timesteps(sigmas=sigmas, device=device or x.device)
    else:
        scheduler.set_timesteps(steps, device=device or x.device)
    if hasattr(scheduler, "set_begin_index"):
        scheduler.set_begin_index(0)
    timesteps = scheduler.timesteps
    for i, t in enumerate(timesteps):
        v = predict_v(x, t)
        x = scheduler.step(v.float(), t, x.float(), return_dict=False)[0].to(x.dtype)
        if clamp is not None:
            x = clamp(x)
        if on_step is not None:
            on_step(i, len(timesteps))
    return x
