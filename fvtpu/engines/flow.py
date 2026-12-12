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


@dataclass(frozen=True)
class DmdLadder:
    """A distilled student's rungs: `timesteps` out of `train_steps`, optionally
    warped by `shift` (LongLive's DMD 1000 / 750 / 500 / 250 on shift 5).

    `sigmas` are the noise levels the model is evaluated at; `model_t` the
    timestep values it is conditioned on (σ·1000)."""

    timesteps: tuple[float, ...]
    shift: float = 1.0
    train_steps: int = 1000

    @property
    def sigmas(self) -> list[float]:
        return [float(shift_sigma(t / self.train_steps, self.shift)) for t in self.timesteps]

    @property
    def model_t(self) -> list[float]:
        return [s * self.train_steps for s in self.sigmas]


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


def scheduler_sample(predict_v, x: torch.Tensor, scheduler, steps: int, on_step=None, clamp=None, device=None) -> torch.Tensor:
    """A diffusers flow scheduler (`set_timesteps`, `step`)."""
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
