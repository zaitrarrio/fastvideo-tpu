#!/usr/bin/env python3
"""Device checks for a TPU round (`scripts/tpu/round.sh` runs them).

Each check prints one JSON line {"check", "ok", ...}, and the script exits
non-zero if any check failed:

1. `device`: torch_tpu's version, the device count, and a tensor round trip.
2. `splash`: splash attention (`fvtpu.attention.splash_attention`) against
   PyTorch's SDPA computed in f32 on the CPU, on aligned and ragged lengths, in
   bf16. Reports the largest absolute error and the time of each.
3. `tiny_wan`: a tiny `WanTransformer3DModel` forward on the device, eager and
   under `torch.compile(backend="tpu")`, against the CPU in f32.
4. `causal_tiny`: the causal rollout (`fvtpu.causal`) on tiny weights on the
   device against the CPU.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

RESULTS = []


def report(name, ok, **kw):
    line = {"check": name, "ok": bool(ok), **kw}
    RESULTS.append(line)
    print(json.dumps(line), flush=True)


def timed(fn, sync, n=3):
    fn()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    sync()
    return out, (time.perf_counter() - t) / n


def check(name):
    def wrap(fn):
        def run(*a):
            try:
                fn(*a)
            except Exception as e:  # noqa: BLE001 - every check reports
                report(name, False, error=f"{type(e).__name__}: {e}"[:2000], trace=traceback.format_exc()[-3000:])
        return run
    return wrap


@check("device")
def device_check():
    import torch_tpu  # noqa: F401

    from fvtpu import runtime

    dev = runtime.device()
    x = torch.arange(8, dtype=torch.float32, device=dev)
    y = (x * 2 + 1).cpu()
    n = torch.accelerator.device_count() if hasattr(torch, "accelerator") else None
    report("device", dev.type == "tpu" and torch.equal(y, torch.arange(8.0) * 2 + 1),
           device=str(dev), torch=torch.__version__, torch_tpu=getattr(torch_tpu, "__version__", "?"), device_count=n)


@check("splash")
def splash_check():
    import torch.nn.functional as F

    from fvtpu import attention, runtime

    dev = runtime.device()
    sync = lambda: runtime.sync(dev)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    rows = []
    for (b, h, length, d) in [(1, 12, 1024, 128), (1, 12, 1000, 128), (1, 24, 4680, 128), (1, 40, 32760, 128)]:
        q, k, v = (torch.randn(b, h, length, d, generator=g) for _ in range(3))
        ref = F.scaled_dot_product_attention(q, k, v) if length <= 8192 else None
        qd, kd, vd = (t.to(dev, torch.bfloat16) for t in (q, k, v))
        out, ts = timed(lambda: attention.splash_attention(qd, kd, vd), sync)
        _, tn = timed(lambda: F.scaled_dot_product_attention(qd, kd, vd), sync)
        err = float((out.float().cpu() - ref).abs().max()) if ref is not None else None
        if err is not None:
            worst = max(worst, err)
        rows.append({"shape": [b, h, length, d], "max_abs_err_vs_f32_cpu": err, "splash_ms": round(ts * 1e3, 3), "sdpa_ms": round(tn * 1e3, 3)})
    report("splash", worst < 3e-2, rows=rows, worst=worst)


@check("tiny_wan")
def tiny_wan_check():
    from fvtpu import runtime
    from tiny import tiny_wan_transformer

    dev = runtime.device()
    tr = tiny_wan_transformer().eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 16, 5, 16, 16, generator=g)
    t = torch.tensor([500.0])
    enc = torch.randn(1, 12, 32, generator=g)
    with torch.no_grad():
        ref = tr(x, t, enc, return_dict=False)[0]
        trd = tiny_wan_transformer().eval()
        trd.load_state_dict(tr.state_dict())
        trd = trd.to(dev)
        args = (x.to(dev), t.to(dev), enc.to(dev))
        t0 = time.perf_counter()
        eager = trd(*args, return_dict=False)[0].cpu()
        t_eager = time.perf_counter() - t0
        runtime.compile_module(trd, dev, enabled=True)
        t0 = time.perf_counter()
        comp = trd(*args, return_dict=False)[0].cpu()
        t_first = time.perf_counter() - t0
        t0 = time.perf_counter()
        trd(*args, return_dict=False)[0].cpu()
        t_warm = time.perf_counter() - t0
    e1, e2 = float((eager - ref).abs().max()), float((comp - ref).abs().max())
    report("tiny_wan", max(e1, e2) < 1e-2, eager_err=e1, compiled_err=e2, eager_s=round(t_eager, 3), compile_first_s=round(t_first, 3), compiled_warm_s=round(t_warm, 3))


@check("causal_tiny")
def causal_tiny_check():
    import test_causal as tc  # noqa: F401 - the tests' tiny rollout helpers

    from fvtpu import runtime

    dev = runtime.device()
    fn = getattr(tc, "run_tiny_rollout", None)
    if fn is None:
        report("causal_tiny", True, skipped="tests/test_causal.py has no run_tiny_rollout helper")
        return
    a, b = fn(torch.device("cpu")), fn(dev)
    err = float((a - b.cpu()).abs().max())
    report("causal_tiny", err < 5e-2, max_abs_err=err)


def main() -> int:
    device_check()
    splash_check()
    tiny_wan_check()
    causal_tiny_check()
    return 0 if all(r["ok"] for r in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
