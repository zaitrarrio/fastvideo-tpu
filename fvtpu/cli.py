"""`fvtpu`: generate one clip, serve the jobs API, list models, fetch weights."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _generate(a: argparse.Namespace) -> int:
    from .worker import Worker

    inp: dict = {"op": "generate", "model": a.model, "prompt": a.prompt or ""}
    for k in ("task", "width", "height", "frames", "seed", "negative_prompt"):
        v = getattr(a, k)
        if v is not None:
            inp[k] = v
    inputs = {}
    for k in ("first_image", "last_image", "audio", "video", "draft"):
        v = getattr(a, k)
        if v:
            inputs[k] = {"path": v}
    if a.reference:
        inputs["references"] = [{"path": p} for p in a.reference]
    if inputs:
        inp["inputs"] = inputs
    if a.shots:
        inp["shots"] = json.loads(Path(a.shots).read_text())
    opts = {}
    for kv in a.option or []:
        k, _, v = kv.partition("=")
        try:
            opts[k] = json.loads(v)  # numbers, true / false
        except json.JSONDecodeError:
            opts[k] = v  # select values are plain strings
    if opts:
        inp["options"] = opts
    from . import runtime, spmd

    w = Worker(out_root=Path(a.out), local_files=True)
    if not runtime.is_main():
        # Ranks > 0 under torchrun (a multi-chip slice): run what rank 0 broadcasts.
        w.follow()
        return 0
    try:
        for i in range(max(1, a.repeat)):  # the first run includes loading and compiling
            name = a.name if a.repeat <= 1 else f"{a.name}-{i}"
            out = w.handle(inp, name, emit=lambda p: print(json.dumps(p), file=sys.stderr, flush=True))
            print(json.dumps(out, indent=2), flush=True)
    finally:
        spmd.stop()
    return 1 if "error" in out else 0


def _models(a: argparse.Namespace) -> int:
    from .catalog import Catalog

    c = Catalog.load()
    for m in c.models.values():
        st = m.studio
        print(f"{m.id:32} {m.tpu['kind']:7} {','.join(m.tasks):34} studio {st.get('engine', '?')}/{st.get('id', m.id)}")
    return 0


def _fetch(a: argparse.Namespace) -> int:
    from . import weights
    from .catalog import Catalog

    c = Catalog.load()
    ids = a.models or sorted(c.models)
    for mid in ids:
        m = c.model(mid)
        for src in m.tpu.get("sources", {}).values():
            print(f"{mid}: {src.get('repo') or src.get('url')}", flush=True)
            if not a.dry_run:
                print("  ->", weights.resolve(src))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="fvtpu")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="one clip")
    g.add_argument("--model", required=True)
    g.add_argument("--prompt")
    g.add_argument("--negative-prompt")
    g.add_argument("--task")
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--frames", type=int)
    g.add_argument("--seed", type=int)
    g.add_argument("--first-image")
    g.add_argument("--last-image")
    g.add_argument("--reference", action="append")
    g.add_argument("--audio")
    g.add_argument("--video")
    g.add_argument("--draft")
    g.add_argument("--shots", help="JSON file: a list of {prompt, seconds} shots (causal models)")
    g.add_argument("--option", action="append", help="knob=value")
    g.add_argument("--out", default="out")
    g.add_argument("--name", default="local")
    g.add_argument("--repeat", type=int, default=1, help="run the job N times in one process (warm timings)")
    g.set_defaults(fn=_generate)
    s = sub.add_parser("serve", help="the jobs API")
    s.set_defaults(fn=None)
    m = sub.add_parser("models", help="the catalog")
    m.set_defaults(fn=_models)
    f = sub.add_parser("fetch", help="download a model's weights")
    f.add_argument("models", nargs="*")
    f.add_argument("--dry-run", action="store_true")
    f.set_defaults(fn=_fetch)
    a, rest = ap.parse_known_args(argv)
    if a.cmd == "serve":
        from .server import main as serve

        return serve(rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
