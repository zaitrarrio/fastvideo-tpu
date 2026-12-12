#!/usr/bin/env python3
"""Build `catalog/catalog.json` from FastVideo Studio's catalog and the TPU recipes.

    python3 scripts/build_catalog.py [--studio ../fastvideo-studio/catalog/catalog.json]

The Studio catalog (copied to `catalog/studio-catalog.json`, with the commit it
came from in `catalog/STUDIO_REV`) gives every model's id, family, label,
tasks, sizes, frame grid and fps; `catalog/recipes.json` gives the TPU recipe
of each one (`kind`, Hub sources, schedule) and any change to what the TPU
build offers (`tasks`, `sizes`, `frames`). A Studio model without a recipe, or
a recipe without a Studio model, is an error: the TPU catalog lists every
Studio model and nothing else.

GPU-only knobs (MXFP8 / NVFP4 / INT8 weights, INT8 / FP8 attention, VSA,
block streaming, AdaLN tables) are dropped: they have no TPU form. Blurbs
are the recipe's, never the Studio's, whose numbers were measured on GPUs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"

ENGINES = {
    "h3": {"label": "MiniMax-H3 · TPU", "blurb": "MiniMax-H3 and its distillations with audio: diffusers' MiniMax-H3 blocks on TorchTPU."},
    "ltx": {"label": "LTX-2.5 · TPU", "blurb": "LTX-2.5 22B with audio: diffusers' LTX-2.5 pipeline on TorchTPU."},
    "wan": {"label": "Wan · TPU", "blurb": "Wan 2.1 / 2.2 and their few-step students: diffusers' Wan models on TorchTPU."},
    "causal": {"label": "Causal Wan · TPU", "blurb": "Self-Forcing, History Forcing and LongLive long videos: block-causal rollouts with a K/V cache over Wan."},
}

KEEP_FIELDS = ("id", "family", "label", "tasks", "audio", "fps", "sizes", "default_size", "frames", "negative_prompt", "aliases", "tier", "recommended", "hidden")


def git_rev(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def build(studio: dict, recipes: dict) -> dict:
    rmodels = recipes["models"]
    sids = [m["id"] for m in studio["models"]]
    missing = [i for i in sids if i not in rmodels]
    extra = [i for i in rmodels if i not in sids]
    if missing or extra:
        raise SystemExit(f"recipes out of step with the Studio catalog: missing {missing}, extra {extra}")
    families = []
    for f in studio["families"]:
        kinds = {rmodels[m["id"]]["kind"] for m in studio["models"] if m["family"] == f["id"]}
        families.append({"id": f["id"], "engine": sorted(kinds)[0] if len(kinds) == 1 else "mixed", "label": f["label"], "default_model": f["default_model"]})
    models = []
    for sm in studio["models"]:
        r = dict(rmodels[sm["id"]])
        m = {k: sm[k] for k in KEEP_FIELDS if k in sm}
        m["engine"] = r["kind"]
        m["studio"] = {"engine": sm["engine"], "id": sm["id"], "steps": sm.get("steps")}
        for k in ("tasks", "sizes", "default_size", "frames", "label", "audio", "negative_prompt"):
            if k in r:
                m[k] = r.pop(k)
        m["blurb"] = r.pop("blurb", "")
        m["steps"] = r.get("steps")
        m["hbm_gib"] = r.pop("hbm_gib", 0)
        m["knobs"] = r.pop("knobs", [])
        if "knob_defaults" in r:
            m["knob_defaults"] = r.pop("knob_defaults")
        m["tpu"] = r
        models.append(m)
    return {
        "version": recipes["version"],
        "studio_version": studio.get("version"),
        "engines": {k: v for k, v in ENGINES.items()},
        "families": families,
        "tasks": studio["tasks"],
        "knobs": recipes["knobs"],
        "models": models,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studio", default=str(ROOT.parent / "fastvideo-studio" / "catalog" / "catalog.json"))
    a = ap.parse_args()
    src = Path(a.studio)
    if src.is_file() and src.resolve() != (CAT / "studio-catalog.json").resolve():
        shutil.copyfile(src, CAT / "studio-catalog.json")
        (CAT / "STUDIO_REV").write_text(git_rev(src.parent) + "\n")
    studio = json.loads((CAT / "studio-catalog.json").read_text())
    recipes = json.loads((CAT / "recipes.json").read_text())
    out = build(studio, recipes)
    (CAT / "catalog.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"catalog.json: {len(out['models'])} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
