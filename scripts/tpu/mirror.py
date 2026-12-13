#!/usr/bin/env python3
"""Mirror Hub folders into GCS for TPU VMs that cannot read a gated repo.

    scripts/tpu/mirror.py REPO REVISION gs://BUCKET/fastvideo-tpu/mirror 'transformer/*' 'vae/*' …

Each file is streamed from the Hub (`curl`, authenticated wherever this runs)
into `gcloud storage cp -` under `<dest>/<owner>--<name>/` (the layout
`FVTPU_WEIGHTS` reads), with its SHA-256 computed on the way and checked
against the Hub's LFS hash (git blob files: size only). A file already in GCS
at its size is skipped. Writes `<dest>/<owner>--<name>/.mirror.json` (revision,
files, hashes). Round VMs copy a mirror in with `vm.py --mirror`.
"""

from __future__ import annotations

import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

GCLOUD = ["env", "-u", "CLOUDSDK_AUTH_ACCESS_TOKEN", "gcloud"] if os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN") else ["gcloud"]


def tree(repo: str, rev: str) -> list[dict]:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true") as r:
        return [f for f in json.load(r) if f["type"] == "file"]


def gcs_sizes(prefix: str) -> dict[str, int]:
    out = subprocess.run([*GCLOUD, "storage", "ls", "-l", "-r", prefix + "/**"], capture_output=True, text=True).stdout
    sizes = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1].startswith("gs://") and parts[0].isdigit():
            sizes[parts[-1][len(prefix) + 1:]] = int(parts[0])
    return sizes


def copy(repo: str, rev: str, f: dict, prefix: str) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{f['path']}"
    curl = subprocess.Popen(["curl", "-sfL", url], stdout=subprocess.PIPE)
    up = subprocess.Popen([*GCLOUD, "storage", "cp", "-q", "-", f"{prefix}/{f['path']}"], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    h, n = hashlib.sha256(), 0
    while chunk := curl.stdout.read(8 << 20):
        h.update(chunk)
        n += len(chunk)
        up.stdin.write(chunk)
    up.stdin.close()
    rc_curl, rc_up = curl.wait(), up.wait()
    want = (f.get("lfs") or {}).get("oid")
    ok = rc_curl == 0 and rc_up == 0 and n == f["size"] and (want is None or h.hexdigest() == want)
    if not ok:
        subprocess.run([*GCLOUD, "storage", "rm", "-q", f"{prefix}/{f['path']}"], capture_output=True)
        raise RuntimeError(f"{f['path']}: curl {rc_curl}, upload {rc_up}, {n}/{f['size']} bytes, sha256 {'ok' if want is None or h.hexdigest() == want else 'mismatch'}")
    return {"path": f["path"], "size": n, "sha256": h.hexdigest()}


def main() -> int:
    repo, rev, dest, *globs = sys.argv[1:]
    if len(rev) != 40:
        raise SystemExit("a full 40-character revision")
    prefix = f"{dest.rstrip('/')}/{repo.replace('/', '--')}"
    files = [f for f in tree(repo, rev) if f["path"] == "model_index.json" or any(fnmatch.fnmatch(f["path"], g) for g in globs)]
    have = gcs_sizes(prefix)
    todo = [f for f in files if have.get(f["path"]) != f["size"]]
    print(f"{repo}@{rev[:8]}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB; {len(todo)} to copy ({sum(f['size'] for f in todo) / 1e9:.1f} GB)", flush=True)
    done = []
    with cf.ThreadPoolExecutor(int(os.environ.get("MIRROR_JOBS", "6"))) as ex:
        for r in ex.map(lambda f: copy(repo, rev, f, prefix), todo):
            done.append(r)
            print(f"  {r['path']} {r['size'] / 1e9:.2f} GB", flush=True)
    manifest = {"repo": repo, "revision": rev, "globs": globs, "files": {f["path"]: f["size"] for f in files},
                "sha256": {r["path"]: r["sha256"] for r in done}}
    subprocess.run([*GCLOUD, "storage", "cp", "-q", "-", f"{prefix}/.mirror.json"], input=json.dumps(manifest, indent=1).encode(), check=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
