#!/usr/bin/env python3
"""Create, inspect and delete a Cloud TPU VM for Fast Video Studio TPU.

Talks to the Cloud TPU REST API v2 (tpu.googleapis.com) with an OAuth token
from `gcloud auth print-access-token` (or CLOUDSDK_AUTH_ACCESS_TOKEN). Money
guards: every node is labelled with its creation time and a deadline
(`--hours`, default 2, max 12); `reap` deletes this tool's nodes past their
deadline, and the startup script powers the VM off at the deadline (a
stopped TPU VM still holds its chips: run `reap` or `delete` too).

    vm.py create --project P --zone us-east5-b --type v6e-8 [--spot] [--hours 2]
    vm.py create … --script round.sh --run gs://B/runs/X --models fastwan-1.3b … --service-account SA
    vm.py status --project P --zone Z
    vm.py delete --project P --zone Z --name fvtpu-…
    vm.py reap   --project P --zone Z

Which slice: a v6e chip has 32 GB of HBM, so the 20-70 GB DiTs need a v6e-8
(FSDP over 8 chips, `FVTPU_PARALLEL=fsdp`, launched with torchrun); a v5p or
v7 (Ironwood, 192 GB) chip holds any catalog model alone.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

API = "https://tpu.googleapis.com/v2"
RUNTIMES = {"v5litepod": "v2-alpha-tpuv5-lite", "v5p": "v2-alpha-tpuv5", "v6e": "v2-alpha-tpuv6e", "tpu7x": "v2-alpha-tpu7"}
REPO = "https://github.com/zaitrarrio/fastvideo-tpu"


def token() -> str:
    t = os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN")
    if t:
        return t
    return subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=True).stdout.strip()


def call(method: str, url: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method)
    req.add_header("Authorization", f"Bearer {token()}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url.split('?')[0]}: HTTP {e.code}: {e.read().decode(errors='replace')[:800]}") from None


def startup_script(hours: float, ref: str, warm: str | None, script: str = "startup.sh", run: str = "", models: str = "") -> str:
    return (Path(__file__).with_name(script).read_text()
            .replace("@HOURS@", str(int(hours * 60)))
            .replace("@REF@", ref)
            .replace("@REPO@", REPO)
            .replace("@WARM@", warm or "")
            .replace("@RUN@", run)
            .replace("@MODELS@", models))


def runtime_for(acc_type: str) -> str:
    fam = acc_type.rsplit("-", 1)[0]
    if fam not in RUNTIMES:
        raise SystemExit(f"unknown accelerator family {fam} (one of {', '.join(RUNTIMES)})")
    return RUNTIMES[fam]


def create(a: argparse.Namespace) -> None:
    if not 0 < a.hours <= 12:
        raise SystemExit("--hours must be in (0, 12]")
    now = int(time.time())
    name = a.name or f"fvtpu-{now}"
    body = {
        "acceleratorType": a.type,
        "runtimeVersion": a.runtime or runtime_for(a.type),
        "networkConfig": {"enableExternalIps": True},
        "labels": {"app": "fvtpu", "created": str(now), "deadline": str(now + int(a.hours * 3600))},
        "metadata": {"startup-script": startup_script(a.hours, a.ref, a.warm, a.script, a.run or "", " ".join(a.models or [])),
                     "fvtpu-node": name, "fvtpu-zone": a.zone},
        "schedulingConfig": {"spot": True} if a.spot else {},
    }
    if a.compile_cache:
        body["metadata"]["fvtpu-compile-cache"] = a.compile_cache
    if a.warm_workloads:
        workloads = json.loads(Path(a.warm_workloads).read_text())
        if not a.warm or not isinstance(workloads, list) or any(not isinstance(item, dict) for item in workloads):
            raise SystemExit("--warm-workloads requires --warm and a JSON array of job objects")
        body["metadata"]["fvtpu-warm-workloads"] = json.dumps(workloads)
    if a.mirror:
        # Hub trees mirrored into GCS (scripts/tpu/mirror.py): round.sh copies them in, FVTPU_WEIGHTS reads them.
        body["metadata"]["fvtpu-mirrors"] = " ".join(a.mirror)
    if a.hf_token_file:
        # Gated Hub repos (LTX-2.5): the VM reads it from metadata; never printed or put in a script.
        tok = Path(a.hf_token_file).read_text().strip()
        if not tok:
            raise SystemExit("--hf-token-file is empty")
        body["metadata"]["fvtpu-hf-token"] = tok
    if a.script == "round.sh" and not (a.run and a.models):
        raise SystemExit("round.sh needs --run gs://… and --models")
    if a.service_account:
        body["serviceAccount"] = {"email": a.service_account, "scope": ["https://www.googleapis.com/auth/cloud-platform"]}
    if a.disk_gb:
        body["dataDisks"] = []  # weights go to the boot disk's HF cache; attach a PD here for a persistent cache
    op = call("POST", f"{API}/projects/{a.project}/locations/{a.zone}/nodes?nodeId={name}", body)
    print(json.dumps({"name": name, "operation": op.get("name")}, indent=2))
    Path("tpu-vm.json").write_text(json.dumps({"project": a.project, "zone": a.zone, "name": name, "deadline": body["labels"]["deadline"]}))


def status(a: argparse.Namespace) -> None:
    nodes = call("GET", f"{API}/projects/{a.project}/locations/{a.zone}/nodes").get("nodes", [])
    for n in nodes:
        lab = n.get("labels", {})
        left = int(lab.get("deadline", "0")) - time.time() if "deadline" in lab else None
        ips = [e.get("accessConfig", {}).get("externalIp") for e in n.get("networkEndpoints", [])]
        print(f"{n['name'].rsplit('/', 1)[-1]:28} {n.get('acceleratorType', '?'):10} {n.get('state', '?'):10} app={lab.get('app', '-')} "
              f"left={'%.0f min' % (left / 60) if left is not None else '-'} ips={ips}")


def delete(a: argparse.Namespace) -> None:
    op = call("DELETE", f"{API}/projects/{a.project}/locations/{a.zone}/nodes/{a.name}")
    print(json.dumps({"deleted": a.name, "operation": op.get("name")}))


def reap(a: argparse.Namespace) -> None:
    nodes = call("GET", f"{API}/projects/{a.project}/locations/{a.zone}/nodes").get("nodes", [])
    for n in nodes:
        lab = n.get("labels", {})
        if lab.get("app") != "fvtpu":
            continue  # only nodes this tool made
        if int(lab.get("deadline", "0")) < time.time():
            name = n["name"].rsplit("/", 1)[-1]
            call("DELETE", f"{API}/{n['name']}")
            print(f"reaped {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("create", "status", "delete", "reap"):
        p = sub.add_parser(cmd)
        p.add_argument("--project", required=True)
        p.add_argument("--zone", required=True)
        if cmd == "create":
            p.add_argument("--type", default="v6e-8")
            p.add_argument("--runtime")
            p.add_argument("--name")
            p.add_argument("--spot", action="store_true")
            p.add_argument("--hours", type=float, default=2.0)
            p.add_argument("--ref", default="main", help="git ref of fastvideo-tpu to install")
            p.add_argument("--warm", help="model id to load at boot")
            p.add_argument("--compile-cache", help="TorchTPU persistent cache root (gs://bucket/prefix)")
            p.add_argument("--warm-workloads", help="JSON file of jobs to execute before serving")
            p.add_argument("--disk-gb", type=int, default=0)
            p.add_argument("--script", default="startup.sh", choices=["startup.sh", "round.sh"], help="serve, or run a test round")
            p.add_argument("--run", help="round.sh: gs:// folder for logs, timings and clips")
            p.add_argument("--models", nargs="*", help="round.sh: MODEL[:FRAMES[:WxH[:VAR=V,…]]] …")
            p.add_argument("--mirror", action="append", help="gs://…/<owner>--<name> written by mirror.py; repeatable (round.sh)")
            p.add_argument("--hf-token-file", help="a file holding a Hugging Face token for gated repos (VM metadata fvtpu-hf-token)")
            p.add_argument("--service-account", help="the VM's service account (round.sh uploads and deletes its node with it)")
        if cmd == "delete":
            p.add_argument("--name", required=True)
    a = ap.parse_args()
    {"create": create, "status": status, "delete": delete, "reap": reap}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
