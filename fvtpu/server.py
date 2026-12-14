"""HTTP jobs API on the TPU VM, in RunPod's queue shape so the Studio Worker
drives a TPU host the way it drives the RunPod endpoint:

    POST /run      {"input": {...}}  -> {"id", "status": "IN_QUEUE"}
    POST /runsync  {"input": {...}}  -> {"id", "status", "output"}   (info / warm / short jobs)
    GET  /status/<id>                -> {"id", "status", "output"?, "progress"?}
    POST /cancel/<id>                -> {"id", "status"}               (queued jobs only)
    GET  /health                     -> {"jobs": {...}, "workers": {...}}
    GET  /files/<id>/<name>          -> video.mp4 | audio.wav | thumb.jpg

Every route but /health needs `Authorization: Bearer $FVTPU_TOKEN` (≥ 24
characters, compared in constant time). Jobs run one at a time on one
thread: the chips hold one resident model. Binds 127.0.0.1 unless --host says
otherwise; put a tunnel or a proxy with TLS in front of it.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import mimetypes
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .worker import Worker

log = logging.getLogger("fvtpu.server")
MAX_BODY = 64 * 1024 * 1024
KEEP_JOBS = 200


class Jobs:
    def __init__(self, worker: Worker, out_root: Path):
        self.worker = worker
        self.out_root = out_root
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True, name="jobs").start()

    def submit(self, inp: dict) -> str:
        jid = uuid.uuid4().hex[:16]
        with self.lock:
            self.jobs[jid] = {"id": jid, "status": "IN_QUEUE", "input": inp, "created": time.time()}
            self._trim()
        self.q.put(jid)
        return jid

    def _trim(self) -> None:
        done = [j for j in self.jobs.values() if j["status"] in ("COMPLETED", "FAILED", "CANCELLED")]
        for j in sorted(done, key=lambda j: j["created"])[: max(0, len(self.jobs) - KEEP_JOBS)]:
            self.jobs.pop(j["id"], None)

    def _loop(self) -> None:
        while True:
            jid = self.q.get()
            with self.lock:
                job = self.jobs.get(jid)
                if not job or job["status"] == "CANCELLED":
                    continue
                job["status"] = "IN_PROGRESS"

            def emit(p: dict, job=job) -> None:
                job["progress"] = p

            out = self.worker.handle(job["input"], jid, emit)
            with self.lock:
                job["output"] = out
                job["status"] = "FAILED" if "error" in out else "COMPLETED"
                job.pop("input", None)

    def view(self, jid: str) -> dict | None:
        with self.lock:
            j = self.jobs.get(jid)
            return None if j is None else {k: v for k, v in j.items() if k != "input"}

    def cancel(self, jid: str) -> dict | None:
        with self.lock:
            j = self.jobs.get(jid)
            if j is None:
                return None
            if j["status"] == "IN_QUEUE":
                j["status"] = "CANCELLED"
            return {"id": jid, "status": j["status"]}

    def health(self) -> dict:
        with self.lock:
            counts: dict[str, int] = {}
            for j in self.jobs.values():
                counts[j["status"]] = counts.get(j["status"], 0) + 1
        return {"jobs": counts, "workers": {"resident": self.worker.engine.model.id if self.worker.engine else None}}


def make_handler(jobs: Jobs, token: str):
    class H(BaseHTTPRequestHandler):
        server_version = "fvtpu"

        def log_message(self, fmt, *args):  # noqa: ANN001
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: dict | bytes, ctype: str = "application/json") -> None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authed(self) -> bool:
            got = self.headers.get("Authorization", "")
            ok = got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), token.encode())
            if not ok:
                self._send(401, {"error": "unauthorized"})
            return ok

        def _body(self) -> dict | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self._send(413, {"error": "body too large"})
                return None
            if "json" not in (self.headers.get("Content-Type") or ""):
                self._send(415, {"error": "expected application/json"})
                return None
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "bad json"})
                return None

        def do_GET(self):  # noqa: N802
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if parts == ["health"]:
                return self._send(200, jobs.health())
            if not self._authed():
                return None
            if len(parts) == 2 and parts[0] == "status":
                v = jobs.view(parts[1])
                return self._send(200, v) if v else self._send(404, {"error": "no such job"})
            if len(parts) == 3 and parts[0] == "files" and parts[2] in ("video.mp4", "audio.wav", "thumb.jpg"):
                if not parts[1].isalnum():
                    return self._send(404, {"error": "no such file"})
                p = jobs.out_root / parts[1] / parts[2]
                if not p.is_file():
                    return self._send(404, {"error": "no such file"})
                return self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            return self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self._authed():
                return None
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if len(parts) == 2 and parts[0] == "cancel":
                v = jobs.cancel(parts[1])
                return self._send(200, v) if v else self._send(404, {"error": "no such job"})
            body = self._body()
            if body is None:
                return None
            inp = body.get("input")
            if not isinstance(inp, dict):
                return self._send(400, {"error": "body must be {\"input\": {...}}"})
            if parts == ["run"]:
                return self._send(200, {"id": jobs.submit(inp), "status": "IN_QUEUE"})
            if parts == ["runsync"]:
                jid = jobs.submit(inp)
                deadline = time.time() + float(os.environ.get("FVTPU_RUNSYNC_S", "90"))
                while time.time() < deadline:
                    v = jobs.view(jid)
                    if v and v["status"] in ("COMPLETED", "FAILED"):
                        return self._send(200, v)
                    time.sleep(0.2)
                return self._send(200, jobs.view(jid) or {"id": jid, "status": "IN_QUEUE"})
            return self._send(404, {"error": "not found"})

    return H


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fvtpu serve")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default=os.environ.get("FVTPU_OUT", "out"))
    ap.add_argument("--warm", default=None, help="model id to load before accepting jobs")
    ap.add_argument("--warm-workloads", default=os.environ.get("FVTPU_WARM_WORKLOADS"),
                    help="JSON array of representative jobs to execute before serving")
    a = ap.parse_args(argv)
    if a.warm_workloads and not a.warm:
        ap.error("--warm-workloads requires --warm")
    try:
        workloads = json.loads(a.warm_workloads) if a.warm_workloads else []
    except ValueError as e:
        ap.error(f"invalid --warm-workloads: {e}")
    token = os.environ.get("FVTPU_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("FVTPU_TOKEN must be set (at least 24 characters)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    worker = Worker(out_root=out_root, publish=lambda files, jid: {f"{k}_url": f"/files/{jid}/{p.name}" for k, p in files.items()})
    from . import runtime

    if not runtime.is_main():
        # Ranks > 0 of a multi-chip slice: run what rank 0 broadcasts.
        worker.follow()
        return 0
    if a.warm:
        result = worker.handle({"op": "warm", "model": a.warm, "workloads": workloads})
        if "error" in result:
            raise SystemExit(f"startup warmup failed: {result['error']}")
        log.info("model %s resident, warmed %d workloads", a.warm, result["warmed"])
    jobs = Jobs(worker, out_root)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(jobs, token))
    log.info("serving on %s:%d", a.host, a.port)
    srv.serve_forever()
    return 0
