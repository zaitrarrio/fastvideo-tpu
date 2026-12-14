import json
import shutil
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from fvtpu.server import Jobs, make_handler
from fvtpu.worker import Worker

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
TOKEN = "t" * 32


@needs_ffmpeg
def test_worker_generate_and_reuse(fake_catalog, tmp_path):
    from conftest import FakeEngine

    w = Worker(fake_catalog, out_root=tmp_path)
    before = FakeEngine.loads
    events = []
    out = w.handle({"model": "fake-a", "prompt": "a fox", "seed": 5}, "j1", events.append)
    assert "error" not in out, out
    assert (out["width"], out["height"], out["frames"], out["fps"], out["audio"]) == (64, 32, 9, 16, True)
    assert (tmp_path / "j1" / "video.mp4").stat().st_size > 0
    assert [e["stage"] for e in events][-1] == "done"
    w.handle({"model": "fake-a", "prompt": "again"}, "j2")
    assert FakeEngine.loads == before + 1  # the resident model is kept
    assert w.handle({"model": "fake-a", "prompt": "x", "frames": 10})["where"] == "validate"
    assert w.handle({"op": "info"})["resident"] == "fake-a"


def _req(port, method, path, body=None, token=TOKEN):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    if token:
        r.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@needs_ffmpeg
def test_server_run_status_files(fake_catalog, tmp_path):
    w = Worker(fake_catalog, out_root=tmp_path, publish=lambda files, jid: {f"{k}_url": f"/files/{jid}/{p.name}" for k, p in files.items()})
    jobs = Jobs(w, tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(jobs, TOKEN))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        assert _req(port, "GET", "/health", token=None)[0] == 200
        assert _req(port, "POST", "/run", {"input": {}}, token="wrong")[0] == 401
        code, body = _req(port, "POST", "/run", {"input": {"model": "fake-a", "prompt": "a fox"}})
        jid = json.loads(body)["id"]
        for _ in range(100):
            st = json.loads(_req(port, "GET", f"/status/{jid}")[1])
            if st["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.1)
        assert st["status"] == "COMPLETED", st
        code, mp4 = _req(port, "GET", st["output"]["video_url"])
        assert code == 200 and mp4[4:8] == b"ftyp"
        code, body = _req(port, "POST", "/runsync", {"input": {"model": "fake-a", "prompt": "x", "width": 1}})
        assert json.loads(body)["status"] == "FAILED"
        assert _req(port, "GET", "/files/../etc/passwd")[0] == 404
    finally:
        srv.shutdown()


def test_warm_workloads_execute_without_publishing(fake_catalog, tmp_path, monkeypatch):
    from conftest import FakeEngine

    seen = []
    generate = FakeEngine.generate

    def capture(self, job, progress):
        seen.append((job.frames, job.seed))
        return generate(self, job, progress)

    monkeypatch.setattr(FakeEngine, "generate", capture)
    worker = Worker(fake_catalog, out_root=tmp_path)
    warm = {"op": "warm", "model": "fake-a"}
    assert worker.handle(warm)["warmed"] == 0
    out = worker.handle({**warm, "workloads": [
        {"prompt": "a fox", "frames": 5},
        {"prompt": "a bird", "frames": 9, "seed": 42},
    ]})
    assert out["warmed"] == 2
    assert seen == [(5, 0), (9, 42)]
    assert not list(tmp_path.iterdir())

    out = worker.handle({**warm, "workloads": [{"prompt": "a fox", "frames": 10}]})
    assert out["where"] == "validate"
    assert len(seen) == 2


def test_context_parallel_degree(monkeypatch):
    from fvtpu import runtime

    monkeypatch.setenv("FVTPU_CP_DEGREE", "2")
    assert runtime.context_parallel_degree(8) == 2
    monkeypatch.setenv("FVTPU_CP_DEGREE", "3")
    with pytest.raises(ValueError, match="divisor of WORLD_SIZE"):
        runtime.context_parallel_degree(8)
