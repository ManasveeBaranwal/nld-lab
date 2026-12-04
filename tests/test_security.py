"""The local server only serves NLD-Lab's own page on this computer (DNS rebinding, requests from other websites),
and Stop never kills a program that is not the job's own process."""
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS_OF: dict = {}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    port = _free_port()
    runs = tmp_path_factory.mktemp("sec") / "runs"
    env = {**os.environ, "NLDLAB_RUNS": str(runs), "NLDLAB_PORT": str(port),
           "NLDLAB_OPEN": "0"}
    p = subprocess.Popen([sys.executable, "-m", "web.server"], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.5)
    else:
        p.kill()
        pytest.fail("the server did not start")
    RUNS_OF["runs"] = runs
    yield port
    p.kill()


def call(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


OWN = {"X-NLDLab": "1", "Content-Type": "application/json"}


def test_own_page_works(server):
    assert call(server, "GET", "/api/state")[0] == 200
    assert call(server, "GET", "/api/state", host=f"localhost:{server}")[0] == 200
    assert call(server, "POST", "/api/chat/clear", b"{}", OWN)[0] == 200
    assert call(server, "POST", "/api/chat/clear", b"{}", {**OWN, "Origin": f"http://127.0.0.1:{server}"})[0] == 200


def test_dns_rebinding_is_refused(server):
    """A website whose own name points at 127.0.0.1 sends its name as Host: nothing is served to it."""
    for method, path, body in (("GET", "/api/state", None), ("GET", "/api/assistant/settings", None),
                               ("GET", "/", None), ("POST", "/api/assistant/settings", b'{"url": "http://x"}')):
        status, data = call(server, method, path, body, OWN, host=f"attacker.example:{server}")
        assert status == 403, (method, path, status)
        assert b"backend" not in data


def test_other_websites_cannot_press_buttons(server):
    # a plain form or text/plain request from another website: no NLD-Lab header
    assert call(server, "POST", "/api/chat/clear", b"{}", {"Content-Type": "text/plain",
                                                           "Origin": "http://evil.example"})[0] == 403
    # even with the header (only possible if the browser allowed it, which it does not), a foreign Origin is refused
    assert call(server, "POST", "/api/chat/clear", b"{}", {**OWN, "Origin": "http://evil.example"})[0] == 403
    assert call(server, "POST", "/api/chat/clear", b"{}", {**OWN, "Origin": "null"})[0] == 403
    # an upload from a form on another website
    boundary = "xyz"
    form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p.zip\"\r\n"
            f"Content-Type: application/zip\r\n\r\nPK\r\n--{boundary}--\r\n").encode()
    status, _ = call(server, "POST", "/api/projects/import",
                     form, {"Content-Type": f"multipart/form-data; boundary={boundary}", "Origin": "http://evil.example"})
    assert status == 403
    # without any Origin (some browsers omit it) the missing header still refuses it
    assert call(server, "POST", "/api/analysis/run", b"", {})[0] == 403


def test_stop_never_kills_an_unrelated_program(server, tmp_path):
    """A job that ended can share its process number with another program: Stop must leave that program alone."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        job = RUNS_OF["runs"] / "jobs" / "train_20260101-000000-0_fake"
        job.mkdir(parents=True, exist_ok=True)
        (job / "pid.txt").write_text(str(other.pid))
        (job / "status.json").write_text(json.dumps({"kind": "train", "state": "running", "progress": 0.5,
                                                    "step": "epoch 3", "results": {}}))
        old = time.time() - 60
        os.utime(job, (old, old))
        status, data = call(server, "POST", f"/api/jobs/{job.name}/stop", b"{}", OWN)
        time.sleep(1)
        assert other.poll() is None, "Stop killed a program that was not the job"
        assert status in (200, 409), data
    finally:
        other.kill()
