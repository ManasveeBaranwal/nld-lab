"""NLD-Lab local web app: a small FastAPI server over the nldlab engine, serving the single-page interface.

Run:  python -m web.server            (or scripts\\run_web.bat on Windows)  ->  http://127.0.0.1:8600
Everything stays on this computer. Jobs (analysis, training, comparison) run as separate processes exactly as
before (python -m nldlab.cli ...), so the server stays responsive and a closed browser loses nothing.
"""
from __future__ import annotations

import io
import json
import re
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from nldlab import ODESystem, get_system, list_systems  # noqa: E402
from nldlab import tex as T  # noqa: E402
from nldlab.jobs import load_look, look_path, read_status  # noqa: E402
from nldlab.registry import Registry  # noqa: E402

RUNS = Path(os.environ.get("NLDLAB_RUNS", ROOT / "runs"))
JOBS = RUNS / "jobs"
SYSTEMS_DIR = RUNS / "systems"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="NLD-Lab", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
CLIENT_HEADER = "x-nldlab"        # sent by NLD-Lab's own pages; another website cannot add it without CORS approval


def _host_name(value: str) -> str:
    """'localhost:8600' -> 'localhost', '[::1]:8600' -> '::1', 'http://x.org:80' -> 'x.org'."""
    v = (value or "").strip().lower()
    if "://" in v:
        v = v.split("://", 1)[1]
    v = v.split("/", 1)[0]
    if v.startswith("["):
        return v[1:].split("]", 1)[0]
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


def request_refusal(method: str, headers) -> str | None:
    """Why a request must be refused, or None. NLD-Lab only serves the browser on this computer:
    - the Host must be this computer (stops DNS rebinding: a website that makes its own name point at 127.0.0.1);
    - anything that changes something (not GET/HEAD/OPTIONS) must come from NLD-Lab's own page: no foreign Origin,
      and the NLD-Lab header, which a page of another website cannot send (the browser would ask first, and the
      server never allows it). This also covers plain HTML forms and uploads from other websites."""
    if _host_name(headers.get("host", "")) not in LOCAL_HOSTS:
        return "NLD-Lab only answers requests to 127.0.0.1 or localhost"
    if method.upper() in ("GET", "HEAD", "OPTIONS"):
        return None
    origin = headers.get("origin")
    if origin and origin != "null" and _host_name(origin) not in LOCAL_HOSTS:
        return "requests from other websites are refused"
    if origin == "null":
        return "requests from other websites are refused"
    if headers.get(CLIENT_HEADER) != "1":
        return "requests that do not come from NLD-Lab's own page are refused"
    return None


@app.middleware("http")
async def only_this_computer(request, call_next):
    why = request_refusal(request.method, request.headers)
    if why:
        return JSONResponse({"detail": f"Refused: {why}."}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """The app's own pages and scripts are always re-checked, so an update shows without clearing the browser cache."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or (path.startswith("/static/") and not path.startswith("/static/vendor/")):
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    return resp
SECRETS: dict = {}          # API keys live only in this process's memory, never on disk
LLM_STATE = {"error": None, "at": 0.0}


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def _json(obj, status: int = 200):
    return JSONResponse(_plain(obj), status_code=status)


def fail(msg: str, status: int = 400):
    raise HTTPException(status_code=status, detail=msg)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ====================================================================== registry, projects, current system
@lru_cache(maxsize=1)
def _reg_cached(root: str) -> Registry:
    return Registry(root)


def registry() -> Registry:
    return _reg_cached(str(RUNS))


def _state_file() -> Path:
    return RUNS / "web_state.json"


def read_state() -> dict:
    try:
        return json.loads(_state_file().read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_state(**kw) -> dict:
    st = {**read_state(), **kw}
    RUNS.mkdir(parents=True, exist_ok=True)
    _state_file().write_text(json.dumps(st, indent=1))
    return st


def saved_systems() -> dict:
    out = {}
    if SYSTEMS_DIR.exists():
        for p in sorted(SYSTEMS_DIR.glob("*.json")):
            try:
                out[p.stem] = json.loads(p.read_text())
            except json.JSONDecodeError:
                pass
    return out


def known_systems() -> dict:
    """Every system with something saved. Values: a library name or a definition."""
    from nldlab.project import list_projects
    out: dict = dict(saved_systems())
    for name in list_projects(RUNS):
        if name not in out:
            f = RUNS / "projects" / name / "system.json"
            out[name] = json.loads(f.read_text()) if f.exists() else name
    try:
        for r in registry().runs():
            if r["system"] not in out:
                out[r["system"]] = (r["system"] if r["system"] in list_systems()
                                    else registry().system_for_run(r["id"]).to_dict())
    except Exception:  # noqa: BLE001
        pass
    return out


def system_of(spec) -> ODESystem:
    return get_system(spec) if isinstance(spec, str) else ODESystem.from_dict(spec)


def save_system(system: ODESystem) -> None:
    from nldlab.project import Project
    SYSTEMS_DIR.mkdir(parents=True, exist_ok=True)
    (SYSTEMS_DIR / f"{system.name}.json").write_text(json.dumps(system.to_dict(), indent=1))
    Project(RUNS, system.name).save_system(system)


def current_system() -> ODESystem:
    st = read_state()
    name = st.get("project") or "vdp_bautin"
    known = known_systems()
    if name in known:
        try:
            return system_of(known[name])
        except Exception:  # noqa: BLE001
            pass
    if name in list_systems():
        return get_system(name)
    return get_system("vdp_bautin")


def set_current(system: ODESystem, save: bool = True) -> None:
    if save:
        save_system(system)
    write_state(project=system.name)


def system_payload(s: ODESystem) -> dict:
    d = s.to_dict()
    return {**d, "n": s.n, "equations_tex": T.equations(s),
            "names": {k: T.name(k) for k in list(s.states) + list(s.params)},
            "plain": {k: T.plain(k) for k in list(s.states) + list(s.params)},
            "library": s.name in list_systems()}


# ====================================================================== jobs
def start_job(kind: str, cfg: dict, label: str = "", env: dict | None = None) -> Path:
    JOBS.mkdir(parents=True, exist_ok=True)
    job = JOBS / f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}{('_' + label) if label else ''}"
    k = 1
    while job.exists():
        k += 1
        job = JOBS / f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}-{k}{('_' + label) if label else ''}"
    job.mkdir(parents=True)
    (job / "request.json").write_text(json.dumps(cfg, indent=1, default=str))
    log = open(job / "log.txt", "w")
    e = {**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1", "NLDLAB_RUNS": str(RUNS)}
    kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen([sys.executable, "-u", "-m", "nldlab.cli", kind, str(job / "request.json"), "--job",
                          str(job), "--root", str(RUNS)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                         env=e, **kw)
    (job / "pid.txt").write_text(str(p.pid))
    return job


_JOB_PROCESS: dict[tuple[int, str], bool | None] = {}


def _command_line(pid: int) -> str | None:
    """The command line of a running process; '' if there is no such process; None if it cannot be read."""
    try:
        if os.name == "nt":
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                               capture_output=True, text=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return r.stdout.strip() if r.returncode == 0 else None
        f = Path(f"/proc/{int(pid)}/cmdline")
        if f.exists():
            return f.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        r = subprocess.run(["ps", "-o", "args=", "-p", str(int(pid))], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _is_job_process(pid: int, job: Path) -> bool | None:
    """Is process pid this job's own process? Windows reuses process numbers, so a job that ended can share its
    number with an unrelated program. True / False, or None if the command line cannot be read (then the
    number is trusted, as before). Checked once per job and remembered."""
    key = (int(pid), job.name)
    if key not in _JOB_PROCESS:
        line = _command_line(pid)
        _JOB_PROCESS[key] = None if line is None else ("nldlab.cli" in line and job.name in line)
    return _JOB_PROCESS[key]


def job_row(job: Path) -> dict:
    stt = read_status(job) or {"state": "starting", "progress": 0.0, "step": "starting"}
    kind = next((k for k in ("system_analysis", "firstlook", "ai_look", "crosscheck", "autocheck", "explore", "analyse", "train",
                               "experiment", "kuptsov") if job.name.startswith(k)),
                job.name.split("_")[0])
    label = job.name[len(kind) + 17:] if len(job.name) > len(kind) + 16 else ""
    if stt.get("state") in ("running", "starting"):
        pid = job / "pid.txt"
        p = int(pid.read_text() or 0) if pid.exists() else 0
        if pid.exists() and time.time() - job.stat().st_mtime > 5 and (not _alive(p) or _is_job_process(p, job) is False):
            stt = {**stt, "state": "failed", "error": stt.get("error") or "The process stopped unexpectedly."}
    return {"id": job.name, "kind": kind, "label": label.lstrip("_-0123456789") or label, **stt}


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            return str(pid) in out
        except OSError:
            return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:        # a finished child that was never reaped is a zombie: not alive
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        return True


def list_jobs(kind: str | None = None, limit: int = 60) -> list[dict]:
    if not JOBS.exists():
        return []
    out = []
    for d in sorted(JOBS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir() and (kind is None or d.name.startswith(kind)):
            out.append(job_row(d))
            if len(out) >= limit:
                break
    return out


@app.get("/api/jobs")
def jobs(kind: str | None = None, active: bool = False):
    rows = list_jobs(kind)
    if active:
        rows = [r for r in rows if r.get("state") in ("running", "starting")]
    return _json(rows)


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, lines: int = 60):
    f = JOBS / Path(job_id).name / "log.txt"
    if not f.exists():
        fail("no such job", 404)
    text = f.read_text(errors="replace").splitlines()
    return _json({"log": "\n".join(l for l in text[-lines:] if "warnings.warn" not in l)})


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: str):
    job = JOBS / Path(job_id).name
    pid = job / "pid.txt"
    if not pid.exists():
        fail("no such job", 404)
    p = int(pid.read_text() or 0)
    if job_row(job).get("state") not in ("running", "starting"):
        fail("This job is not running.", 409)
    if not _alive(p) or _is_job_process(p, job) is False:      # ended; its number may now belong to another program
        stt = read_status(job) or {}
        stt.update({"state": "failed", "error": stt.get("error") or "The process stopped unexpectedly."})
        (job / "status.json").write_text(json.dumps(stt, indent=1))
        return _json({"ok": True, "note": "the job had already ended; nothing was stopped"})
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.killpg(os.getpgid(p), signal.SIGTERM)
    except OSError:
        pass
    stt = read_status(job) or {}
    stt.update({"state": "failed", "error": "Stopped by you."})
    (job / "status.json").write_text(json.dumps(stt, indent=1))
    return _json({"ok": True})


# ====================================================================== state and projects
def _gpu() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    except Exception:  # noqa: BLE001
        return "PyTorch missing"


@lru_cache(maxsize=1)
def gpu_label() -> str:
    return _gpu()


def progress(s: ODESystem) -> dict:
    from nldlab.project import Project
    from nldlab.project_io import scorecard_jobs
    runs = [r for r in registry().runs() if r["system"] == s.name]
    cards = scorecard_jobs(RUNS, [r["id"] for r in runs])
    return {"analysis": Project(RUNS, s.name).analysis_status(s), "models": len(runs), "scorecards": len(cards)}


@app.get("/api/state")
def state():
    s = current_system()
    active = [r for r in list_jobs() if r.get("state") in ("running", "starting")]
    return _json({"project": s.name, "system": system_payload(s), "gpu": gpu_label(),
                  "jobs_running": len(active), "active_jobs": active[:8], "progress": progress(s),
                  "projects": sorted(known_systems())})


@app.get("/api/projects")
def projects():
    from nldlab.project_io import contents
    reg = registry()
    rows = []
    for name in sorted(known_systems()):
        try:
            c = contents(RUNS, reg, name)
        except Exception:  # noqa: BLE001
            continue
        sysd = c["system"]
        rows.append({"name": name, "analysis": c["analysis"], "models": len(c["runs"]), "datasets": len(c["datasets"]),
                     "scorecards": len(c["scorecards"]), "chat": c["chat"], "updated": c["updated"],
                     "imported": c["imported"], "equations_tex": T.equations(sysd) if sysd else [],
                     "params": dict(sysd.params) if sysd else {}, "param_ranges": dict(sysd.param_ranges) if sysd else {},
                     "names": {k: T.name(k) for k in (list(sysd.params) if sysd else [])}})
    return _json(rows)


@app.post("/api/projects/open")
def project_open(body: dict = Body(...)):
    name = body.get("name")
    known = known_systems()
    if name in known:
        s = system_of(known[name])
    elif name in list_systems():
        s = get_system(name)
    else:
        fail(f"no project {name}")
    from nldlab.project import Project
    Project(RUNS, s.name).save_system(s)
    write_state(project=s.name)
    return state()


@app.post("/api/projects/delete")
def project_delete(body: dict = Body(...)):
    from nldlab.project_io import delete_project
    name = body.get("name")
    if body.get("confirm") != name:
        fail("type the project name to confirm")
    delete_project(RUNS, registry(), name, models=bool(body.get("models")))
    if read_state().get("project") == name:
        write_state(project="vdp_bautin")
    return _json({"ok": True})


@app.get("/api/projects/{name}/export")
def project_export(name: str, data: int = 1, figures: int = 1, chat: int = 1):
    from nldlab.project_io import export_project
    blob = export_project(RUNS, registry(), name, include_data=bool(data), figures=bool(figures),
                          include_chat=bool(chat))
    return Response(blob, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="nldlab_project_{name}.zip"'})


@app.post("/api/projects/import/preview")
async def project_import_preview(file: UploadFile = File(...)):
    from nldlab.project_io import read_manifest
    try:
        info = read_manifest(await file.read())
    except Exception as exc:  # noqa: BLE001
        fail(f"This zip cannot be imported: {exc}")
    s = info["system"]
    return _json({"manifest": info["manifest"], "equations_tex": T.equations(s), "summary": info.get("summary")})


@app.post("/api/projects/import")
async def project_import(file: UploadFile = File(...), analyse: str = Form("1")):
    from nldlab.project_io import import_project
    try:
        out = import_project(RUNS, registry(), await file.read())
    except Exception as exc:  # noqa: BLE001
        fail(f"Import failed: {exc}")
    write_state(project=out["name"])
    if analyse == "1":
        start_job("system_analysis", {"system": out["system"].to_dict()}, label=out["name"])
    return _json({k: v for k, v in out.items() if k != "system"})


# ====================================================================== the system
@app.get("/api/library")
def library_systems():
    from nldlab.systems.library import LIBRARY
    out = []
    for name in list_systems():
        s = get_system(name)
        out.append({"name": name, "description": getattr(s, "description", "") or "", "n": s.n,
                    "params": list(s.params), "equations_tex": T.equations(s)})
    _ = LIBRARY
    return _json(out)


@app.post("/api/system/read")
def system_read(body: dict = Body(...)):
    """Read equations written freely (x' = ..., dx/dt = ..., LaTeX, second order) without saving anything."""
    from nldlab.systems.freeform import read_equations
    text = body.get("text", "")
    try:
        r = read_equations(text)
    except Exception as exc:  # noqa: BLE001
        return _json({"ok": False, "error": str(exc)})
    values = body.get("values") or {}
    params = {p: float(values.get(p, 1.0)) for p in r.params}
    try:
        s = ODESystem(body.get("name") or "draft", r.states, params, r.equations)
    except Exception as exc:  # noqa: BLE001
        return _json({"ok": False, "error": str(exc), "notes": r.notes})
    return _json({"ok": True, "states": r.states, "params": r.params, "equations": r.equations, "notes": r.notes,
                  "equations_tex": T.equations(s), "names": {k: T.name(k) for k in r.states + r.params}})


@app.post("/api/system/save")
def system_save(body: dict = Body(...)):
    from nldlab.systems.parser import validate_name
    try:
        name = validate_name(body.get("name") or "my_system", "system name")
        d = {"name": name, "states": body["states"], "params": {k: float(v) for k, v in body["params"].items()},
             "equations": body["equations"],
             "param_ranges": {k: [float(a), float(b)] for k, (a, b) in (body.get("param_ranges") or {}).items()},
             "region": {k: [float(a), float(b)] for k, (a, b) in (body.get("region") or {}).items()},
             "description": body.get("description") or "Written in NLD-Lab"}
        s = ODESystem.from_dict(d)
    except Exception as exc:  # noqa: BLE001
        fail(f"Not a valid system: {exc}")
    set_current(s)
    if body.get("signs"):
        from nldlab.project import Project
        Project(RUNS, s.name).save_json("signs", body["signs"])
    return state()


@app.post("/api/system/use")
def system_use(body: dict = Body(...)):
    name = body.get("name")
    if name not in list_systems():
        fail(f"no benchmark system {name}")
    s = get_system(name)
    from nldlab.project import Project
    Project(RUNS, s.name).save_system(s)
    write_state(project=s.name)
    return state()


@app.post("/api/system/update")
def system_update(body: dict = Body(...)):
    """Change values, ranges or region of the current system (e.g. 'Use the suggested ranges')."""
    set_current(_updated_system(current_system(), body))
    return state()


def _updated_system(s: ODESystem, body: dict) -> ODESystem:
    d = s.to_dict()
    if body.get("params"):
        d["params"] = {**d["params"], **{k: float(v) for k, v in body["params"].items() if k in d["params"]}}
    if body.get("param_ranges") is not None:
        rng = {k: [float(a), float(b)] for k, (a, b) in body["param_ranges"].items() if k in d["params"]}
        d["param_ranges"] = rng if body.get("replace_ranges") else {**d["param_ranges"], **rng}
        for k in body.get("drop_ranges", []):
            d["param_ranges"].pop(k, None)
    if body.get("region"):
        d["region"] = {**(d.get("region") or {}), **{k: [float(a), float(b)] for k, (a, b) in body["region"].items()}}
    try:
        return ODESystem.from_dict(d)
    except Exception as exc:  # noqa: BLE001
        fail(f"Not valid: {exc}")


@app.post("/api/system/signs")
def system_signs(body: dict = Body(...)):
    from nldlab.project import Project
    s = current_system()
    Project(RUNS, s.name).save_json("signs", {k: v for k, v in (body.get("signs") or {}).items() if v in ("positive", "negative")})
    return _json({"ok": True})


# ====================================================================== first look
def _signs(name: str) -> dict | None:
    from nldlab.project import Project
    return Project(RUNS, name).load_json("signs") or None


@app.post("/api/look")
def look(body: dict = Body(default={})):
    """The first look for the current system, or for a draft (body.system). Starts it when needed."""
    from nldlab.analysis.firstlook import compare_ranges, look_key
    if body.get("system"):
        try:
            s = ODESystem.from_dict({**body["system"], "name": body["system"].get("name") or "draft"})
        except Exception as exc:  # noqa: BLE001
            return _json({"status": "invalid", "error": str(exc)})
        signs = body.get("signs") or None
    else:
        s = current_system()
        signs = body.get("signs") or _signs(s.name)
    key = look_key(s, signs)
    lk = load_look(RUNS, key)
    if lk is not None and lk.get("error") and body.get("retry"):
        look_path(RUNS, key).unlink(missing_ok=True)
        lk = None
    if lk is not None:
        return _json({"status": "ready", "key": key, "look": lk, "warnings": compare_ranges(lk, s)})
    for r in list_jobs("firstlook", limit=40):
        if r["id"].endswith("_" + key) and r.get("state") in ("running", "starting"):
            return _json({"status": "running", "key": key})
    start_job("firstlook", {"system": s.to_dict(), "signs": signs}, label=key)
    return _json({"status": "running", "key": key})


@app.post("/api/look/ai")
def look_ai(body: dict = Body(default={})):
    from nldlab.analysis.firstlook import equations_key, look_key
    s = ODESystem.from_dict(body["system"]) if body.get("system") else current_system()
    ek = equations_key(s)
    f = look_path(RUNS, "ai_" + ek)
    if f.exists() and not body.get("retry"):
        return _json({"status": "ready", "ai": json.loads(f.read_text())})
    for r in list_jobs("ai_look", limit=40):
        if r.get("state") in ("running", "starting"):
            return _json({"status": "running" if r["id"].endswith("_" + ek) else "waiting"})
    cfg = llm_settings()
    if not cfg.get("auto_look", True) and not body.get("retry"):
        return _json({"status": "off"})
    lk_key = look_key(s, body.get("signs") or None)
    if load_look(RUNS, lk_key) is None:
        return _json({"status": "waiting"})
    env = {"NLDLAB_API_KEY": SECRETS["api_key"]} if SECRETS.get("api_key") else None
    start_job("ai_look", {"system": s.to_dict(), "key": lk_key, "out": ek,
                          "settings": {k: v for k, v in cfg.items() if k != "api_key"}}, label=ek, env=env)
    return _json({"status": "running"})


# ====================================================================== simulate and phase portrait
def _rk4_batch(system, X, pv, h, n, keep=1, backward=False):
    from nldlab.analysis.basins import _f_batch
    sgn = -1.0 if backward else 1.0
    out = [X.copy()]
    alive = np.ones(X.shape[1], bool)
    for i in range(n):
        k1 = sgn * _f_batch(system, X, pv)
        k2 = sgn * _f_batch(system, X + 0.5 * h * k1, pv)
        k3 = sgn * _f_batch(system, X + 0.5 * h * k2, pv)
        k4 = sgn * _f_batch(system, X + h * k3, pv)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        bad = ~np.all(np.isfinite(X), axis=0) | (np.abs(X).max(axis=0) > 1e8)
        alive &= ~bad
        X[:, bad] = np.nan
        if (i + 1) % keep == 0:
            out.append(X.copy())
        if not alive.any():
            break
    return np.stack(out)     # (T, n, N)


def _sys_from(body) -> ODESystem:
    if body.get("system"):
        return ODESystem.from_dict({**body["system"], "name": body["system"].get("name") or "draft"})
    return current_system()


def _pv(s: ODESystem, params: dict | None) -> np.ndarray:
    return s.param_vector({**s.params, **{k: float(v) for k, v in (params or {}).items() if k in s.params}})


@app.post("/api/simulate")
def simulate(body: dict = Body(...)):
    s = _sys_from(body)
    pv = _pv(s, body.get("params"))
    X0 = np.atleast_2d(np.array(body["x0"], dtype=float)).T          # (n, N)
    t_end = float(body.get("t_end", 20.0))
    dt = float(body.get("dt", 0.01))
    n = max(1, min(int(t_end / dt), 200_000))
    keep = max(1, n // 1500)
    out = {"t": [i * keep * dt for i in range(n // keep + 1)]}
    traj = _rk4_batch(s, X0, pv, dt, n, keep)
    out["forward"] = np.transpose(traj, (2, 0, 1)).tolist()             # (N, T, n)
    if body.get("backward"):
        tb = _rk4_batch(s, X0, pv, dt, n, keep, backward=True)
        out["backward"] = np.transpose(tb, (2, 0, 1)).tolist()
    return _json(out)


@app.post("/api/phase")
def phase(body: dict = Body(...)):
    """Vector field, short streamlines, nullclines and equilibria for a 2D view (or a 1D phase line)."""
    from nldlab.analysis.basins import _f_batch
    from nldlab.analysis.equilibria import find_equilibria
    s = _sys_from(body)
    pv = _pv(s, body.get("params"))
    pd = dict(zip(s.params, pv))
    axes = body.get("axes") or list(s.states[:2])
    region = s.region or {}
    lim = body.get("limits") or {k: region.get(k, [-3, 3]) for k in axes}
    out = {"axes": axes}
    try:
        eqs = find_equilibria(s, pd, n_starts=60, region_scale=1.3)
        out["equilibria"] = [{"x": e.x.tolist(), "kind": e.kind, "stable": bool(e.stable),
                              "eig": [[float(v.real), float(v.imag)] for v in e.eigenvalues]} for e in eqs]
    except Exception:  # noqa: BLE001
        out["equilibria"] = []
    base = np.array([np.mean(region.get(k, [0, 0])) if k not in axes else 0.0 for k in s.states])
    if len(eqs := out["equilibria"]):
        base = np.array([eqs[0]["x"][i] if s.states[i] not in axes else 0.0 for i in range(s.n)])
    if s.n == 1:
        xs = np.linspace(*lim[axes[0]], 400)
        F = _f_batch(s, xs[None, :], pv)[0]
        out["line"] = {"x": xs.tolist(), "f": F.tolist()}
        return _json(out)
    i0, i1 = s.states.index(axes[0]), s.states.index(axes[1])
    g = int(body.get("grid", 40))
    xs = np.linspace(*lim[axes[0]], g)
    ys = np.linspace(*lim[axes[1]], g)
    XX, YY = np.meshgrid(xs, ys)
    P = np.tile(base[:, None], (1, g * g))
    P[i0], P[i1] = XX.ravel(), YY.ravel()
    with np.errstate(all="ignore"):
        F = _f_batch(s, P, pv)
    out["grid"] = {"x": xs.tolist(), "y": ys.tolist(), "u": F[i0].reshape(g, g).tolist(), "v": F[i1].reshape(g, g).tolist()}
    # short streamlines from a coarse grid of seeds
    k = int(body.get("seeds", 18))
    sx = np.linspace(*lim[axes[0]], k + 2)[1:-1]
    sy = np.linspace(*lim[axes[1]], k + 2)[1:-1]
    SX, SY = np.meshgrid(sx, sy)
    S0 = np.tile(base[:, None], (1, k * k))
    S0[i0], S0[i1] = SX.ravel(), SY.ravel()
    # short streamlines of the direction field, traced in coordinates scaled to the plot box so that
    # both axes get smooth curves however different their ranges are
    lo = np.array([lim[axes[0]][0], lim[axes[1]][0]], float)
    sc = np.array([lim[axes[0]][1] - lim[axes[0]][0], lim[axes[1]][1] - lim[axes[1]][0]], float)
    rng = np.random.default_rng(0)
    S0[i0] += rng.uniform(-0.3, 0.3, k * k) * sc[0] / (k + 1)
    S0[i1] += rng.uniform(-0.3, 0.3, k * k) * sc[1] / (k + 1)

    def direction(P):
        with np.errstate(all="ignore"):
            F = _f_batch(s, P, pv)
        d = F[[i0, i1]] / sc[:, None]
        n = np.linalg.norm(d, axis=0)
        return np.where(n > 1e-12, d / np.maximum(n, 1e-12), 0.0)

    h, steps = 0.012, 26
    P = S0.copy()
    path = [P[[i0, i1]].copy()]
    for _ in range(steps):
        d1 = direction(P)
        Pm = P.copy()
        Pm[[i0, i1]] += 0.5 * h * d1 * sc[:, None]
        d2 = direction(Pm)
        P[[i0, i1]] += h * d2 * sc[:, None]
        out_box = np.any((P[[i0, i1]] - lo[:, None]) / sc[:, None] > 1.02, axis=0) | \
            np.any((P[[i0, i1]] - lo[:, None]) / sc[:, None] < -0.02, axis=0)
        P[:, out_box] = np.nan
        path.append(P[[i0, i1]].copy())
    tr = np.stack(path)          # steps+1, 2, seeds
    lines = []
    for j in range(k * k):
        seg = tr[:, :, j]
        seg = seg[np.all(np.isfinite(seg), axis=1)]
        if len(seg) > 3 and np.ptp((seg - lo) / sc, axis=0).max() > 0.01:
            lines.append(seg.round(5).tolist())
    out["streamlines"] = lines
    return _json(out)


# ====================================================================== analysis
@app.get("/api/analysis")
def analysis():
    from nldlab.figdata import analysis as figs
    from nldlab.project import Project, summarise
    s = current_system()
    proj = Project(RUNS, s.name)
    status = proj.analysis_status(s)
    res = proj.load_analysis() if status != "none" else None
    running = [r for r in list_jobs("system_analysis", limit=20)
               if r.get("state") in ("running", "starting") and r["label"].endswith(s.name)]
    out = {"status": status, "running": running[0] if running else None, "system": s.name}
    if res:
        out["summary"] = summarise(res)
        out["figures"] = figs(res)
        out["exact"] = res.get("exact")
        out["critical"] = (res.get("critical") or {}).get("criticals") or []
        eqs = res.get("equilibria") or []
        out["equilibria"] = [{"x": e.x.tolist(), "kind": e.kind, "stable": bool(e.stable),
                              "eig": [[float(v.real), float(v.imag)] for v in e.eigenvalues]} for e in eqs]
        out["saved"] = res.get("saved") or ""
        out["errors"] = res.get("errors", {})
    out["steps"] = analysis_steps(s, res, bool(running))
    out["ranges"] = {p: list(r) for p, r in s.param_ranges.items()}
    out["names"] = {k: T.name(k) for k in list(s.states) + list(s.params)}
    out["plain"] = {k: T.plain(k) for k in list(s.states) + list(s.params)}
    return _json(out)


def analysis_steps(s, res, running: bool) -> list[dict]:
    """The seven parts of "Analyse everything", each done, running, waiting, failed or not applicable."""
    res = res or {}
    errs = res.get("errors") or {}
    ranged = [p for p in s.params if p in s.param_ranges]
    one = res.get("one_param") or {}
    two = res.get("two_param") or {}
    parts = [
        ("Exact analysis", True, res.get("exact") is not None or "critical" in res, "exact" in errs),
        ("Equilibria", True, "equilibria" in res and res.get("equilibria") is not None, "equilibria" in errs),
        ("1D diagrams", bool(ranged), bool(ranged) and all(p in one for p in ranged),
         any(k.startswith("one:") for k in errs)),
        ("Limit cycles", s.n == 2 and bool(ranged), bool(one) and all(p in one for p in ranged),
         any(k.startswith("cycles:") for k in errs)),
        ("2D diagram", len(ranged) >= 2, bool(two), "two" in errs),
        ("Fold of cycles", len(ranged) >= 2 and s.n == 2, bool(two) and two.get("lpc") is not None, "lpc" in errs),
        ("Basins", s.n <= 3, "basins" in res, "basins" in errs),
    ]
    out, current = [], False
    fresh = running and res.get("partial")
    for label, applies, done, failed in parts:
        if not applies:
            state = "skip"
        elif done and (not running or fresh):
            state = "failed" if failed and not done else "done"
        elif failed and not running:
            state = "failed"
        elif running and not current:
            state, current = "running", True
        elif running:
            state = "waiting"
        else:
            state = "missing"
        out.append({"label": label, "state": state})
    return out


def _outdated(data, res) -> bool:
    """A check is out of date when the analysis changed, or was (re)computed after it, or was unfinished."""
    if not data:
        return False
    return bool(data.get("fingerprint") != res.get("fingerprint") or res.get("partial")
                or str(res.get("computed") or "") > str(data.get("computed") or ""))


def _recompare(data, res, s, tool):
    """Redo the comparison with the current rules, from the tool's saved output (no rerun needed)."""
    if not data or not res or "bk" not in data:
        return data
    try:
        from nldlab.crosscheck import compare
        from nldlab.figdata import analysis as figs
        vary = data.get("vary") or [p for p in s.params if p in s.param_ranges][:2]
        data["comparison"] = compare(figs(res), data["bk"], {p: s.param_ranges[p] for p in vary if p in s.param_ranges}, tool=tool)
    except Exception:  # noqa: BLE001 - keep the saved comparison
        pass
    return data


@app.get("/api/crosscheck")
def crosscheck_get():
    import importlib.util
    from nldlab.project import Project
    s = current_system()
    f = RUNS / "projects" / s.name / "crosscheck.json"
    data = json.loads(f.read_text()) if f.exists() else None
    res = Project(RUNS, s.name).load_analysis() or {}
    data = _recompare(data, res, s, "BifurcationKit")
    running = [r for r in list_jobs("crosscheck", limit=10) if r.get("state") in ("running", "starting")
               and r["label"].endswith(s.name)]
    last = next((r for r in list_jobs("crosscheck", limit=10) if r["label"].endswith(s.name)), None)
    return _json({"result": data, "running": running[0] if running else None,
                  "failed": last if last and last.get("state") == "failed" else None,
                  "outdated": _outdated(data, res),
                  "installed": importlib.util.find_spec("juliacall") is not None,
                  "analysis": bool(res)})


@app.post("/api/crosscheck/run")
def crosscheck_run():
    import importlib.util
    s = current_system()
    if importlib.util.find_spec("juliacall") is None:
        fail("The cross-check needs the juliacall package. Run scripts\\install_bifurcationkit.bat once, then try again.")
    job = start_job("crosscheck", {"system": s.to_dict()}, label=s.name)
    return _json({"job": job.name})




@app.get("/api/truth")
def truth_get():
    """The system's ground truth (AUTO-07p, checked against the other tools), if made for the current analysis."""
    from nldlab import truth as T
    from nldlab.project import Project
    s = current_system()
    res = Project(RUNS, s.name).load_analysis() or {}
    t = T.load(RUNS, s.name, res.get("fingerprint")) if res.get("fingerprint") and not res.get("partial") else None
    if t:
        t = {**t, "curves": None}            # the page needs the points, not the sampled curves
    return _json({"truth": t})


@app.get("/api/range_suggestion")
def range_suggestion():
    """Narrower ranges when part of a range has no equilibrium (keeps every bifurcation and limit cycle found)."""
    from nldlab import ranges as RG
    from nldlab import truth as T
    from nldlab.figdata import analysis as figs
    from nldlab.project import Project
    s = current_system()
    sug = _range_suggestion(s)
    return _json({"suggestion": sug, "current": {p: list(map(float, r)) for p, r in s.param_ranges.items()}})


def _range_suggestion(s: ODESystem) -> dict | None:
    from nldlab import ranges as RG
    from nldlab import truth as T
    from nldlab.figdata import analysis as figs
    from nldlab.project import Project
    res = Project(RUNS, s.name).load_analysis()
    if not res or res.get("partial") or res.get("fingerprint") != _fingerprint(s):
        return None
    sug = RG.suggest(s, figs(res), T.load(RUNS, s.name, res.get("fingerprint")))
    return sug if sug["ranges"] else None


def _fingerprint(s) -> str:
    from nldlab.project import fingerprint
    return fingerprint(s)

@app.get("/api/autocheck")
def autocheck_get():
    from nldlab import auto07p
    from nldlab.project import Project
    s = current_system()
    f = RUNS / "projects" / s.name / "auto_check.json"
    data = json.loads(f.read_text()) if f.exists() else None
    res = Project(RUNS, s.name).load_analysis() or {}
    data = _recompare(data, res, s, "AUTO-07p")
    running = [r for r in list_jobs("autocheck", limit=10) if r.get("state") in ("running", "starting")
               and r["label"].endswith(s.name)]
    last = next((r for r in list_jobs("autocheck", limit=10) if r["label"].endswith(s.name)), None)
    return _json({"result": data, "running": running[0] if running else None,
                  "failed": last if last and last.get("state") == "failed" else None,
                  "outdated": _outdated(data, res),
                  "installed": auto07p.installed(), "analysis": bool(res)})


@app.post("/api/autocheck/run")
def autocheck_run():
    from nldlab import auto07p
    s = current_system()
    if not auto07p.installed():
        fail("The AUTO-07p cross-check needs a one-time setup. Run scripts\install_auto07p.bat, then try again.")
    job = start_job("autocheck", {"system": s.to_dict()}, label=s.name)
    return _json({"job": job.name})

@app.post("/api/analysis/run")
def analysis_run():
    s = current_system()
    if not s.param_ranges:
        fail("Give at least one parameter a range first (System page).")
    job = start_job("system_analysis", {"system": s.to_dict()}, label=s.name)
    return _json({"job": job.name})


@app.post("/api/analysis/explore")
def analysis_explore(body: dict = Body(...)):
    """Analyse → Explore: one diagram, cycle scan or basin map with custom settings (a job; not saved to the project)."""
    s = current_system()
    what = body.get("what")
    if what not in ("diagram", "cycles", "basins"):
        fail("Choose a diagram, a cycle scan or a basin map.")
    if what in ("diagram", "cycles") and body.get("param") not in s.params:
        fail("Choose a parameter to vary.")
    if what == "cycles" and s.n != 2:
        fail("Cycle scans need a system with two states.")
    if what == "basins" and s.n > 3:
        fail("Basin maps are for systems with up to 3 states.")
    job = start_job("explore", {**body, "system": s.to_dict()}, label=s.name)
    return _json({"job": job.name})


@app.get("/api/analysis/explore")
def analysis_explore_list():
    """Recent explorations of the current system, newest first, with their figure data once finished."""
    s = current_system()
    out = []
    for r in list_jobs("explore", limit=30):
        if not r["label"].endswith(s.name):
            continue
        f = JOBS / r["id"] / "explore.json"
        if r.get("state") == "done" and f.exists():
            try:
                r["explore"] = json.loads(f.read_text())
            except json.JSONDecodeError:
                pass
        out.append(r)
        if len(out) >= 8:
            break
    return _json(out)


@app.get("/api/analysis/download")
def analysis_download():
    from nldlab.project import Project
    from nldlab.project_io import _analysis_files
    s = current_system()
    res = Project(RUNS, s.name).load_analysis()
    if not res:
        fail("No analysis yet")
    files = _analysis_files(s, res, figures=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(f"{s.name}_analysis/{k.split('/', 1)[-1]}", v)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{s.name}_analysis.zip"'})


# ====================================================================== findings (the user's own analysis)
@app.get("/api/findings")
def findings_list():
    from nldlab import findings as F
    s = current_system()
    return _json({"items": F.load(RUNS, s.name), "names": {k: T.name(k) for k in list(s.states) + list(s.params)}})


@app.post("/api/findings")
def findings_add(body: dict = Body(...)):
    from nldlab import findings as F
    s = current_system()
    if body.get("finding"):
        f = F.clean(body["finding"])
    else:
        f = F.parse_text(body.get("text", ""), s)
    f["check"] = F.check(s, f, ranges=s.param_ranges)
    items = [x for x in F.load(RUNS, s.name) if x["id"] != f["id"]] + [f]
    F.save(RUNS, s.name, items)
    return _json(f)


@app.patch("/api/findings/{fid}")
def findings_edit(fid: str, body: dict = Body(...)):
    from nldlab import findings as F
    s = current_system()
    items = F.load(RUNS, s.name)
    for i, x in enumerate(items):
        if x["id"] == fid:
            merged = F.clean({**x, **body, "id": fid})
            if any(k in body for k in ("text", "kind", "params", "state", "detail")):
                merged["check"] = F.check(s, merged, ranges=s.param_ranges)
            items[i] = merged
            F.save(RUNS, s.name, items)
            return _json(merged)
    fail("no such finding", 404)


@app.delete("/api/findings/{fid}")
def findings_delete(fid: str):
    from nldlab import findings as F
    s = current_system()
    F.save(RUNS, s.name, [x for x in F.load(RUNS, s.name) if x["id"] != fid])
    return _json({"ok": True})


@app.post("/api/findings/recheck")
def findings_recheck():
    from nldlab import findings as F
    s = current_system()
    items = F.load(RUNS, s.name)
    for x in items:
        x["check"] = F.check(s, x, ranges=s.param_ranges)
    F.save(RUNS, s.name, items)
    return _json({"items": items})


# ====================================================================== training
MODEL_FIELDS = {
    # field: (label, applies to kinds, default, kind of control, min, max, tooltip)
    "hidden": ("Hidden units per layer", ("mlp_map", "neural_ode", "bifnet", "bifnet_plain"), 64, "int", 4, 1024,
               "Neurons in each hidden layer. More can represent sharper dynamics but trains slower."),
    "depth": ("Layers", ("mlp_map", "neural_ode", "bifnet", "bifnet_plain"), 2, "int", 1, 8,
              "Number of hidden layers."),
    "act": ("Activation", ("mlp_map", "neural_ode"), "tanh", ["tanh", "relu", "silu"], None, None,
            "Smooth activations (tanh, silu) suit smooth vector fields."),
    "odd": ("Symmetric (odd) model", ("bifnet", "bifnet_plain"), False, "bool", None, None,
            "Forces g(-x) = -g(x). Only for systems with that symmetry."),
    "n_hidden": ("Hidden units", ("euler_map",), 100, "int", 4, 2048, "Width of the Euler-map network."),
    "degree": ("Polynomial degree", ("sindy",), 3, "int", 1, 6, "Highest power in the candidate terms."),
    "threshold": ("Sparsity threshold", ("sindy",), 0.001, "float", 0.0, 1.0,
                  "A term is dropped when its contribution is below this fraction of the derivative's size."),
    "backend": ("Fitting library", ("sindy",), "auto", ["auto", "pysindy", "nldlab"], None, None,
                "pysindy: the PySINDy package (STLSQ, 4th-order finite differences). nldlab: NLD-Lab's own "
                "integral-form fit, no extra package. auto: PySINDy when installed."),
    "solver": ("ODE solver", ("neural_ode",), "rk4", ["rk4", "dopri5", "midpoint", "euler"], None, None,
               "Integrator from torchdiffeq. rk4: fixed steps of dt (fast). dopri5: adaptive, more accurate, slower."),
}
TRAIN_FIELDS = {
    "epochs": ("Epochs", 300, "int", 1, 5000, "Passes through the training data."),
    "batch_size": ("Batch size", 1000, "int", 16, 65536, "Examples per weight update."),
    "lr": ("Learning rate", 0.001, "float", 1e-6, 1.0, "Adam step size; decays (cosine) to 1e-5."),
    "patience": ("Early stopping patience", 40, "int", 1, 5000, "Epochs without validation improvement before stopping."),
    "rollout": ("Steps per training window", 1, "int", 1, 100, "1 = one-step loss; more = multi-step loss."),
    "loss": ("Loss", "mse", ["mse", "mae"], None, None, "Mean squared or mean absolute error."),
    "w_eq": ("Weight: equilibria", 1.0, "float", 0.0, 100.0, "Knowledge loss on the true equilibria (BifNet)."),
    "w_jac": ("Weight: Jacobians", 0.1, "float", 0.0, 100.0, "Knowledge loss on the true Jacobians (BifNet)."),
    "w_far": ("Weight: far field", 0.01, "float", 0.0, 100.0, "Knowledge loss outside the training region (BifNet)."),
}
KIND_LABEL = {"sindy": "SINDy", "bifnet": "BifNet", "bifnet_plain": "BifNet (no knowledge)", "euler_map": "Euler map",
              "mlp_map": "MLP map", "neural_ode": "Neural ODE", "esn": "Reservoir (ESN)"}


@app.get("/api/train/setup")
def train_setup():
    from nldlab import findings as F
    from nldlab.analysis.firstlook import look_key
    from nldlab.assistant.recommend import recommend
    s = current_system()
    vary = [p for p in s.params if p in s.param_ranges][:2]
    lk = load_look(RUNS, look_key(s, _signs(s.name))) or {}
    dt = float(lk.get("dt") or 0.01)
    recs = []
    try:
        for r in recommend(s, vary, dt)[1]:
            d = r.to_dict()
            kind = d.get("kind")
            name = d.get("name") or kind
            model = {"name": name, "kind": "bifnet_plain" if name == "bifnet_plain" else kind,
                     "label": KIND_LABEL.get(name, KIND_LABEL.get(kind, kind)),
                     "score": d.get("score"), "reason": " ".join(d.get("reasons") or []),
                     "warning": " ".join(d.get("cautions") or []), "arch": d.get("arch") or {},
                     "train": d.get("train") or {}, "selected": bool((d.get("score") or 0) >= 0.6)}
            recs.append(model)
    except Exception as exc:  # noqa: BLE001
        recs = []
        print("recommend failed:", exc)
    thin = ((lk.get("plane") or {}).get("thin")) or []
    fl = [f for f in F.load(RUNS, s.name) if f.get("use_train")]
    return _json({"vary": vary, "ranges": {p: s.param_ranges[p] for p in vary}, "dt": dt,
                  "names": {k: T.name(k) for k in s.params}, "plain": {k: T.plain(k) for k in s.params},
                  "balanced": bool(thin), "thin": thin, "models": recs,
                  "model_fields": MODEL_FIELDS, "train_fields": TRAIN_FIELDS, "kind_label": KIND_LABEL,
                  "findings": len(fl), "symmetric": any(f.get("label") == "Symmetry" for f in lk.get("structure", []))})


@app.get("/api/train/used_seeds")
def train_used_seeds():
    """Seeds already used per model name for the current system. Training again with the same seed, data and
    settings gives a byte-for-byte copy of the earlier model, so the Train page warns about it."""
    s = current_system()
    used: dict[str, list[int]] = {}
    for r in registry().runs(system=s.name):
        name = str(r.get("tag") or r["kind"]).split(":")[-1]
        if r.get("seed") is not None and int(r["seed"]) not in used.setdefault(name, []):
            used[name].append(int(r["seed"]))
    return {k: sorted(v) for k, v in used.items()}


@app.post("/api/train/estimate")
def train_estimate(body: dict = Body(...)):
    from nldlab.assistant.actions import estimate_minutes
    try:
        m = estimate_minutes(body, registry())
    except Exception:  # noqa: BLE001
        m = None
    return _json({"minutes": m})


def _train_cfg(body: dict, s: ODESystem) -> dict:
    from nldlab import findings as F
    vary = [v for v in body.get("vary", []) if v in s.params]
    if not vary:
        fail("Choose at least one parameter to vary (it needs a range).")
    models = []
    for m in body.get("models", []):
        if m.get("enabled") is False:
            continue
        kind = m["kind"]
        if kind not in KIND_LABEL:
            fail(f"unknown model type {kind}")
        tr = {"epochs": 300, "batch_size": 1000, **{k: v for k, v in (m.get("train") or {}).items() if k in TRAIN_FIELDS}}
        if kind == "bifnet_plain":
            kind = "bifnet"
            tr.update(w_eq=0.0, w_jac=0.0, w_far=0.0)
        models.append({"name": m.get("name") or kind, "kind": kind,
                       "arch": {k: v for k, v in (m.get("arch") or {}).items() if k in MODEL_FIELDS}, "train": tr})
    if not models:
        fail("Choose at least one model.")
    data = {"n_chunks": 100_000, "chunk_len": 10, "dt": 0.01, "sampling": "uniform", **(body.get("data") or {})}
    cfg = {"system": s.to_dict(), "vary": vary, "data": data, "models": models,
           "seeds": [int(x) for x in (body.get("seeds") or [0])], "tag": body.get("tag") or None}
    if body.get("split"):
        cfg["split"] = {k: float(v) for k, v in body["split"].items() if k in ("train", "val", "test")}
    if body.get("use_findings"):
        cfg["findings"] = [f for f in F.load(RUNS, s.name) if f.get("use_train")]
        cfg["findings_weight"] = float(body.get("findings_weight", 1.0))
    return cfg


@app.post("/api/train")
def train_start(body: dict = Body(...)):
    s = current_system()
    cfg = _train_cfg(body, s)
    job = start_job("train", cfg, label=s.name)
    return _json({"job": job.name})


# ====================================================================== models, datasets, comparisons
def _run_rows(system_name: str | None = None) -> list[dict]:
    reg = registry()
    rows = []
    for r in reg.runs():
        if system_name and r["system"] != system_name:
            continue
        m = r.get("metrics") or {}
        rows.append({"id": r["id"], "system": r["system"], "kind": r["kind"], "name": (r.get("tag") or "").split(":")[-1],
                     "tag": r.get("tag"), "seed": r.get("seed"), "n_params": r.get("n_params"),
                     "dataset_id": r.get("dataset_id"), "created": r.get("created"),
                     "val_1step": m.get("val_1step"), "val_10step": m.get("val_10step"),
                     "test_1step": m.get("test_1step"), "test_10step": m.get("test_10step"),
                     "replicates": m.get("phase3_replicates"), "train_seconds": r.get("train_seconds"),
                     "device": r.get("device")})
    return sorted(rows, key=lambda r: -r["id"])


@app.get("/api/models")
def models(system: str | None = None, all: int = 0):
    s = current_system()
    return _json(_run_rows(None if all else (system or s.name)))


@app.get("/api/library/stats")
def library_stats():
    def size(d: Path) -> int:
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d.exists() else 0
    reg = registry()
    return _json({"bytes": size(RUNS / "models") + size(RUNS / "datasets"), "models": len(reg.runs()),
                  "datasets": len(reg.datasets())})


@app.get("/api/datasets")
def datasets(all: int = 0):
    reg = registry()
    s = current_system()
    out = []
    for d in reg.datasets():
        if not all and d.get("system") != s.name:
            continue
        out.append({k: d.get(k) for k in ("id", "system", "n_chunks", "chunk_len", "dt", "vary", "sampling", "created", "path")})
        try:
            out[-1]["mb"] = round(reg.resolve(d["path"]).with_suffix(".npz").stat().st_size / 1e6, 1)
        except (OSError, KeyError, TypeError):
            out[-1]["mb"] = None
    return _json(sorted(out, key=lambda d: -d["id"]))


@app.post("/api/compare")
def compare_start(body: dict = Body(...)):
    from nldlab import findings as F
    s = current_system()
    ids = [int(i) for i in body.get("run_ids", [])]
    if not ids:
        fail("Choose models to compare.")
    cfg = {"run_ids": ids, "quick": bool(body.get("quick", True)), "lpc": bool(body.get("lpc", True)),
           "prob": bool(body.get("prob", False)), "score_against": body.get("score_against", "both")}
    if body.get("use_findings", True):
        cfg["findings"] = [f for f in F.load(RUNS, s.name) if f.get("use_test")]
    job = start_job("analyse", cfg, label=s.name)
    return _json({"job": job.name})


@app.get("/api/scorecards")
def scorecards():
    from nldlab.project_io import scorecard_jobs
    s = current_system()
    ids = [r["id"] for r in registry().runs() if r["system"] == s.name]
    out = []
    for job in scorecard_jobs(RUNS, ids):
        try:
            sc = json.loads((job / "scorecard.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        ms = sc.get("models", {})
        out.append({"id": job.name, "models": len(ms),
                    "replicating": sum(1 for v in ms.values() if v.get("metrics", {}).get("replicates")),
                    "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(job.stat().st_mtime))})
    return _json(out)


def _sindy_coefficients(true_sys: ODESystem, learned: ODESystem) -> list[dict] | None:
    """Term-by-term coefficients of the true and the SINDy right-hand sides (None if the truth is not polynomial).

    Parameters the model did not vary are replaced by their current values in the true equations.
    """
    import sympy as sp
    fixed = {sp.Symbol(k, real=True): v for k, v in true_sys.params.items() if k not in learned.params}
    gens = [sp.Symbol(k, real=True) for k in list(true_sys.states) + list(learned.params)]
    rows = []
    for st, ft, fl in zip(true_sys.states, true_sys.f_expr, learned.f_expr):
        try:
            pt = sp.Poly(sp.expand(ft.subs(fixed)), *gens)
            pl = sp.Poly(sp.expand(fl), *gens)
        except sp.PolynomialError:
            return None
        dt, dl = dict(pt.terms()), dict(pl.terms())
        if not all(c.is_number for c in list(dt.values()) + list(dl.values())):
            return None
        for mon in sorted(set(dt) | set(dl), key=lambda m: (sum(m), [-e for e in m])):
            term = sp.Mul(*[g ** e for g, e in zip(gens, mon)])
            rows.append({"state": st, "state_tex": T.name(st), "term_tex": T.expr(term) if term != 1 else "1",
                         "true": float(dt.get(mon, 0)), "found": float(dl.get(mon, 0))})
    return rows


@app.get("/api/scorecards/{job_id}")
def scorecard(job_id: str):
    job = JOBS / Path(job_id).name
    f = job / "scorecard.json"
    if not f.exists():
        fail("no scorecard", 404)
    sc = json.loads(f.read_text())
    reg = registry()
    curves = {}
    sindy = {}
    sindy_coef = {}
    for name in sc.get("models", {}):
        rid = int(name.split(":")[0]) if name.split(":")[0].isdigit() else None
        if rid is None:
            continue
        try:
            r = reg.run(rid)
            hp = reg.resolve(r["history_path"])
            h = json.loads(hp.read_text()) if hp.exists() else {}
            if h.get("val") and len(h["val"]) > 1:
                curves[name] = {"epoch": h.get("epoch") or list(range(1, len(h["val"]) + 1)), "val": h["val"],
                                "kind": r["kind"]}
            if r["kind"] == "sindy":
                m = reg.load_model(rid)
                ls = m.to_system(name="learned")
                sindy[name] = T.equations(ls)
                coef = _sindy_coefficients(current_system(), ls)
                if coef:
                    sindy_coef[name] = coef
        except Exception:  # noqa: BLE001
            continue
    files = [p.name for p in job.iterdir() if p.suffix in (".png", ".pdf", ".csv", ".json", ".txt")]
    s = current_system()
    return _json({"id": job.name, "scorecard": sc, "curves": curves, "sindy": sindy, "sindy_coef": sindy_coef, "files": files,
                  "true_tex": T.equations(s), "names": {k: T.name(k) for k in list(s.states) + list(s.params)}})


@app.get("/api/files/jobs/{job_id}/{fname}")
def job_file(job_id: str, fname: str, download: int = 0):
    f = JOBS / Path(job_id).name / Path(fname).name
    if not f.exists() or f.suffix not in (".png", ".pdf", ".csv", ".json", ".txt"):
        fail("no such file", 404)
    return FileResponse(f, filename=f.name if download else None)


@app.get("/api/scorecards/{job_id}/zip")
def scorecard_zip(job_id: str):
    from nldlab.export import zip_folder
    job = JOBS / Path(job_id).name
    if not job.exists():
        fail("no such comparison", 404)
    return Response(zip_folder(job), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{job.name}.zip"'})


@app.post("/api/models/{rid}/simulate")
def model_simulate(rid: int, body: dict = Body(...)):
    """A trained model's trajectory from x0 next to the true one."""
    import torch
    reg = registry()
    model = reg.load_model(rid)
    s = reg.system_for_run(rid)
    info = reg.dataset_info(reg.run(rid)["dataset_id"])
    vary = info.get("vary") or []
    params = {**s.params, **{k: float(v) for k, v in (body.get("params") or {}).items() if k in s.params}}
    steps = int(min(body.get("steps", 500), 20000))
    x0 = np.array(body["x0"], dtype=float)
    with torch.no_grad():
        p = torch.tensor([[params[v] for v in vary]], dtype=torch.float32)
        x = torch.tensor(x0[None, :], dtype=torch.float32)
        traj = model.rollout(x, p, steps)[0].numpy()
    dt = float(getattr(model, "dt", info.get("dt") or 0.01))
    true = _rk4_batch(s, x0[:, None], s.param_vector(params), dt, steps)[:, :, 0]
    return _json({"t": [i * dt for i in range(steps + 1)], "model": traj.tolist(), "true": true.tolist(),
                  "states": s.states})


@app.post("/api/library/download")
def library_download(body: dict = Body(...)):
    from nldlab.export import dataset_bundle, models_bundle
    reg = registry()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        ids = [int(i) for i in body.get("model_ids", [])]
        if ids:
            z.writestr("models.zip", models_bundle(reg, ids))
        for did in body.get("dataset_ids", []):
            try:
                row = reg.dataset_info(int(did))
                z.writestr(f"dataset_{int(did):05d}.zip", dataset_bundle(reg.resolve(row["path"])))
            except Exception as exc:  # noqa: BLE001
                z.writestr(f"dataset_{did}_error.txt", str(exc))
        if body.get("trajectories") and ids:
            import pandas as pd
            for rid in ids:
                try:
                    s = reg.system_for_run(rid)
                    x0 = [float(np.mean(s.region.get(k, [0.5, 0.5]))) + 0.1 for k in s.states]
                    r = json.loads(model_simulate(rid, {"x0": x0, "steps": 1000}).body)
                    df = pd.DataFrame({"t": r["t"], **{f"{st}_model": [row[i] for row in r["model"]] for i, st in enumerate(r["states"])},
                                       **{f"{st}_true": [row[i] for row in r["true"]] for i, st in enumerate(r["states"])}})
                    z.writestr(f"trajectory_model_{rid}.csv", df.to_csv(index=False))
                except Exception as exc:  # noqa: BLE001
                    z.writestr(f"trajectory_model_{rid}_error.txt", str(exc))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="nldlab_download.zip"'})


@app.post("/api/library/delete")
def library_delete(body: dict = Body(...)):
    reg = registry()
    for rid in body.get("model_ids", []):
        try:
            reg.delete_run(int(rid))
        except Exception:  # noqa: BLE001
            pass
    return _json({"ok": True})


# ====================================================================== share (opt-in)
@app.get("/api/share/options")
def share_options():
    from nldlab.share import CONSENT_ITEMS, LICENSES, config, list_receipts, policy_text
    s = current_system()
    return _json({"models": _run_rows(s.name), "consent": CONSENT_ITEMS, "licenses": LICENSES,
                  "maintainer": config(), "policy": policy_text(),
                  "receipts": [{"id": r.contribution_id, "zip": str(r.zip_path), "mailto": r.mailto(),
                                "withdrawal": r.withdrawal_key} for r in list_receipts(RUNS / "contributions")][:20]})


@app.post("/api/share/create")
def share_create(body: dict = Body(...)):
    from nldlab.share import (Contributor, Selection, new_contribution_id, plan_contribution, valid_orcid,
                              write_contribution)
    c = body.get("contributor") or {}
    if c.get("orcid") and not valid_orcid(c["orcid"]):
        fail("That ORCID iD is not valid.")
    sel = Selection(run_ids=[int(i) for i in body.get("run_ids", [])],
                    private_systems=set(body.get("private_systems") or []),
                    include_models=bool(body.get("include_models", True)),
                    include_curves=bool(body.get("include_curves", True)),
                    include_figures=bool(body.get("include_figures", True)),
                    include_datasets=bool(body.get("include_datasets", False)))
    plan = plan_contribution(registry(), JOBS, sel, Contributor(c.get("name", ""), c.get("affiliation", ""),
                                                                c.get("orcid", ""), c.get("note", "")),
                             contribution_id=new_contribution_id())
    if body.get("preview"):
        return _json({"files": [{"path": f.path, "bytes": len(f.content), "description": f.description}
                                for f in plan.files], "total": plan.total_bytes})
    rec = write_contribution(plan, RUNS / "contributions", body.get("license", "CC-BY-4.0"), body.get("consent", []))
    return _json({"zip": str(rec.zip_path), "mailto": rec.mailto(), "withdrawal": rec.withdrawal_key,
                  "id": rec.contribution_id, "email": rec.email_to})


# ====================================================================== assistant
def llm_settings() -> dict:
    from nldlab.assistant.llm import DEFAULTS
    f = RUNS / "assistant_settings.json"
    try:
        cfg = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):
        cfg = {"backend": "ollama", **DEFAULTS["ollama"], "auto_look": True}
    return cfg


@app.get("/api/assistant/settings")
def assistant_settings():
    from nldlab.assistant.llm import CLAUDE_MODELS, DEFAULTS
    cfg = llm_settings()
    return _json({**cfg, "has_key": bool(SECRETS.get("api_key")), "defaults": DEFAULTS, "claude_models": CLAUDE_MODELS,
                  "last_error": LLM_STATE["error"]})


@app.post("/api/assistant/settings")
def assistant_settings_save(body: dict = Body(...)):
    if "api_key" in body:
        SECRETS["api_key"] = body.pop("api_key") or None
    cfg = {**llm_settings(), **{k: v for k, v in body.items() if k in ("backend", "url", "model", "temperature", "auto_look")}}
    (RUNS / "assistant_settings.json").parent.mkdir(parents=True, exist_ok=True)
    (RUNS / "assistant_settings.json").write_text(json.dumps(cfg, indent=1))
    LLM_STATE["error"] = None
    return assistant_settings()


@app.get("/api/assistant/models")
def assistant_models():
    from nldlab.assistant.llm import LLMError, model_fit, ollama_model_info, rank_ollama_models, total_ram_bytes
    cfg = llm_settings()
    try:
        infos = ollama_model_info(cfg.get("url") or "http://localhost:11434")
        ram = total_ram_bytes()
        ranked = rank_ollama_models(infos, ram)
        return _json({"ok": True, "models": [{"name": i["name"], "fit": model_fit(i, ram)} for i in ranked]})
    except LLMError as exc:
        return _json({"ok": False, "error": str(exc), "models": []})


@app.post("/api/assistant/test")
def assistant_test():
    from nldlab.assistant.llm import LLMError, make_backend
    try:
        msg = make_backend({**llm_settings(), "api_key": SECRETS.get("api_key")}).check()
        LLM_STATE["error"] = None
        return _json({"ok": True, "message": msg})
    except LLMError as exc:
        LLM_STATE["error"] = friendly_llm_error(str(exc))
        return _json({"ok": False, "message": LLM_STATE["error"]})


def friendly_llm_error(text: str) -> str:
    if "llama-server" in text:
        detail = re.sub(r"\s+", " ", text)[:300]
        if "not found" in text:
            return ("Ollama could not find its llama-server program, which newer Ollama versions use to run this "
                    "model, so the install is incomplete (an interrupted update, or antivirus removed the file). "
                    "Quit Ollama, reinstall it from ollama.com, and check that your antivirus has not quarantined "
                    f"llama-server.exe. Ollama said: {detail}")
        return ("Ollama's llama-server stopped while loading this model (often: the model is too large for the "
                "memory, or the Ollama version is too old for it). Try a smaller model such as gemma3:12b, or "
                f"update Ollama. Ollama said: {detail}")
    if "Cannot reach" in text or "refused" in text.lower() or "URLError" in text:
        return "The language model is not running. Start Ollama (or choose another model in settings), then try again."
    if "not found" in text and "model" in text.lower():
        return "That model is not installed in Ollama. Pick an installed one in settings."
    return text[:400]


def _chat_path(name: str) -> Path:
    return RUNS / "projects" / name / "chat.json"


def load_chat(name: str) -> list[dict]:
    f = _chat_path(name)
    try:
        return json.loads(f.read_text()) if f.exists() else []
    except json.JSONDecodeError:
        return []


def save_chat(name: str, chat: list[dict]) -> None:
    f = _chat_path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(chat, indent=1, default=str))
    tmp.replace(f)


PAGES = {
    "system": "System: define the equations, see the first look (equilibria, conditions, organising points, the "
              "parameter plane), set values, ranges and the state region, explore trajectories.",
    "analyse": "Analyse: the full ground truth (one- and two-parameter diagrams, limit cycles, fold of cycles, basins) "
               "and the user's own findings.",
    "train": "Train: data settings, train/validation/test split, model cards with settings, running jobs.",
    "compare": "Compare: scorecards of trained models against the truth and the user's findings, learning curves.",
    "share": "Share: optional contribution of results to the NLD-Lab maintainer for publication.",
    "projects": "Projects: every system with its results; export and import.",
    "library": "Library: all trained models and datasets; downloads.",
}


@lru_cache(maxsize=16)
def _facts_cached(spec_json: str, n_runs: int, stamp: float) -> str:
    from nldlab.assistant import build_context
    s = system_of(json.loads(spec_json))
    ranged = [p for p in s.params if p in s.param_ranges]
    return build_context(s, registry(), JOBS, ranged[:2])


def _analysis_facts(s: ODESystem) -> str:
    """The saved 'Analyse everything' results in a few lines: special points with their type and l1,
    codimension-2 points, and samples of the fold-of-cycles curve. Empty when there is no analysis."""
    from nldlab.figdata import analysis as figs
    from nldlab.project import Project
    proj = Project(RUNS, s.name)
    status = proj.analysis_status(s)
    if status == "none":
        return ""
    try:
        f = figs(proj.load_analysis())
    except Exception:  # noqa: BLE001
        return ""
    g = lambda v: "?" if v is None else f"{v:.4g}"  # noqa: E731
    lines = [f"\n\nSAVED ANALYSIS (computed by NLD-Lab's engine; {'up to date' if status == 'current' else 'OUT OF DATE'}; "
             f"current values {', '.join(f'{k} = {g(v)}' for k, v in s.params.items())})"]
    for p, d in (f.get("one_param") or {}).items():
        for sp in d["special"]:
            extra = "".join(f", {k} = {g(sp[k]) if not isinstance(sp[k], str) else sp[k]}" for k in ("type", "l1") if k in sp)
            lines.append(f"- {sp['kind']} at {p} = {g(sp['p'])}, state ({', '.join(g(v) for v in sp['x'])}){extra}")
        cyc = d.get("cycles") or []
        if cyc:
            st = [c["p"] for c in cyc if c["stable"]]
            un = [c["p"] for c in cyc if not c["stable"]]
            lines.append(f"- limit cycles in {p}: stable for {p} in [{g(min(st))}, {g(max(st))}]" if st else f"- limit cycles in {p}: none stable")
            if un:
                lines[-1] += f"; unstable for {p} in [{g(min(un))}, {g(max(un))}]"
    t = f.get("two_param")
    if t:
        for c in t.get("codim2", []):
            lines.append(f"- {c['kind']} point at {t['p1']} = {g(c['p1'])}, {t['p2']} = {g(c['p2'])}{' (approximate)' if c['approx'] else ''}")
        lpc = t.get("lpc")
        if lpc and lpc["p1"]:
            k = max(1, len(lpc["p1"]) // 6)
            pts = "; ".join(f"({g(a)}, {g(b)})" for a, b in list(zip(lpc["p1"], lpc["p2"]))[::k])
            lines.append(f"- fold of limit cycles (LPC) curve, ({t['p1']}, {t['p2']}) samples: {pts}")
    for k, v in (f.get("errors") or {}).items():
        lines.append(f"- part failed: {k}: {str(v)[:120]}")
    from nldlab import truth as T
    tr = T.load(RUNS, s.name, proj.load_analysis().get("fingerprint"))
    if tr:
        lines.append(f"\nGROUND TRUTH ({tr['tool']}; this is what models are scored against; NLD-Lab's engine above is checked against it)")
        for r in tr["points"]:
            v = r.get("value")
            val = "curve" if v is None and "curve" in r["kind"] else ("?" if v is None else
                                                                       (", ".join(g(x) for x in v) if isinstance(v, list) else g(v)))
            lines.append(f"- {r['kind']} ({r['where']}) = {val}{', ' + r['type'] if r.get('type') else ''}: {r['status']}")
    return "\n".join(lines) if len(lines) > 1 else ""


def page_facts(s: ODESystem, page: str) -> str:
    from nldlab import findings as F
    from nldlab.analysis.firstlook import look_key
    from nldlab.assistant.ailook import facts_text
    runs = [r for r in registry().runs() if r["system"] == s.name]
    stamp = max([0.0] + [p.stat().st_mtime for p in JOBS.glob("*/status.json")]) if JOBS.exists() else 0.0
    txt = _facts_cached(json.dumps(s.to_dict(), sort_keys=True), len(runs), stamp)
    lk = load_look(RUNS, look_key(s, _signs(s.name)))
    if lk and not lk.get("error"):
        txt += "\n\nFIRST LOOK (computed; exact unless marked)\n" + facts_text("", lk)
    txt += _analysis_facts(s)
    txt += _tools_facts(s)
    fl = F.load(RUNS, s.name)
    if fl:
        txt += "\n\nTHE USER'S OWN FINDINGS\n" + "\n".join(
            f"- [{f['id']}] {f['text'] or f['kind']} -> NLD-Lab check: {f['check'].get('status')} "
            f"({f['check'].get('detail', '')})" for f in fl)
    txt += f"\n\nCURRENT PAGE\n{PAGES.get(page, page)}"
    return txt


def _tools_installed() -> dict:
    import importlib.util

    from nldlab import auto07p
    try:
        auto = bool(auto07p.installed())
    except Exception:  # noqa: BLE001
        auto = False
    return {"auto07p": auto, "bifurcationkit": importlib.util.find_spec("juliacall") is not None}


def _unload_assistant_model() -> bool:
    """Frees the GPU memory held by the assistant's own Ollama model (it reloads by itself at the next
    question). Other Ollama models are left alone. True if the model was loaded and is now unloaded."""
    cfg = llm_settings()
    if cfg.get("backend", "ollama") != "ollama" or not cfg.get("model"):
        return False
    import urllib.request
    url = (cfg.get("url") or "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(url + "/api/ps", timeout=3) as r:
            loaded = [m.get("name") for m in json.loads(r.read()).get("models", [])]
        if cfg["model"] not in loaded:
            return False
        req = urllib.request.Request(url + "/api/generate", data=json.dumps({"model": cfg["model"], "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        return True
    except Exception:  # noqa: BLE001 - Ollama not running: nothing to free
        return False


def _action_ctx(s: ODESystem, suggestion: bool = True) -> dict:
    """What the cards need to know: jobs, installed tools, the range suggestion."""
    from nldlab.project import Project
    ctx = {"jobs": list_jobs(limit=30), "installed": _tools_installed(),
           "analysis": Project(RUNS, s.name).analysis_status(s)}
    if suggestion:
        try:
            sug = _range_suggestion(s)
        except Exception:  # noqa: BLE001
            sug = None
        ctx["suggestion"] = (sug or {}).get("ranges") or {}
    return ctx


def _tools_facts(s: ODESystem) -> str:
    inst = _tools_installed()
    running = [j for j in list_jobs(limit=30) if j.get("state") in ("running", "starting")]
    lines = ["\n\nTOOLS AND JOBS (for groundtruth / crosscheck / ranges / stop cards)",
             "- AUTO-07p: " + ("installed" if inst["auto07p"] else "NOT installed"),
             "- BifurcationKit: " + ("installed" if inst["bifurcationkit"] else "NOT installed")]
    try:
        sug = _range_suggestion(s)
    except Exception:  # noqa: BLE001
        sug = None
    lines.append("- range suggestion: " + (", ".join(f"{p} [{a:.4g}, {b:.4g}]" for p, (a, b) in sug["ranges"].items())
                                           if sug else "none"))
    lines.append("- running jobs: " + ("; ".join(f"{j['id']} ({j['kind']}, {j.get('step') or ''}, "
                                                  f"{round(100 * float(j.get('progress') or 0))}%)" for j in running)
                                       if running else "none"))
    return "\n".join(lines)


def _validated_actions(text: str, s: ODESystem) -> list[dict]:
    from nldlab.assistant import parse_actions, validate
    out = []
    ctx = None
    for p in parse_actions(text):
        try:
            if ctx is None and p.get("action") in ("groundtruth", "crosscheck", "ranges", "stop"):
                ctx = _action_ctx(s)
            a, extra = validate(p, s, registry(), ctx)
            item = {"kind": a.kind, "payload": a.payload if a.kind == "finding" else p, "errors": a.errors,
                    "notes": a.notes, "blocked": a.blocked, "done": None}
            if a.changes:
                item["changes"] = [dict(c, tex=T.name(c["name"])) for c in a.changes]
            if a.kind == "system" and extra is not None:
                item["equations_tex"] = T.equations(extra)
            out.append(item)
        except Exception as exc:  # noqa: BLE001
            out.append({"kind": p.get("action"), "payload": p, "errors": [str(exc)], "notes": [], "done": None})
    from nldlab.assistant.actions import dedupe
    return dedupe(out)


@app.get("/api/chat")
def chat_get():
    s = current_system()
    return _json({"messages": load_chat(s.name), "settings": {k: v for k, v in llm_settings().items() if k != "api_key"},
                  "error": LLM_STATE["error"]})


@app.post("/api/chat/clear")
def chat_clear():
    save_chat(current_system().name, [])
    return _json({"ok": True})


CHAT_STOP: set[str] = set()
CHECKING = "\u2063"        # invisible marker in the stream: a rejected card is being corrected


@app.post("/api/chat/stop")
def chat_stop(body: dict = Body(...)):
    """Stops the answer being streamed for the request id the page sent with its message."""
    if body.get("id"):
        CHAT_STOP.add(str(body["id"]))
    return _json({"ok": True})


@app.post("/api/chat")
def chat_send(body: dict = Body(...)):
    """Streams the assistant's reply as text; the finished message (with its action cards) is saved."""
    from nldlab.assistant import full_system_prompt, make_backend, strip_actions
    from nldlab.assistant.llm import LLMError
    s = current_system()
    text = (body.get("message") or "").strip()
    if not text:
        fail("empty message")
    page = body.get("page", "system")
    chat = load_chat(s.name)
    chat.append({"role": "user", "content": text, "at": time.strftime("%H:%M")})
    save_chat(s.name, chat)
    history = [{"role": m["role"], "content": m.get("raw", m["content"])} for m in chat[-16:]]
    cfg = {**llm_settings(), "api_key": SECRETS.get("api_key")}
    rid = str(body.get("id") or "")

    def gen():
        parts = []
        backend, system_prompt = None, ""
        try:
            backend = make_backend(cfg)
            system_prompt = full_system_prompt(page_facts(s, page))
            stream = backend.chat(history, system=system_prompt)
            for chunk in stream:
                if rid and rid in CHAT_STOP:
                    close = getattr(stream, "close", None)
                    if close:
                        close()
                    parts.append("\n\n*(stopped)*")
                    yield parts[-1]
                    break
                parts.append(chunk)
                yield chunk
            LLM_STATE["error"] = None
        except LLMError as exc:
            LLM_STATE["error"] = friendly_llm_error(str(exc))
            msg = "\n\n" + LLM_STATE["error"] if parts else LLM_STATE["error"]
            parts.append(msg)
            yield msg
        except Exception as exc:  # noqa: BLE001
            msg = f"\n\nSomething went wrong: {type(exc).__name__}: {exc}"
            parts.append(msg)
            yield msg
        raw = "".join(parts)
        actions = _validated_actions(raw, s)
        saved_raw = raw
        from nldlab.assistant.actions import correction_request
        if backend is not None and not LLM_STATE["error"] and not (rid and rid in CHAT_STOP)                 and correction_request(actions):
            yield CHECKING                     # the page shows "correcting the card" while the model rewrites it
            actions, saved_raw = _correct_once(backend, history, system_prompt, raw, actions, s)
        c = load_chat(s.name)
        c.append({"role": "assistant", "content": strip_actions(raw), "raw": saved_raw, "at": time.strftime("%H:%M"),
                  "actions": actions, "error": bool(LLM_STATE["error"])})
        save_chat(s.name, c)
    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _correct_once(backend, history, system_prompt, raw, actions, s):
    """Phase 4: if a card failed the check for a reason a rewrite can fix, the reasons go back to the model once;
    corrected cards that pass replace the failed ones. Nothing starts: the person still clicks. The model's
    history ('raw') keeps its first answer plus the corrected blocks."""
    from nldlab.assistant.actions import BLOCK, apply_corrections, correction_request
    req = correction_request(actions)
    if not req:
        return actions, raw
    try:
        reply = backend.complete(history + [{"role": "assistant", "content": raw}, {"role": "user", "content": req}],
                                 system=system_prompt)
        fixed = _validated_actions(reply, s)
        blocks = "\n".join(m.group(0) for m in BLOCK.finditer(reply))
        return apply_corrections(actions, fixed), raw + (f"\n\n(NLD-Lab's check: corrected card)\n{blocks}" if blocks else "")
    except Exception as exc:  # noqa: BLE001 - the first answer stays as it was
        return [dict(a, notes=list(a.get("notes") or []) + [f"automatic correction failed: {exc}"])
                if a.get("errors") else a for a in actions], raw


@app.post("/api/chat/action")
def chat_action(body: dict = Body(...)):
    """Run (or save) an action card from the chat, with the user's edits."""
    from nldlab import findings as F
    from nldlab.assistant import train_config, validate
    s = current_system()
    chat = load_chat(s.name)
    i, j = int(body["message"]), int(body["action"])
    try:
        item = chat[i]["actions"][j]
    except (IndexError, KeyError):
        fail("no such card", 404)
    payload = {**item["payload"], **(body.get("payload") or {})}
    kind = item["kind"]
    if kind == "train":
        a, _ = validate({**payload, "action": "train"}, s, registry())
        if not a.ok:
            fail("; ".join(a.errors))
        cfg = train_config(payload, s)
        if body.get("use_findings"):
            cfg["findings"] = [f for f in F.load(RUNS, s.name) if f.get("use_train")]
        done = "Started training: " + start_job("train", cfg, label=s.name).name
    elif kind == "analyse":
        from nldlab.assistant.actions import analyse_config
        a, _ = validate({**payload, "action": "analyse"}, s, registry())
        if not a.ok:
            fail("; ".join(a.errors))
        cfg = analyse_config(payload)
        if payload.get("use_findings", True):
            cfg["findings"] = [f for f in F.load(RUNS, s.name) if f.get("use_test")]
        done = "Started comparison: " + start_job("analyse", cfg, label=s.name).name
    elif kind == "finding":
        f = F.clean(payload)
        f["check"] = F.check(s, f, ranges=s.param_ranges)
        F.save(RUNS, s.name, [x for x in F.load(RUNS, s.name) if x["id"] != f["id"]] + [f])
        item["payload"] = f
        done = "Saved to your analysis."
    elif kind == "system":
        a, new = validate({**payload, "action": "system"}, s, registry())
        if new is None:
            fail("; ".join(a.errors) or "not a valid system")
        set_current(new)
        done = f"Now using {new.name}."
    elif kind in ("experiment", "kuptsov"):
        p = {**payload, "action": kind}
        a, _ = validate(p, s, registry(), _action_ctx(s, suggestion=False))
        if not a.ok:
            fail("; ".join(a.errors))
        freed = _unload_assistant_model()           # first, so the training finds the GPU memory free
        if kind == "experiment":
            cfg = {"system": s.to_dict(), "setting": p.get("setting", "quick"), "seeds": p.get("seeds", [0, 1, 2]),
                   "crosscheck": p.get("crosscheck", True)}
            job = start_job("experiment", cfg, label=s.name)
        else:
            from nldlab.assistant.actions import KUPTSOV_EPOCHS
            cfg = {"epochs": KUPTSOV_EPOCHS[p.get("setting", "quick")], "seeds": p.get("seeds", [0, 1, 2]),
                   "samples": p.get("samples", ["1", "2"])}
            job = start_job("kuptsov", cfg, label="vdp_bautin")
        done = (f"Started {'the experiments' if kind == 'experiment' else 'the Kuptsov reproduction'}: {job.name}. "
                f"Follow it in the Jobs list; the report appears when it finishes."
                + (" The assistant's model was unloaded from the GPU to make room; it reloads when you ask "
                   "something (asking during the run takes GPU memory from the training)." if freed else ""))
    elif kind in ("groundtruth", "crosscheck", "ranges", "stop"):
        # checked again now: jobs, tools and the system may have changed since the card was written
        p = {**{k: v for k, v in payload.items() if not k.startswith("_")}, "action": kind}
        a, _ = validate(p, s, registry(), _action_ctx(s, suggestion=kind == "ranges"))   # fills p["_update"], p["job"]
        if not a.ok:
            fail("; ".join(a.errors))
        if kind == "groundtruth":
            done = "Started the ground-truth analysis: " + start_job("system_analysis", {"system": s.to_dict()}, label=s.name).name
        elif kind == "crosscheck":
            tool = p["tool"]
            done = (f"Started the {'AUTO-07p' if tool == 'auto07p' else 'BifurcationKit'} check: "
                    + start_job("autocheck" if tool == "auto07p" else "crosscheck", {"system": s.to_dict()}, label=s.name).name)
        elif kind == "ranges":
            upd = p["_update"]
            set_current(_updated_system(s, {"params": upd["params"], "param_ranges": upd["param_ranges"],
                                            "region": upd["region"]}))
            done = f"Applied the {len(a.changes)} change{'s' if len(a.changes) > 1 else ''} shown above."
            item["changes"] = [dict(c, tex=T.name(c["name"])) for c in a.changes]
        else:
            job_stop(p["job"])
            done = f"Stopped {p['job']}."
    else:
        fail("unknown card")
    item["done"] = done
    save_chat(s.name, chat)
    return _json({"done": done})


def main():
    import uvicorn
    port = int(os.environ.get("NLDLAB_PORT", "8600"))
    if os.environ.get("NLDLAB_OPEN", "1") == "1":
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
