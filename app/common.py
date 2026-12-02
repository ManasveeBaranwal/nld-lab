"""Shared state and helpers for the NLD-Lab interface."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("NLDLAB_RUNS", ROOT / "runs"))
SYSTEMS_DIR = RUNS / "systems"
JOBS_DIR = RUNS / "jobs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nldlab import ODESystem, get_system, list_systems  # noqa: E402,F401  (re-exported for the pages)
from nldlab.jobs import read_status  # noqa: E402
from nldlab.registry import Registry  # noqa: E402

__all__ = ["ODESystem", "get_system", "list_systems", "Registry", "read_status"]


# ------------------------------------------------------------------ the system
def saved_systems() -> dict[str, dict]:
    out = {}
    if SYSTEMS_DIR.exists():
        for p in sorted(SYSTEMS_DIR.glob("*.json")):
            try:
                out[p.stem] = json.loads(p.read_text())
            except json.JSONDecodeError:
                pass
    return out


def save_system(system: ODESystem) -> Path:
    from nldlab.project import Project
    SYSTEMS_DIR.mkdir(parents=True, exist_ok=True)
    path = SYSTEMS_DIR / f"{system.name}.json"
    path.write_text(json.dumps(system.to_dict(), indent=1))
    Project(RUNS, system.name).save_system(system)
    return path


def known_systems() -> dict[str, object]:
    """Every system with something saved: saved definitions, analysed projects, and systems with trained models.
    Values are specs for set_system (a library name or a definition)."""
    from nldlab.project import list_projects
    out: dict[str, object] = {}
    for name, spec in saved_systems().items():
        out[name] = spec
    for name in list_projects(RUNS):
        if name not in out:
            f = RUNS / "projects" / name / "system.json"
            out[name] = name if name in list_systems() else (json.loads(f.read_text()) if f.exists() else name)
    try:
        for r in registry().runs():
            if r["system"] not in out:
                out[r["system"]] = r["system"] if r["system"] in list_systems() else registry().system_for_run(r["id"]).to_dict()
    except Exception:  # noqa: BLE001
        pass
    return out


@st.cache_resource(show_spinner=False)
def _system_from_json(spec_json: str) -> ODESystem:
    spec = json.loads(spec_json)
    if isinstance(spec, str):
        return get_system(spec)
    return ODESystem.from_dict(spec)


def set_system(spec) -> None:
    """spec: a library name or an ODESystem.to_dict()."""
    st.session_state["system_spec"] = spec


def current_spec():
    return st.session_state.get("system_spec", "vdp_bautin")


def spec_json() -> str:
    return json.dumps(current_spec(), sort_keys=True)


def current_system() -> ODESystem:
    return _system_from_json(spec_json())


STEPS = {
    "system": ("views/system.py", "System", 1),
    "analyse": ("views/analysis.py", "Analyse", 2),
    "train": ("views/train.py", "Train", 3),
    "compare": ("views/results.py", "Compare", 4),
    "share": ("views/share.py", "Share", 5),
    "projects": ("views/projects.py", "Projects", None),
    "library": ("views/library.py", "Library", None),
}


def frame(page: str, title: str, desc: str, needs: str, produces: str, nxt: str):
    """The common page layout: header, needs / produces / next, work area, and the assistant on the right.

    Returns (main column, system). Put the page's content inside ``with main:``.
    """
    import panel
    import summaries

    s = current_system()
    spec = spec_json()
    reg = registry()
    summ = summaries.summary(page, s, spec, RUNS, reg, JOBS_DIR)
    if st.session_state.get("show_assistant", True):
        main, side = st.columns([2.7, 1], gap="large")
        with side:
            panel.assistant_column(page, title.format(name=s.name), s, spec, summ)
    else:
        main = st.container()
    _, name, n = STEPS[page]
    with main:
        st.caption(f"STEP {n} OF 5 · {name.upper()}" + (" (OPTIONAL)" if page == "share" else "") if n else name.upper())
        st.header(title.format(name=s.name), anchor=False)
        st.markdown(desc)
        cols = st.columns(3)
        for c, (label, text) in zip(cols, (("NEEDS", needs), ("PRODUCES", produces), ("NEXT", nxt))):
            with c.container(border=True):
                st.caption(label)
                st.markdown(text)
    return main, s


def system_header() -> ODESystem:
    s = current_system()
    st.caption(f"System: **{s.name}** · " + " · ".join(f"`{e}`" for e in s.equations_text()))
    return s


# ---------------------------------------------------------------------- jobs
def registry() -> Registry:
    return Registry(RUNS)


def start_job(kind: str, cfg: dict, label: str = "", env: dict | None = None) -> Path:
    """Start a training or analysis job in its own process; returns its folder."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job = JOBS_DIR / f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}{('_' + label) if label else ''}"
    job.mkdir(parents=True, exist_ok=True)
    cfg_path = job / "request.json"
    cfg_path.write_text(json.dumps(cfg, indent=1, default=str))
    log = open(job / "log.txt", "w")
    extra = env or {}                 # e.g. an API key: passed to the process, never written to disk
    env = dict(os.environ)
    env.update(extra)
    env["PYTHONUNBUFFERED"] = "1"
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen([sys.executable, "-u", "-m", "nldlab.cli", kind, str(cfg_path), "--job", str(job),
                      "--root", str(RUNS)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, **kwargs)
    return job


def list_jobs(kind: str | None = None) -> list[tuple[Path, dict]]:
    if not JOBS_DIR.exists():
        return []
    out = []
    for d in sorted(JOBS_DIR.iterdir(), reverse=True):
        if d.is_dir() and (kind is None or d.name.startswith(kind)):
            out.append((d, read_status(d) or {"state": "starting", "progress": 0.0, "step": "starting"}))
    return out


def tail(path: Path, n: int = 25) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(l for l in lines[-n:] if "warnings.warn" not in l)


def job_card(job: Path, status: dict, show_log: bool = True) -> None:
    state = status.get("state", "?")
    icon = {"running": "⏳", "done": "✅", "failed": "❌"}.get(state, "•")
    st.markdown(f"{icon} **{job.name}** · {state} · {status.get('step', '')}")
    st.progress(min(max(float(status.get("progress", 0.0)), 0.0), 1.0))
    if status.get("error"):
        st.error(status["error"])
    if show_log:
        with st.expander("log", expanded=(state == "running")):
            st.code(tail(job / "log.txt") or "(no output yet)", language=None)


def jobs_panel(kind: str, limit: int = 4) -> None:
    """Live view of recent jobs, refreshed every few seconds while any is running."""
    @st.fragment(run_every="4s")
    def _panel():
        jobs = list_jobs(kind)[:limit]
        if not jobs:
            st.caption("No jobs yet.")
        for job, status in jobs:
            job_card(job, status)
    _panel()


def show_and_download(name: str, fig, tables: dict | None = None, settings: dict | None = None, key: str = "") -> None:
    """Show a figure, with buttons to download it (PNG, PDF, SVG), its data (CSV) and everything (zip)."""
    import matplotlib.pyplot as plt

    from nldlab.export import figure_bytes, zip_bundle

    png = figure_bytes(fig, "png")
    plt.close(fig)          # the figure can still be saved after closing
    st.image(png)
    tables = {k: v for k, v in (tables or {}).items() if v is not None and len(v)}
    system = current_system()
    meta = {"system": system.to_dict(), "settings": settings or {}}
    c = st.columns(5)
    c[0].download_button("Figure PNG", png, f"{name}.png", "image/png", on_click="ignore", key=f"{key}{name}_png")
    c[1].download_button("Figure PDF", lambda: figure_bytes(fig, "pdf"), f"{name}.pdf", "application/pdf",
                         on_click="ignore", key=f"{key}{name}_pdf")
    c[2].download_button("Figure SVG", lambda: figure_bytes(fig, "svg"), f"{name}.svg", "image/svg+xml",
                         on_click="ignore", key=f"{key}{name}_svg")
    if len(tables) == 1:
        (tname, df), = tables.items()
        c[3].download_button("Data CSV", df.to_csv(index=False), f"{name}_{tname}.csv", "text/csv",
                             on_click="ignore", key=f"{key}{name}_csv")
    elif tables:
        c[3].download_button("Data CSV (zip)", lambda: zip_bundle(tables), f"{name}_data.zip", "application/zip",
                             on_click="ignore", key=f"{key}{name}_csv")
    c[4].download_button(
        "Everything (zip)",
        lambda: zip_bundle({f"{name}.png": png, f"{name}.pdf": figure_bytes(fig, "pdf"),
                            f"{name}.svg": figure_bytes(fig, "svg"), **tables, "analysis_settings.json": meta}),
        f"{name}.zip", "application/zip", on_click="ignore", key=f"{key}{name}_zip", type="primary")
