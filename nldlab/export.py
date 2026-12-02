"""Export analysis results, datasets and trained models as files: figures, CSV tables and zip bundles."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FIGURE_FORMATS = {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}


def figure_bytes(fig, fmt: str = "png", dpi: int = 200) -> bytes:
    """A matplotlib figure as PNG, PDF or SVG bytes (PDF and SVG are vector, for papers)."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def _num(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, complex):
        return [v.real, v.imag]
    return v


def to_jsonable(obj):
    """Recursively convert numpy and complex values so json.dumps works."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, (complex, np.complexfloating)):
        return [float(obj.real), float(obj.imag)]
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return _num(obj)


# ---------------------------------------------------------------- tables
def diagram_tables(d, states: list[str]) -> dict[str, pd.DataFrame]:
    """One-parameter diagram as tables: every continuation point, and the special points."""
    rows = []
    for bi, b in enumerate(d.branches):
        ev = np.asarray(b.eigenvalues)
        for i in range(len(b.p)):
            row = {"branch": bi, d.param: float(b.p[i])}
            row.update({s: float(v) for s, v in zip(states, b.x[i])})
            row["stable"] = bool(b.stable[i])
            row["max_real_eigenvalue"] = float(np.max(ev[i].real)) if ev.ndim == 2 else np.nan
            for k in range(ev.shape[1] if ev.ndim == 2 else 0):
                row[f"eig{k}_re"] = float(ev[i, k].real)
                row[f"eig{k}_im"] = float(ev[i, k].imag)
            rows.append(row)
    special = []
    for sp in d.special:
        r = {"type": sp.kind, d.param: float(sp.p), **{s: float(v) for s, v in zip(states, sp.x)}}
        for k, v in sp.data.items():
            if isinstance(v, (int, float, str, bool, np.floating)):
                r["criticality" if k == "type" else k] = _num(v)
        special.append(r)
    return {"branches": pd.DataFrame(rows), "special_points": pd.DataFrame(special)}


def cycles_table(cycles, param: str, states: list[str]) -> pd.DataFrame:
    rows = []
    for v, c in cycles or []:
        r = {param: v, "radius": c.r, "period": c.period, "multiplier": c.multiplier, "stable": c.stable}
        r.update({f"{s}_min": float(a) for s, a in zip(states, c.x_min)})
        r.update({f"{s}_max": float(a) for s, a in zip(states, c.x_max)})
        rows.append(r)
    return pd.DataFrame(rows)


def two_param_tables(res, lpc: dict | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    for kind, name in (("H", "hopf_curve"), ("LP", "fold_curve"), ("BP", "branch_point_curve")):
        c = res.curve(kind)
        if len(c["p1"]):
            df = pd.DataFrame({res.p1: c["p1"], res.p2: c["p2"]})
            if "l1" in c:
                df["l1"] = c["l1"]
            out[name] = df
    out["codim2_points"] = pd.DataFrame([{"type": c.kind, res.p1: c.p1, res.p2: c.p2, "approximate": c.approx,
                                          **{("detail_" + k if k == "type" else k): _num(v)
                                             for k, v in c.data.items() if np.isscalar(v)}}
                                         for c in res.codim2])
    if lpc:
        cols = {k: np.asarray(v) for k, v in lpc.items() if np.ndim(v) == 1}
        n = max((len(v) for v in cols.values()), default=0)
        out["fold_of_cycles_curve"] = pd.DataFrame({k: v for k, v in cols.items() if len(v) == n})
    return out


def basins_tables(bm) -> dict[str, pd.DataFrame]:
    ny, nx = bm.labels.shape
    x0, x1, y0, y1 = bm.extent
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    if ny == 1:      # one-state system: the phase line
        grid = pd.DataFrame({bm.axes[0]: xs, "label": bm.labels.ravel()})
    else:
        grid = pd.DataFrame({bm.axes[0]: X.ravel(), bm.axes[1]: Y.ravel(), "label": bm.labels.ravel()})
    att = pd.DataFrame([{"label": i, **{f"x{k}": float(v) for k, v in enumerate(a.x)}, "kind": a.kind}
                        for i, a in enumerate(bm.attractors)])
    frac = pd.DataFrame([{"attractor": k, "fraction": v} for k, v in bm.fractions().items()])
    return {"basin_grid": grid, "attractors": att, "fractions": frac}


# ---------------------------------------------------------------- bundles
def zip_bundle(files: dict[str, bytes | str | pd.DataFrame | dict]) -> bytes:
    """Zip a mapping of name -> content. DataFrames become CSV, dicts become JSON."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            if isinstance(content, pd.DataFrame):
                z.writestr(name if name.endswith(".csv") else f"{name}.csv", content.to_csv(index=False))
            elif isinstance(content, dict):
                z.writestr(name if name.endswith(".json") else f"{name}.json",
                           json.dumps(to_jsonable(content), indent=1))
            else:
                z.writestr(name, content)
    return buf.getvalue()


def zip_folder(folder: Path, prefix: str | None = None) -> bytes:
    folder = Path(folder)
    prefix = prefix or folder.name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f"{prefix}/{f.relative_to(folder).as_posix()}")
    return buf.getvalue()


def dataset_csv(ds, max_rows: int = 3_000_000) -> bytes:
    """Trajectory chunks as one long CSV: chunk, step, t, varied parameters, states."""
    N, L1, n = ds.U.shape
    if N * L1 > max_rows:
        raise ValueError(f"{N * L1:,} rows is too many for CSV; download the .npz bundle instead")
    chunk = np.repeat(np.arange(N), L1)
    step = np.tile(np.arange(L1), N)
    cols = {"chunk": chunk, "step": step, "t": step * ds.dt}
    for j, p in enumerate(ds.vary):
        cols[p] = np.repeat(ds.P[:, j], L1)
    U = ds.U.reshape(-1, n)
    for k, s in enumerate(ds.states):
        cols[s] = U[:, k]
    return pd.DataFrame(cols).to_csv(index=False, float_format="%.9g").encode()


DATASET_README = """NLD-Lab dataset {name}

Trajectory chunks of the system {system}, step dt = {dt}.
U: array (chunks, steps + 1, states) with states {states}
P: array (chunks, varied parameters) with parameters {vary}
Fixed parameters: {fixed}

Load in Python:
    import numpy as np
    d = np.load("{npz}")
    U, P = d["U"], d["P"]
or with NLD-Lab:
    from nldlab.data import TrajectoryDataset
    ds = TrajectoryDataset.load("{npz}")
"""


def dataset_bundle(ds_path: Path, ds=None) -> bytes:
    """Zip of the dataset's .npz and .json, with a README explaining the arrays."""
    ds_path = Path(ds_path)
    npz, meta = ds_path.with_suffix(".npz"), ds_path.with_suffix(".json")
    files = {npz.name: npz.read_bytes()}
    if meta.exists():
        files[meta.name] = meta.read_bytes()
    if ds is not None:
        files["README.txt"] = DATASET_README.format(
            name=npz.stem, system=ds.system, dt=ds.dt, states=ds.states, vary=ds.vary, fixed=ds.fixed_params,
            npz=npz.name)
    return zip_bundle(files)


MODEL_README = """NLD-Lab model run {rid}: {kind} ({tag})

Trained on {system} with varied parameters {vary}, step dt = {dt}.
{n_params} weights, trained in {secs:.0f} s on {device}.

Files
  model.pt       the trained model (PyTorch)
  history.json   learning curves
  run.json       architecture, training settings, metrics and the system definition
{extra}
Load in Python (with NLD-Lab installed):
    from nldlab.models import load_model
    model = load_model("model.pt")
    # one step: model.step(x, p) with x of shape (batch, {n_state}) and p of shape (batch, {n_vary})
"""


def model_bundle(reg, run_id: int, sindy_equations: list[str] | None = None) -> bytes:
    """Zip with the model file, its learning curves, all metadata and a README."""
    r = reg.run(run_id)
    system = reg.system_for_run(run_id)
    info = reg.dataset_info(r["dataset_id"])
    files = {"model.pt": reg.resolve(r["model_path"]).read_bytes()}
    hist = reg.resolve(r["history_path"])
    if hist.exists():
        files["history.json"] = hist.read_bytes()
    files["run.json"] = {**r, "system_definition": system.to_dict(), "dataset": info}
    extra = ""
    if sindy_equations:
        files["equations.txt"] = "\n".join(sindy_equations) + "\n"
        extra = "  equations.txt  the equations SINDy discovered\n"
    files["README.txt"] = MODEL_README.format(
        rid=run_id, kind=r["kind"], tag=r["tag"], system=system.name, vary=info.get("vary"), dt=info.get("dt"),
        n_params=r["n_params"], secs=r["train_seconds"] or 0, device=r["device"], extra=extra,
        n_state=system.n, n_vary=len(info.get("vary") or []))
    return zip_bundle(files)


def models_bundle(reg, run_ids, sindy_equations: dict[int, list[str]] | None = None) -> bytes:
    """Several models in one zip, one folder each, plus a summary table."""
    buf = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rid in run_ids:
            r = reg.run(rid)
            folder = f"run{rid:05d}_{r['kind']}"
            inner = zipfile.ZipFile(io.BytesIO(model_bundle(reg, rid, (sindy_equations or {}).get(rid))))
            for name in inner.namelist():
                z.writestr(f"{folder}/{name}", inner.read(name))
            rows.append({"run": rid, "tag": r["tag"], "kind": r["kind"], "weights": r["n_params"], "seed": r["seed"],
                         **{k: v for k, v in r["metrics"].items() if np.isscalar(v)}})
        z.writestr("summary.csv", pd.DataFrame(rows).to_csv(index=False))
    return buf.getvalue()
