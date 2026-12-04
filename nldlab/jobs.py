"""Long-running jobs (training, analysis) described by a JSON config.

The interface starts these as separate processes (``python -m nldlab.cli``)
so the page stays responsive; each job writes ``status.json`` and ``log.txt``
into its own folder under ``runs/jobs/``.

Train config::

    {"system": "vdp_bautin" | {ODESystem.to_dict()}, "vary": ["lam", "mu"],
     "data": {"n_chunks": 100000, "chunk_len": 10, "dt": 0.01, "sampling": "uniform"},
     "models": [{"name": "euler_map", "kind": "euler_map", "arch": {"n_hidden": 100},
                 "train": {"epochs": 300}}, ...],
     "seeds": [0], "tag": "my-experiment"}

Analyse config::

    {"run_ids": [1, 2, 3], "slices": 9, "lpc": true, "prob": false, "quick": false}
"""
from __future__ import annotations

import datetime as _dt
import json
import time
import traceback
from pathlib import Path

import numpy as np

from .systems import ODESystem, get_system

DEFAULT_TRAIN = {"epochs": 300, "batch_size": 1000}


def system_from_spec(spec) -> ODESystem:
    if isinstance(spec, str):
        return get_system(spec)
    return ODESystem.from_dict(spec)


class Status:
    """Writes a job's progress to status.json (read by the interface)."""

    def __init__(self, job_dir, kind: str):
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "status.json"
        self.data = {"kind": kind, "state": "running", "progress": 0.0, "step": "starting",
                     "started": _dt.datetime.now().isoformat(timespec="seconds"), "results": {}}
        self.write()

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str))
        tmp.replace(self.path)

    def update(self, step: str | None = None, progress: float | None = None, **results):
        if step is not None:
            self.data["step"] = step
            print(f"[{_dt.datetime.now():%H:%M:%S}] {step}", flush=True)
        if progress is not None:
            self.data["progress"] = float(progress)
        self.data["results"].update(results)
        self.write()

    def finish(self, ok: bool = True, error: str | None = None):
        self.data["state"] = "done" if ok else "failed"
        self.data["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        if ok:
            self.data["progress"] = 1.0
        if error:
            self.data["error"] = error
        self.write()


class SubStatus(Status):
    """A step of a long study (experiments, Kuptsov): writes its own status.json and moves the study's job
    (parent) from span[0] to span[1], so the Jobs list shows live progress of the whole study."""

    def __init__(self, job_dir, kind: str, parent: Status | None = None, span=(0.0, 1.0), label: str = ""):
        self.parent, self.span, self.label = parent, span, label
        super().__init__(job_dir, kind)

    def write(self):
        super().write()
        if self.parent is not None and self.data.get("state") == "running":
            d, a, b = self.data, *self.span
            self.parent.data["step"] = f"{self.label}: {d['step']}" if self.label else d["step"]
            self.parent.data["progress"] = a + (b - a) * float(d.get("progress") or 0.0)
            if d.get("live"):            # the training's live line (model, epoch, loss) for the Jobs list
                self.parent.data["live"] = d["live"]
            else:
                self.parent.data.pop("live", None)
            self.parent.write()


def study_step(parent: Status | None, step: str, progress: float) -> None:
    """Moves a study's job to a new step without printing it twice (the study logs it itself)."""
    if parent is not None:
        parent.data.update(step=step, progress=float(progress))
        parent.write()


def read_status(job_dir) -> dict | None:
    p = Path(job_dir) / "status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


# --------------------------------------------------------------------- training
def run_train(cfg: dict, root="runs", status: Status | None = None) -> dict:
    from .data.generate import generate_dataset
    from .models import build_model
    from .registry import Registry
    from .training import TrainConfig, evaluate, make_anchors, train

    st = status or Status(Path(root) / "jobs" / f"train_{int(time.time())}", "train")
    system = system_from_spec(cfg["system"])
    vary = list(cfg["vary"])
    data = {"n_chunks": 100_000, "chunk_len": 10, "dt": 0.01, "sampling": "uniform", **cfg.get("data", {})}
    models = cfg["models"]
    seeds = cfg.get("seeds", [0])
    tag = cfg.get("tag") or f"{system.name}-{_dt.datetime.now():%Y%m%d-%H%M}"
    reg = Registry(root)

    split = {"train": 0.8, "val": 0.2, "test": 0.0, **(cfg.get("split") or {})}
    tot_ = sum(split.values()) or 1.0
    split = {k: v / tot_ for k, v in split.items()}
    findings = [f for f in (cfg.get("findings") or []) if f.get("use_train")]
    f_weight = float(cfg.get("findings_weight", 1.0))

    st.update("generating training data", 0.01)
    ds = generate_dataset(system, vary, **data)
    fpts = None
    if findings:
        from .findings import clean, training_points
        fixed = {k: v for k, v in system.params.items() if k not in vary}
        fpts = training_points(system, [clean(f) for f in findings], vary, fixed)
        if len(fpts["cyc_x"]):            # extra chunks started on the user's cycles
            ds = _add_cycle_chunks(system, ds, fpts, f_weight)
    ds_id = reg.add_dataset(ds)
    st.update(f"data ready: {ds.n_chunks} chunks ({ds.meta['dropped']} dropped)", 0.05, dataset_id=ds_id)
    # a test part that training never sees (whole chunks), then validation inside the rest
    if split["test"] > 0:
        trainval, test = ds.split(split["test"], 12345)
    else:
        trainval, test = ds, None
    val_inner = split["val"] / max(split["train"] + split["val"], 1e-9)

    fine = fine_id = None
    if any(m["kind"] == "sindy" for m in models):
        fine_dt = cfg.get("sindy_dt", min(data["dt"], 0.001))
        fine = generate_dataset(system, vary, **{**data, "n_chunks": min(data["n_chunks"], 20_000), "dt": fine_dt})
        fine_id = reg.add_dataset(fine)
    anchors = None
    if any(any(m.get("train", {}).get(k) for k in ("w_eq", "w_jac", "w_far")) for m in models):
        st.update("computing equilibria and Jacobians for BifNet", 0.07)
        anchors = make_anchors(system, trainval, discrete=True)
        if fpts is not None and len(fpts["eq_x"]):
            anchors = _add_finding_anchors(system, anchors, fpts, trainval, f_weight)
            st.update(f"added {len(fpts['eq_x'])} equilibria from your analysis", 0.075)

    total = len(models) * len(seeds)
    done, run_ids = 0, []
    for seed in seeds:
        for spec in models:
            name, kind = spec["name"], spec["kind"]
            st.data["live"] = {"model": name, "seed": seed, "index": done + 1, "total": total}
            st.update(f"training {name} (seed {seed}), {done + 1}/{total}", 0.08 + 0.9 * done / total)
            if kind == "sindy":
                arch = dict(spec.get("arch", {}))
                if "degree" not in arch:   # default: the degree of the equations, when they are polynomial
                    from .assistant.recommend import system_features
                    F = system_features(system, vary, ds.dt)
                    arch["degree"] = int(F.degree) if F.polynomial and F.degree and F.degree <= 6 else 3
                model = build_model("sindy", system.n, len(vary), fine.dt, state_names=system.states,
                                    param_names=vary, **arch)
                res = train(model, fine, TrainConfig(seed=seed))
                res.model.set_step(ds.dt, substeps=max(1, int(round(ds.dt / fine.dt))))
                data_id = fine_id
            else:
                model = build_model(kind, system.n, len(vary), ds.dt, seed=seed, **spec.get("arch", {}))
                tcfg = TrainConfig(**{**DEFAULT_TRAIN, **spec.get("train", {}), "seed": seed, "val_frac": val_inner})
                tcfg.rollout = max(1, min(tcfg.rollout, ds.U.shape[1] - 1))
                last = [0.0]
                label = f"training {name} (seed {seed}), {done + 1}/{total}"

                def on_epoch(epoch, epochs, val, _label=label, _done=done, _last=last, _name=name, _seed=seed):
                    if time.time() - _last[0] < 2 and epoch < epochs:
                        return
                    _last[0] = time.time()
                    frac = (_done + epoch / max(epochs, 1)) / total
                    st.data["live"] = {"model": _name, "seed": _seed, "epoch": epoch, "epochs": epochs,
                                       "val": float(val), "index": _done + 1, "total": total}
                    st.update(_label, 0.08 + 0.9 * frac)

                res = train(model, trainval, tcfg, anchors=anchors, log_every=max(tcfg.epochs // 10, 1),
                            on_epoch=on_epoch)
                data_id = ds_id
            _, val = trainval.split(val_inner, seed)
            k_long = min(10, val.U.shape[1] - 1)
            metrics = {"val_1step": evaluate(res.model, val, 1), f"val_{k_long}step": evaluate(res.model, val, k_long)}
            metrics["val_10step"] = metrics[f"val_{k_long}step"]  # column shown in the interface
            if test is not None and test.n_chunks:
                metrics["test_1step"] = evaluate(res.model, test, 1)
                metrics["test_10step"] = evaluate(res.model, test, k_long)
            metrics["split"] = split
            if getattr(res.model, "fitted_with", None):
                metrics["fitted_with"] = res.model.fitted_with      # which SINDy library did the fit
            if kind == "neural_ode":
                metrics["solver"] = "torchdiffeq " + res.model.hparams.get("solver", "rk4")
            if findings:
                metrics["findings_used"] = len(findings)
            rid = reg.add_run(res, system.name, data_id, metrics, tag=f"{tag}:{name}")
            run_ids.append(rid)
            done += 1
            print(f"   {res.summary()} | {k_long}-step val {metrics['val_10step']:.3e} -> run {rid}", flush=True)
            st.update(None, 0.08 + 0.9 * done / total, run_ids=run_ids, tag=tag)
    st.update(f"finished: {len(run_ids)} models trained", 1.0, run_ids=run_ids, tag=tag)
    return {"run_ids": run_ids, "dataset_id": ds_id, "tag": tag}


def _add_cycle_chunks(system, ds, fpts, weight):
    """Chunks that start on (near) the user's limit cycles: about weight x 5% of the data."""
    from .data.generate import TrajectoryDataset, integrate_chunks
    rng = np.random.default_rng(7)
    n_extra = max(20, int(round(weight * 0.05 * ds.n_chunks)))
    k = len(fpts["cyc_x"])
    idx = rng.integers(0, k, n_extra)
    X0 = fpts["cyc_x"][idx] * (1 + 0.01 * rng.normal(size=(n_extra, system.n)))
    Pv = fpts["cyc_p"][idx] if fpts["cyc_p"].size else np.zeros((n_extra, 0))
    full = np.tile(system.param_vector({**system.params, **ds.fixed_params}), (n_extra, 1))
    names = list(system.params)
    for j, v in enumerate(ds.vary):
        full[:, names.index(v)] = Pv[:, j]
    # a transient along the cycle so the chunks cover all of it
    U = integrate_chunks(system, X0, full, ds.dt, ds.U.shape[1] - 1,
                         transient=float(rng.uniform(0, 20)))
    ok = np.all(np.isfinite(U), axis=(1, 2))
    meta = dict(ds.meta)
    meta["finding_chunks"] = int(ok.sum())
    return TrajectoryDataset(ds.system, ds.states, ds.vary, ds.fixed_params, ds.dt,
                             np.concatenate([ds.U, U[ok]]), np.concatenate([ds.P, Pv[ok]]), ds.sampling, meta)


def _add_finding_anchors(system, anchors, fpts, dataset, weight):
    """The user's equilibria as extra equilibrium/Jacobian targets, repeated to about weight x 10% of them."""
    from scipy.linalg import expm

    from .training.anchors import Anchors, _param_vectors
    xs, ps = fpts["eq_x"], fpts["eq_p"].reshape(len(fpts["eq_x"]), -1)
    full = _param_vectors(system, dataset, ps)
    Js = np.array([(expm(dataset.dt * system.jac(x, pf)) - np.eye(system.n)) / dataset.dt for x, pf in zip(xs, full)])
    rep = max(1, int(round(weight * 0.1 * max(len(anchors.x_eq), 1) / len(xs))))
    return Anchors(np.concatenate([anchors.x_eq, np.repeat(xs, rep, 0)]),
                   np.concatenate([anchors.p_eq, np.repeat(ps, rep, 0)]),
                   np.concatenate([anchors.J_target, np.repeat(Js, rep, 0)]),
                   anchors.x_far, anchors.p_far, anchors.g_far)


# --------------------------------------------------------------------- analysis
def _identical_runs(root, rows: dict, run_ids: list) -> dict:
    """Runs whose model file is byte-for-byte the same as an earlier run in the list (training again with the
    same seed, data and settings gives an exact copy). {duplicate id: first id}."""
    import hashlib
    first, same = {}, {}
    for rid in run_ids:
        f = Path(root) / str(rows[rid].get("model_path") or "")
        if not f.is_file():
            continue
        h = (rows[rid]["kind"], hashlib.sha256(f.read_bytes()).hexdigest())
        if h in first:
            same[rid] = first[h]
        else:
            first[h] = rid
    return same


def _copy_identical(res: dict, same: dict, label: dict) -> None:
    """Give each identical copy the scores of the model it copies (they are the same model)."""
    import copy
    models = res.get("models") or {}
    for dup, f in same.items():
        if label[f] in models:
            models[label[dup]] = copy.deepcopy(models[label[f]])
            models[label[dup]].setdefault("metrics", {})["identical_to"] = label[f]
    order = [label[r] for r in label if label[r] in models]       # keep the user's order
    res["models"] = {k: models[k] for k in order} | {k: v for k, v in models.items() if k not in order}


def run_analyse(cfg: dict, root="runs", status: Status | None = None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    from .compare import plot_scorecard_grid, save_scorecard, scorecard, scorecard_table
    from .compare.plots import plot_scorecard_1d
    from .compare.scorecard import scorecard_1d, scorecard_1d_table
    from .registry import Registry

    st = status or Status(Path(root) / "jobs" / f"analyse_{int(time.time())}", "analyse")
    reg = Registry(root)
    run_ids = list(cfg["run_ids"])
    rows = {r["id"]: r for r in reg.runs() if r["id"] in run_ids}
    if not rows:
        raise ValueError(f"No runs with ids {run_ids}")
    first = rows[run_ids[0]]
    system = reg.system_for_run(first["id"])
    vary = reg.dataset_info(first["dataset_id"])["vary"]
    label = {rid: f"{rid}:{rows[rid]['tag'].split(':')[-1]}" for rid in run_ids}
    same = _identical_runs(root, rows, run_ids)        # {duplicate run: first run with the same model file}
    from .compare.learned import RunRef
    sys_dict = system.to_dict()
    refs = {label[rid]: RunRef(str(root), rid, sys_dict, list(vary), label[rid]) for rid in run_ids if rid not in same}
    # models are scored in parallel processes (each loads its own model); several CPU cores, at most 8 at once
    import os as _os
    workers = int(cfg.get("workers") or min(8, max(1, (_os.cpu_count() or 2) // 2 - 1)))
    learned_cache: dict = {}

    def loaded():
        if not learned_cache:
            learned_cache.update({k: r.load() for k, r in refs.items()})
        return learned_cache
    if same:
        st.update(f"{len(same)} model(s) are identical copies (same seed and data): each is scored once", 0.04)
    out = Path(cfg.get("out") or st.dir)
    out.mkdir(parents=True, exist_ok=True)
    st.update(f"analysing {len(refs)} model(s) of {system.name}", 0.05)
    center = np.zeros(system.n) if cfg.get("center_origin", True) else None

    if len(vary) == 1:
        res = scorecard_1d(system, loaded(), vary[0], system.param_ranges[vary[0]], verbose=True)
        _copy_identical(res, same, label)
        table = scorecard_1d_table(res)
        fig = plot_scorecard_1d(res)
        from .figdata import diagram as _diagram_json
        res["diagrams"] = {}
        for k, d in (res.pop("_diagrams", None) or {}).items():
            try:
                res["diagrams"][k] = _diagram_json(d)
            except Exception:  # noqa: BLE001 - the figure data is a convenience, never a reason to fail
                pass
    else:
        p1, p2 = vary[:2]
        p1_range, p2_range = system.param_ranges[p1], system.param_ranges[p2]
        n2 = cfg.get("slices", 5 if cfg.get("quick") else 9)
        w2 = p2_range[1] - p2_range[0]
        p2_values = np.linspace(p2_range[0] + 0.0117 * w2, p2_range[1] - 0.0167 * w2, n2)
        lpc_values = None
        if cfg.get("lpc", True) and system.n == 2:
            lpc_values = cfg.get("lpc_values") or np.linspace(p2_range[1] - 0.03 * w2, p2_range[0] + 0.03 * w2,
                                                               8 if cfg.get("quick") else 12)
        probability = None
        if cfg.get("prob"):
            k = 12 if cfg.get("quick") else 25
            probability = dict(p1_values=np.linspace(*p1_range, k), p2_values=np.linspace(*p2_range, k),
                               n_samples=100 if cfg.get("quick") else 300, t_end=30.0)
        from . import truth as T
        from .project import fingerprint as _fp
        tr = T.load(root, system.name, _fp(system))   # only a truth made for these equations and ranges
        def on_done(name, k, n):
            st.update(f"scored {name} ({k} of {n} models)", 0.05 + 0.85 * k / n)

        res = scorecard(system, refs, p1, p2, p2_values, p1_range, lpc_values, center=center,
                        probability=probability, truth_override=tr, workers=workers, on_done=on_done)
        if probability:
            res["prob_axes"] = [probability["p1_values"].tolist(), probability["p2_values"].tolist()]
        _copy_identical(res, same, label)
        table = scorecard_table(res)
        fig = plot_scorecard_grid(res, p1_range, p2_range)
    fig.savefig(out / "comparison.png", dpi=130)
    fig.savefig(out / "comparison.pdf")          # vector version, for papers
    res["run_ids"] = run_ids
    res["vary"] = list(vary)
    res["kinds"] = {f"{rid}:{rows[rid]['tag'].split(':')[-1]}": rows[rid]["kind"] for rid in run_ids}
    res["seeds"] = {f"{rid}:{rows[rid]['tag'].split(':')[-1]}": rows[rid].get("seed") for rid in run_ids}
    findings = [f for f in (cfg.get("findings") or []) if f.get("use_test") and f.get("kind") != "note"]
    if findings:
        from .findings import clean, score_models
        findings = [clean(f) for f in findings]
        st.update("checking your findings on each model", 0.95)
        fres = score_models(system, loaded(), findings, vary)
        for dup, first in same.items():
            fres[label[dup]] = fres.get(label[first], {})
        mode = cfg.get("score_against", "both")
        res["findings"] = {"items": findings, "results": fres, "score_against": mode}
        lines = ["", "Your findings:"]
        for name, r in res["models"].items():
            m = r["metrics"]
            got = fres.get(name, {})
            fails = [f["text"] or f["kind"] for f in findings if got.get(f["id"], {}).get("pass") is False]
            m["findings_passed"] = sum(1 for v in got.values() if v.get("pass"))
            m["findings_checked"] = sum(1 for v in got.values() if v.get("pass") is not None)
            engine_ok = bool(m.get("replicates"))
            yours_ok = not fails
            m["replicates_engine"] = engine_ok
            m["replicates_yours"] = yours_ok
            m["replicates"] = {"engine": engine_ok, "yours": yours_ok}.get(mode, engine_ok and yours_ok)
            if fails:
                m.setdefault("fails", []).extend(f"your finding: {t}" for t in fails)
            lines.append(f"  {name}: {m['findings_passed']}/{m['findings_checked']} of your findings reproduced")
        table += "\n".join(lines)
    if same:
        table += "\n\nIdentical models (same model file: same seed, data and settings), scored once:\n" + "\n".join(
            f"  {label[d]} = {label[f]}" for d, f in same.items())
        res["identical"] = {label[d]: label[f] for d, f in same.items()}
    (out / "scorecard.txt").write_text(table + "\n")
    save_scorecard(res, out / "scorecard.json")
    _scorecard_csv(res, out / "scorecard.csv")
    for rid in run_ids:
        name = f"{rid}:{rows[rid]['tag'].split(':')[-1]}"
        m = res["models"][name]["metrics"]
        reg.update_metrics(rid, **{f"phase3_{k}": v for k, v in m.items() if isinstance(v, (int, float, bool))})
    print("\n" + table, flush=True)
    st.update("finished", 1.0, out=str(out))
    return {"out": str(out), "table": table}


def _scorecard_csv(res: dict, path: Path) -> None:
    import pandas as pd

    rows = []
    for name, r in res.get("models", {}).items():
        m = r["metrics"]
        rows.append({"model": name, **{k: v for k, v in m.items() if isinstance(v, (int, float, bool))},
                     "fails": "; ".join(m.get("fails", []))})
    pd.DataFrame(rows).to_csv(path, index=False)


def run_analyse_system(cfg: dict, root, status: Status) -> dict:
    """"Analyse everything": every analysis of one system, saved in its project so no page recomputes it."""
    import time as _time

    import numpy as np

    from .analysis import (basin_map, bifurcation_diagram_1d, find_equilibria, find_planar_cycles, format_summary,
                           symbolic_summary, two_parameter_scan)
    from .analysis.cycles import cycle_fold_curve, cycle_values
    from .project import Project, fingerprint, now

    system = system_from_spec(cfg["system"])
    proj = Project(root, system.name)
    proj.save_system(system)
    t0 = _time.time()
    ranged = [p for p in system.params if p in system.param_ranges]
    res = {"system": system.name, "fingerprint": fingerprint(system), "params": dict(system.params),
           "ranged": ranged, "errors": {}}
    n_cyc = int(cfg.get("cycle_values", 15))
    steps = ["exact", "equilibria"] + [f"one:{p}" for p in ranged] + (["two"] if len(ranged) >= 2 else []) \
        + (["basins"] if system.n <= 3 else [])
    done = 0

    def tick(label):
        nonlocal done
        done += 1
        status.update(label, done / (len(steps) + 1))
        proj.save_analysis({**res, "computed": now(), "seconds": round(_time.time() - t0, 1), "partial": True})

    def attempt(key, fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - one failing part must not lose the others
            res["errors"][key] = f"{type(exc).__name__}: {exc}"
            return None

    status.update("exact analysis", 0.02)
    res["exact"] = attempt("exact", lambda: format_summary(symbolic_summary(system, timeout=10)))
    from .analysis.critical import critical_values, to_plain
    res["critical"] = attempt("critical", lambda: to_plain(critical_values(system)))
    tick("equilibria")
    res["equilibria"] = attempt("equilibria", lambda: find_equilibria(system))
    tick("equilibria found")
    res["one_param"] = {}
    for p in ranged:
        status.update(f"one-parameter diagram in {p}", None)
        d = attempt(f"one:{p}", lambda: bifurcation_diagram_1d(system, p, system.param_ranges[p]))
        if d is None:
            tick(f"{p} failed")
            continue
        item = {"diagram": d, "cycles": []}
        if system.n == 2 and cfg.get("cycles", True):
            lo, hi = system.param_ranges[p]
            for v in cycle_values(lo, hi, n_cyc, [s.p for s in d.special if s.kind == "H"]):
                cs = attempt(f"cycles:{p}", lambda: find_planar_cycles(system, {**system.params, p: float(v)}))
                item["cycles"] += [(float(v), c) for c in cs or []]
        res["one_param"][p] = item
        tick(f"diagram in {p} done")
    if len(ranged) >= 2:
        p1, p2 = ranged[:2]
        status.update(f"two-parameter diagram in ({p1}, {p2})", None)
        lo2, hi2 = system.param_ranges[p2]
        p2_values = np.linspace(lo2, hi2, int(cfg.get("slices", 13)))
        two = attempt("two", lambda: two_parameter_scan(system, p1, p2, system.param_ranges[p1], p2_values))
        if two is not None:
            item = {"result": two, "lpc": None}
            if system.n == 2 and cfg.get("lpc", True) and two.curve("H")["p1"].size:
                status.update("fold of cycles", None)
                item["lpc"] = attempt("lpc", lambda: cycle_fold_curve(system, p1, p2, p2_values,
                                                                      p1_range=system.param_ranges[p1],
                                                                      hopf=two.curve("H")))
            res["two_param"] = item
        tick("two-parameter diagram done")
    if system.n <= 3:
        status.update("basins of attraction", None)
        bm = attempt("basins", lambda: basin_map(system, system.params, resolution=int(cfg.get("basin_resolution", 120)),
                                                 t_end=float(cfg.get("basin_t", 40.0))))
        if bm is not None:
            res["basins"] = {"map": bm, "params": dict(system.params)}
        tick("basins done")
    res.update(computed=now(), seconds=round(_time.time() - t0, 1), partial=False)
    proj.save_analysis(res)
    out = {"system": system.name, "parts": len(steps) - len(res["errors"]), "seconds": res["seconds"]}
    from . import auto07p as A
    if cfg.get("auto", True) and A.installed() and len(ranged) >= 1:
        # AUTO-07p is the ground truth: run it straight after the analysis (a few seconds)
        status.update("AUTO-07p: the ground truth", None)
        try:
            out["auto"] = _auto_and_truth(system, proj.load_analysis(), root, lambda m: status.update(m, None))
        except Exception as exc:  # noqa: BLE001 - the analysis itself is saved; the check can be run again
            out["auto_error"] = str(exc)[:300]
        status.update("AUTO-07p done", None)
    return out


def run_explore(cfg: dict, root, status: Status) -> dict:
    """Analyse → Explore: one diagram, cycle scan or basin map with the user's own settings.

    Config: {"system": {...}, "what": "diagram" | "cycles" | "basins", "params": {...}, ...}.
    The result is written as JSON figure data to <job>/explore.json (nothing is added to the project).
    """
    from . import figdata
    from .analysis import basin_map, bifurcation_diagram_1d, find_planar_cycles

    system = system_from_spec(cfg["system"])
    params = {**system.params, **{k: float(v) for k, v in (cfg.get("params") or {}).items() if k in system.params}}
    what = cfg.get("what", "diagram")
    out = {"what": what, "params": params, "settings": cfg}
    if what in ("diagram", "cycles"):
        p = cfg["param"]
        lo, hi = (float(v) for v in cfg["range"])
        if not lo < hi:
            raise ValueError("The range must have min < max.")
        cyc = []
        n_cyc = int(cfg.get("cycle_values", 15 if what == "diagram" else 30))
        if what == "diagram":
            status.update(f"continuing equilibria in {p}", 0.1)
            d = bifurcation_diagram_1d(system, p, (lo, hi), params=params, n_starts=int(cfg.get("n_starts", 120)),
                                       ds_max=float(cfg["ds_max"]) if cfg.get("ds_max") else None)
        if system.n == 2 and (what == "cycles" or cfg.get("cycles", True)):
            from .analysis.cycles import cycle_values
            values = cycle_values(lo, hi, n_cyc, [s.p for s in d.special if s.kind == "H"] if what == "diagram" else ())
            for i, v in enumerate(values):
                status.update(f"limit cycles at {p} = {v:.4g}", 0.4 + 0.55 * i / len(values))
                try:
                    cyc += [(float(v), c) for c in find_planar_cycles(system, {**params, p: float(v)},
                                                                      n_grid=int(cfg.get("n_grid", 60)))]
                except Exception as exc:  # noqa: BLE001 - one bad value must not stop the scan
                    print(f"cycles at {v}: {exc}", flush=True)
        elif what == "cycles":
            raise ValueError("Cycle scans need a system with two states.")
        if what == "diagram":
            out["figure"] = figdata.diagram(d, cyc)
        else:
            out["figure"] = {"param": p, "branches": [], "special": [], "cycles": figdata.cycle_list(cyc)}
        out["range"] = [lo, hi]
    elif what == "basins":
        if system.n > 3:
            raise ValueError("Basin maps are for systems with up to 3 states.")
        axes = cfg.get("axes") or list(system.states[:2])
        idx = tuple(system.states.index(a) for a in axes[:2]) if system.n > 1 else (0, 0)
        ranges = cfg.get("ranges")
        status.update("integrating the grid of starting points", 0.2)
        bm = basin_map(system, params, axes=idx, ranges=[tuple(map(float, ranges[a])) for a in axes[:2]] if ranges and system.n > 1 else
                       ([tuple(map(float, ranges[axes[0]]))] if ranges else None),
                       resolution=int(cfg.get("resolution", 120)), t_end=float(cfg.get("t_end", 40.0)))
        out["figure"] = figdata.basins(bm, max_side=200)
    else:
        raise ValueError(f"Unknown exploration: {what}")
    (status.dir / "explore.json").write_text(json.dumps(out, default=float))
    return {"what": what}


def look_path(root, key: str) -> Path:
    return Path(root) / "looks" / f"{key}.json"


def load_look(root, key: str) -> dict | None:
    f = look_path(root, key)
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except json.JSONDecodeError:
        return None


def run_firstlook(cfg: dict, root, status: Status) -> dict:
    """The first look at a system (seconds): saved under runs/looks/<key>.json, shared by every page."""
    from .analysis.firstlook import first_look, look_key
    system = system_from_spec(cfg["system"])
    signs = cfg.get("signs") or None
    key = look_key(system, signs)
    status.update("reading the equations and solving the conditions", 0.1, key=key)
    look = first_look(system, timeout=float(cfg.get("timeout", 40)), signs=signs)
    f = look_path(root, key)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(look, indent=1, default=float))
    tmp.replace(f)
    status.update("first look ready", 1.0, key=key)
    return {"key": key}


def run_ai_look(cfg: dict, root, status: Status) -> dict:
    """The language model's part of the first look (recognition + summary), saved next to the first look."""
    import os

    from .assistant.ailook import ai_look
    system = system_from_spec(cfg["system"])
    key = cfg["key"]
    look = load_look(root, key)
    if look is None:
        raise ValueError("the first look is not ready yet")
    settings = {**cfg.get("settings", {}), "api_key": os.environ.get("NLDLAB_API_KEY") or None}
    status.update("asking the language model", 0.2, key=key)
    out = ai_look(settings, system, look)
    out["values"] = dict(system.params)
    f = look_path(root, "ai_" + cfg.get("out", key))
    f.write_text(json.dumps(out, indent=1))
    status.update("done", 1.0, key=key)
    return {"key": key, "errors": out["errors"]}


def run_crosscheck(cfg: dict, root="runs", status: Status | None = None) -> dict:
    """Second opinion: BifurcationKit.jl on the same system, compared with the saved analysis."""
    from . import crosscheck as X     # imports juliacall first, before anything loads torch
    from .figdata import analysis as figs
    from .project import Project, now

    system = system_from_spec(cfg["system"])
    proj = Project(root, system.name)
    res = proj.load_analysis()
    if not res:
        raise RuntimeError("Run Analyse first: the cross-check compares BifurcationKit with NLD-Lab's analysis.")
    if res.get("partial"):
        raise RuntimeError("The analysis is still running (or stopped half way). Wait for Analyse to finish, then run the check.")
    vary = [p for p in system.params if p in system.param_ranges][:2]
    ours = figs(res)

    def log(msg):
        status.update(msg, None)

    status.update("preparing Julia and BifurcationKit", 0.05)
    out = X.run(system, vary, {p: system.param_ranges[p] for p in vary}, ours, periodic=system.n == 2, log=log)
    out.update(computed=now(), fingerprint=res.get("fingerprint"), vary=vary)
    (Path(root) / "projects" / system.name).mkdir(parents=True, exist_ok=True)
    (Path(root) / "projects" / system.name / "crosscheck.json").write_text(json.dumps(out, indent=1, default=float))
    c = out["comparison"]
    summary = {"agree": c["agree"], "total": c["total"], "bifurcationkit": out["bifurcationkit"]}
    from . import auto07p as A
    from . import truth as T
    if A.installed():
        log("updating the ground truth with BifurcationKit's vote")
        tr = T.build(system, root, log=log)
        if tr:
            st = [r["status"] for r in tr["points"]]
            summary["truth"] = {k: st.count(k) for k in sorted(set(st))}
    return summary


def _auto_and_truth(system, res, root, log) -> dict:
    """Run AUTO-07p, save its comparison, then decide the ground truth (rechecking disputed points)."""
    from . import auto07p as A
    from . import truth as T
    from .figdata import analysis as figs
    from .project import now

    vary = [p for p in system.params if p in system.param_ranges][:2]
    out = A.run(system, vary, {p: system.param_ranges[p] for p in vary}, figs(res), periodic=system.n == 2, log=log)
    out.update(computed=now(), fingerprint=res.get("fingerprint"), vary=vary)
    (Path(root) / "projects" / system.name).mkdir(parents=True, exist_ok=True)
    (Path(root) / "projects" / system.name / "auto_check.json").write_text(json.dumps(out, indent=1, default=float))
    log("deciding the ground truth (AUTO-07p, checked against the other tools)")
    tr = T.build(system, root, log=log)
    c = out["comparison"]
    summary = {"agree": c["agree"], "total": c["total"], "auto": out["auto"]}
    if tr:
        st = [r["status"] for r in tr["points"]]
        summary["truth"] = {k: st.count(k) for k in sorted(set(st))}
    return summary


def run_autocheck(cfg: dict, root="runs", status: Status | None = None) -> dict:
    """AUTO-07p (Fortran) on the same system: the ground truth, compared with the saved analysis."""
    from . import auto07p as A
    from .project import Project

    if not A.installed():
        raise RuntimeError("AUTO-07p is not installed. Run scripts\install_auto07p.bat once, then try again.")
    system = system_from_spec(cfg["system"])
    res = Project(root, system.name).load_analysis()
    if not res:
        raise RuntimeError("Run Analyse first: the cross-check compares AUTO-07p with NLD-Lab's analysis.")
    if res.get("partial"):
        raise RuntimeError("The analysis is still running (or stopped half way). Wait for Analyse to finish, then run the check.")
    status.update("compiling the system for AUTO-07p", 0.05)
    return _auto_and_truth(system, res, root, lambda msg: status.update(msg, None))


def run_experiment(cfg: dict, root, st: Status) -> dict:
    """The publishing checklist (experiments.py) on the given system, as a portal job."""
    from . import experiments as E
    out = E.run(cfg["system"]["name"], root, quick=cfg.get("setting") != "full", seeds=tuple(cfg.get("seeds", (0, 1, 2))),
                crosscheck=cfg.get("crosscheck", True), tiny=cfg.get("setting") == "tiny", spec=cfg["system"], parent=st)
    return {"report": str(Path(out) / "report.md"), "out": str(out)}


def run_kuptsov(cfg: dict, root, st: Status) -> dict:
    """The Kuptsov et al. (2026) reproduction (repro_kuptsov.py), as a portal job."""
    from . import repro_kuptsov as K
    out = K.run(root, epochs=int(cfg.get("epochs", 1000)), seeds=tuple(cfg.get("seeds", (0, 1, 2))),
                samples=tuple(cfg.get("samples", ("1", "2"))), n_train=int(cfg.get("n_train", 100_000)), parent=st)
    return {"report": str(Path(out) / "report.md"), "out": str(out)}


def run_job(kind: str, cfg: dict, job_dir, root="runs") -> int:
    st = Status(job_dir, kind)
    (Path(job_dir) / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    try:
        fn = {"train": run_train, "analyse": run_analyse, "system_analysis": run_analyse_system,
              "firstlook": run_firstlook, "ai_look": run_ai_look, "crosscheck": run_crosscheck, "autocheck": run_autocheck,
              "explore": run_explore, "experiment": run_experiment, "kuptsov": run_kuptsov}[kind]
        result = fn(cfg, root, st)
        st.update(None, None, **result)
        st.finish(True)
        return 0
    except Exception as exc:  # noqa: BLE001 - report any failure to the interface
        traceback.print_exc()
        st.finish(False, f"{type(exc).__name__}: {exc}")
        return 1
