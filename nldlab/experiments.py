"""The publishing checklist as one reproducible run.

    python -m nldlab.experiments --system bt_test [--quick] [--seeds 0,1,2] [--no-crosscheck]

For one saved system it does, in order:

1. the ground truth (Analyse), if it is missing or out of date;
2. the BifurcationKit cross-check, if juliacall is installed (checklist item 1);
3. training, every recommended model with balanced parameter sampling, for each seed (item 4);
4. BifNet and its no-knowledge control again with uniform sampling, same seeds (items 5 and 6);
5. one comparison of all trained models against the ground truth;
6. a report: "k of n seeds replicate" per model, BifNet against its control, balanced against uniform,
   and how the verdicts change when the thresholds are made stricter or looser (item 3).

Everything lands in runs/experiments/<system>-<date>/: report.md (readable), results.json (every number),
and the usual job folders, so each model also shows in the Library and on the Compare page.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Threshold levels for the sensitivity check. "default" is the scorecard's own.
# "window" is the tolerance on the cycle-window width (fold of cycles minus Hopf point), relative to the true width.
LEVELS = {
    "strict (3%)": {"err": 0.03, "share": 0.97, "lpc_share": 0.93, "window": 0.25},
    "default (5%)": {"err": 0.05, "share": 0.95, "lpc_share": 0.90, "window": 0.50},
    "lenient (10%)": {"err": 0.10, "share": 0.90, "lpc_share": 0.85, "window": 1.00},
}
KIND_NAME = {"sindy": "SINDy", "bifnet": "BifNet", "bifnet_plain": "BifNet (no knowledge)", "euler_map": "Euler map",
             "mlp_map": "MLP map", "neural_ode": "Neural ODE", "esn": "Reservoir"}
KEY_METRICS = ["hopf_err_rel", "gh_err", "lpc_err_rel", "lpc_found", "cyc_end_err_rel", "cyc_end_found", "stability_agree", "extra_fixed",
               "special_err_rel", "special_found", "special_extra"]


# ---------------------------------------------------------------------- helpers
def load_system(root: Path, name: str):
    from .systems import ODESystem, get_system, list_systems
    for f in (root / "projects" / name / "system.json", root / "systems" / f"{name}.json"):
        if f.exists():
            return ODESystem.from_dict(json.loads(f.read_text()))
    if name in list_systems():
        return get_system(name)
    raise SystemExit(f"No saved system called {name!r} in {root}. Open it once in NLD-Lab and save it.")


class _Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str):
        line = f"[{_dt.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def thresholds_at(level: dict, one_d: bool) -> dict:
    from .compare.scorecard import THRESHOLDS, THRESHOLDS_1D
    base = dict(THRESHOLDS_1D if one_d else THRESHOLDS)
    out = {}
    for k, v in base.items():
        if k.endswith(("err", "err_rel")):
            out[k] = level["err"]
        elif k in ("lpc_found", "cyc_end_found"):
            out[k] = level["lpc_share"]
        elif k in ("extra_fixed", "special_extra"):
            out[k] = v
        else:
            out[k] = level["share"]
    return out


def _at_window(met: dict, tol: float) -> dict:
    """The metrics with lpc_found re-scored at another cycle-window tolerance (needs lpc_window_rel)."""
    from .compare.scorecard import lpc_found_at
    if met.get("lpc_window_rel") is None:
        return met
    return {**met, "lpc_found": lpc_found_at(met["lpc_window_rel"], tol)}


def _mean_sd(vals):
    """Mean and SD over the seeds that found the feature, and how many did not (inf = not found)."""
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    finite = [x for x in v if math.isfinite(x)]
    missing = len(v) - len(finite)
    if not finite:
        return (math.inf, None, missing) if missing else (None, None, 0)
    return float(np.mean(finite)), (float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0), missing


def _fmt(m, sd, missing=0, pct=False):
    if m is None:
        return "–"
    if not math.isfinite(m):
        return "not found"
    txt = (f"{100 * m:.0f}%" + (f" ± {100 * sd:.0f}" if sd else "")) if pct else (f"{m:.3g}" + (f" ± {sd:.2g}" if sd else ""))
    return txt + (f" ({missing} not found)" if missing else "")


# ---------------------------------------------------------------------- the run
def run(system_name: str, root="runs", quick=False, seeds=(0, 1, 2), crosscheck=True, out_dir=None, tiny=False,
        spec: dict | None = None, parent=None) -> Path:
    """spec: the system itself (else it is loaded by name); parent: the portal job's Status, which then shows
    the progress of the whole study (steps: ground truth 0-5%, cross-check 5-10%, training 10-60-75%, comparison 75-99%)."""
    from . import jobs as J
    from .assistant.recommend import recommend
    from .project import Project, fingerprint

    root = Path(root)
    if spec is not None:
        from .systems import ODESystem
        system = ODESystem.from_dict(spec)
    else:
        system = load_system(root, system_name)
    vary = [p for p in system.params if p in system.param_ranges][:2]
    if not vary:
        raise SystemExit("The system has no parameter with a range: give one a range on the System page first.")
    stamp = f"{_dt.datetime.now():%Y%m%d-%H%M}"
    out = Path(out_dir) if out_dir else root / "experiments" / f"{system.name}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    log = _Log(out / "log.txt")
    setting = "tiny (pipeline test only)" if tiny else "quick" if quick else "full"
    log(f"Experiments on {system.name}: vary {vary}, seeds {list(seeds)}, {setting} settings")
    results: dict = {"system": system.to_dict(), "vary": vary, "seeds": list(seeds), "quick": quick, "setting": setting,
                     "started": stamp, "steps": {}}

    def status(name, span=(0.0, 1.0), label=""):
        return J.SubStatus(out / name, name, parent, span, label)

    if parent is not None:
        parent.update(None, None, out=str(out))

    # 1. ground truth
    proj = Project(root, system.name)
    res = proj.load_analysis()
    if not res or res.get("fingerprint") != fingerprint(system):
        log("Ground truth: running Analyse (1-5 minutes)")
        J.run_analyse_system({"system": system.to_dict()}, root, status("analysis", (0.0, 0.05), "Ground truth"))
    else:
        log("Ground truth: saved analysis is up to date")

    # 2. cross-check
    if crosscheck:
        import importlib.util
        if importlib.util.find_spec("juliacall") is None:
            log("Cross-check skipped: juliacall is not installed (run scripts\\install_bifurcationkit.bat)")
            results["crosscheck"] = {"skipped": "juliacall not installed"}
        else:
            log("Cross-check with BifurcationKit (the first run downloads Julia: 10-20 minutes)")
            try:
                J.study_step(parent, "Cross-check with BifurcationKit", 0.05)
                results["crosscheck"] = J.run_crosscheck({"system": system.to_dict()}, root,
                                                         status("crosscheck", (0.05, 0.10), "Cross-check"))
                log(f"Cross-check: {results['crosscheck']['agree']} of {results['crosscheck']['total']} points agree")
            except Exception as exc:  # noqa: BLE001 - report it, carry on with the rest
                results["crosscheck"] = {"error": str(exc)}
                log(f"Cross-check failed: {exc}")

    # 3-4. training
    look_dt = 0.01
    try:
        from .analysis.firstlook import look_key
        look = J.load_look(root, look_key(system)) or {}
        if not look:
            look = J.load_look(root, look_key(system, {})) or {}
        look_dt = float(look.get("dt") or 0.01)
    except Exception:  # noqa: BLE001
        pass
    epochs = 3 if tiny else 60 if quick else 300
    specs = []
    for r in recommend(system, vary, look_dt, epochs=epochs)[1]:
        d = r.to_dict()
        kind = "bifnet_plain" if d["name"] == "bifnet_plain" else d["kind"]
        if kind == "esn":
            continue
        train_cfg = dict(d.get("train") or {})
        if tiny:
            train_cfg["epochs"] = 3
        if kind == "bifnet_plain":          # the control: BifNet with the knowledge losses switched off
            train_cfg.update(w_eq=0.0, w_jac=0.0, w_far=0.0)
        specs.append({"name": d["name"], "kind": "bifnet" if kind == "bifnet_plain" else kind, "label": kind,
                      "arch": d.get("arch") or {}, "train": train_cfg})
    data = {"n_chunks": 2_000 if tiny else 20_000 if quick else 100_000, "chunk_len": 10, "dt": look_dt, "sampling": "uniform"}
    split = {"train": 0.7, "val": 0.15, "test": 0.15}
    groups = [("balanced", specs), ("uniform", [s for s in specs if s["label"] in ("bifnet", "bifnet_plain")])]
    trained: dict[int, dict] = {}
    n_all = sum(len(g) for _, g in groups) or 1
    spans, a = {}, 0.10
    for sampling, group in groups:       # training share of the progress bar in proportion to the models
        spans[sampling] = (a, a + 0.65 * len(group) / n_all)
        a = spans[sampling][1]
    for sampling, group in groups:
        if not group:
            continue
        log(f"Training {len(group)} model(s) x {len(seeds)} seed(s), {sampling} parameter sampling")
        t0 = time.time()
        cfg = {"system": system.to_dict(), "vary": vary, "models": [{k: v for k, v in g.items() if k != "label"} for g in group], "seeds": list(seeds), "split": split,
               "data": {**data, "param_sampling": sampling}, "tag": f"exp-{stamp}-{sampling}"}
        try:
            r = J.run_train(cfg, root, status(f"train_{sampling}", spans[sampling], f"Training ({sampling} sampling)"))
        except Exception as exc:  # noqa: BLE001
            if sampling == "balanced":       # no region map (e.g. one parameter): fall back to uniform
                log(f"Balanced sampling failed ({exc}); training with uniform sampling instead")
                cfg["data"]["param_sampling"] = "uniform"
                r = J.run_train(cfg, root, status(f"train_{sampling}_fallback", spans[sampling], "Training (uniform sampling)"))
                sampling = "uniform (balanced failed)"
            else:
                raise
        # run ids come out seed by seed, model by model
        k = 0
        for seed in seeds:
            for s in group:
                trained[r["run_ids"][k]] = {"kind": s["label"], "name": s["name"], "seed": seed, "sampling": sampling}
                k += 1
        log(f"  done in {(time.time() - t0) / 60:.1f} min: runs {r['run_ids']}")
    results["runs"] = trained

    # 5. comparison
    log(f"Comparing {len(trained)} models with the ground truth")
    t0 = time.time()
    J.run_analyse({"run_ids": list(trained), "quick": quick, "lpc": not tiny, "prob": False, "out": str(out / "compare")},
                  root, status("compare", (0.75, 0.99), "Comparison"))
    sc = json.loads((out / "compare" / "scorecard.json").read_text())
    log(f"  done in {(time.time() - t0) / 60:.1f} min")

    # 6. report
    results["report"] = summarise(sc, trained)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (out / "report.md").write_text(report_md(system, vary, results, sc), encoding="utf-8")
    log(f"Report: {out / 'report.md'}")
    return out


# ---------------------------------------------------------------------- summarising
def summarise(sc: dict, trained: dict) -> dict:
    from .compare.scorecard import verdict
    one_d = "diagrams" in sc or "points" in (sc.get("truth") or {})
    rows = []
    for name, m in sc["models"].items():
        rid = int(name.split(":")[0])
        info = trained.get(rid) or trained.get(str(rid)) or {}
        met = m["metrics"]
        sens = {lvl: verdict(_at_window(met, t["window"]), thresholds_at(t, one_d))[0] for lvl, t in LEVELS.items()}
        rows.append({"run": rid, "model": name, **info, "replicates": bool(met.get("replicates")),
                     "fails": met.get("fails", []), "sensitivity": sens,
                     "metrics": {k: met.get(k) for k in KEY_METRICS if met.get(k) is not None}})
    groups: dict = {}
    for r in rows:
        groups.setdefault((r.get("kind"), r.get("sampling")), []).append(r)
    table = []
    for (kind, sampling), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][1]), str(kv[0][0]))):
        entry = {"kind": kind, "sampling": sampling, "n": len(rs), "replicate": sum(r["replicates"] for r in rs),
                 "sensitivity": {lvl: sum(r["sensitivity"][lvl] for r in rs) for lvl in LEVELS}, "metrics": {}}
        for k in KEY_METRICS:
            mu, sd, missing = _mean_sd([r["metrics"].get(k) for r in rs])
            if mu is not None:
                entry["metrics"][k] = [mu, sd, missing]
        table.append(entry)
    return {"models": rows, "groups": table, "one_d": one_d}


def report_md(system, vary, results, sc) -> str:
    rep = results["report"]
    G = {(g["kind"], g["sampling"]): g for g in rep["groups"]}
    eqs = system.to_dict()["equations"]
    eq = "\n".join(f"    {s}' = {eqs[s] if isinstance(eqs, dict) else e}" for s, e in zip(system.states, eqs))
    rng = ", ".join(f"{p} in [{system.param_ranges[p][0]:g}, {system.param_ranges[p][1]:g}]" for p in vary)
    L = [f"# Experiments: {system.name}", "",
         f"Started {results['started']} · {results.get('setting') or ('quick' if results['quick'] else 'full')} settings · seeds {results['seeds']}", "",
         "```", eq, "```", f"Varied: {rng}", ""]
    # item 1
    cc = results.get("crosscheck")
    L += ["## 1. Cross-check with BifurcationKit", ""]
    if not cc:
        L += ["Not run (--no-crosscheck).", ""]
    elif cc.get("skipped") or cc.get("error"):
        L += [f"Not available: {cc.get('skipped') or cc.get('error')}", ""]
    else:
        L += [f"{cc['agree']} of {cc['total']} bifurcation points agree (BifurcationKit {cc['bifurcationkit']}). "
              "Details on the Analyse page.", ""]
    # item 4
    met_cols = [k for k in ("hopf_err_rel", "gh_err", "lpc_err_rel", "lpc_found", "cyc_end_err_rel", "cyc_end_found", "stability_agree", "extra_fixed",
                            "special_err_rel", "special_found") if any(k in g["metrics"] for g in rep["groups"])]
    pct = {"lpc_found", "cyc_end_found", "stability_agree", "special_found"}
    L += ["## 2. Replication across seeds", "",
          "Each model trained once per seed (same data, different initial weights). Mean ± standard deviation over seeds.", "",
          "| Model | Sampling | Replicate | " + " | ".join(met_cols) + " |",
          "|---|---|---|" + "---|" * len(met_cols)]
    for g in rep["groups"]:
        L.append(f"| {KIND_NAME.get(g['kind'], g['kind'])} | {g['sampling']} | {g['replicate']} of {g['n']} | " +
                 " | ".join(_fmt(*(g["metrics"].get(k) or (None, None, 0)), pct=k in pct) for k in met_cols) + " |")
    L.append("")
    # item 5
    L += ["## 3. BifNet against its no-knowledge control", ""]
    for samp in ("balanced", "uniform"):
        a, b = G.get(("bifnet", samp)), G.get(("bifnet_plain", samp))
        if a and b:
            L.append(f"- {samp} sampling: BifNet {a['replicate']} of {a['n']} replicate, control {b['replicate']} of {b['n']}.")
            for k in met_cols:
                if k in a["metrics"] and k in b["metrics"]:
                    L.append(f"    - {k}: BifNet {_fmt(*a['metrics'][k], pct=k in pct)} vs control {_fmt(*b['metrics'][k], pct=k in pct)}")
    L.append("")
    # item 6
    L += ["## 4. Balanced against uniform sampling", ""]
    for kind in ("bifnet", "bifnet_plain"):
        a, b = G.get((kind, "balanced")), G.get((kind, "uniform"))
        if a and b:
            L.append(f"- {KIND_NAME[kind]}: balanced {a['replicate']} of {a['n']} replicate, uniform {b['replicate']} of {b['n']}.")
            for k in met_cols:
                if k in a["metrics"] and k in b["metrics"]:
                    L.append(f"    - {k}: balanced {_fmt(*a['metrics'][k], pct=k in pct)} vs uniform {_fmt(*b['metrics'][k], pct=k in pct)}")
    L.append("")
    # item 3
    L += ["## 5. Threshold sensitivity", "",
          "Number of seeds that replicate when every error tolerance is 3%, 5% (the default) or 10% of the range, "
          "the share-found thresholds are 97/95/90% (fold of cycles 93/90/85%), and the cycle-window width may be "
          "off by 25/50/100% of the true width.", "",
          "| Model | Sampling | " + " | ".join(LEVELS) + " |", "|---|---|" + "---|" * len(LEVELS)]
    for g in rep["groups"]:
        L.append(f"| {KIND_NAME.get(g['kind'], g['kind'])} | {g['sampling']} | " +
                 " | ".join(f"{g['sensitivity'][lvl]} of {g['n']}" for lvl in LEVELS) + " |")
    L += ["", "A verdict that holds at all three levels is robust; one that flips between 3% and 10% depends on the "
          "threshold choice and should be reported that way.", "",
          "## Failures, model by model", ""]
    for r in rep["models"]:
        if not r["replicates"]:
            L.append(f"- run {r['run']} {KIND_NAME.get(r.get('kind'), r.get('kind'))}, seed {r.get('seed')}, "
                     f"{r.get('sampling')}: {'; '.join(r['fails'])}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", required=True, help="name of a saved system (project)")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--quick", action="store_true", help="20,000 chunks and 60 epochs instead of 100,000 and 300")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--no-crosscheck", action="store_true")
    ap.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)   # a smoke test of the pipeline only
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    run(a.system, a.root, a.quick, seeds, not a.no_crosscheck, tiny=a.tiny)
    return 0


if __name__ == "__main__":
    sys.exit(main())
