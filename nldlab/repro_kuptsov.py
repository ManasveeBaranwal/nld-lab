"""Reproduce Kuptsov, Panyushev & Stankevich, Chaos 36, 053138 (2026), with NLD-Lab's Euler map.

    python -m nldlab.repro_kuptsov [--epochs 1000] [--seeds 0,1,2] [--samples 1,2] [--quick]

The paper trains its neural-network map (their Eq. 8, our "euler_map") on the van der Pol oscillator
with a Bautin point, their model (4):

    x' = y,   y' = (lam + mu x^2 - x^4) y - w0^2 x,   w0 = 5.1,   lam in [-3, 1], mu in [-1, 5]

with N_h = 100, tanh, dt = 0.01, 10-step chunks, 1e5 training and 2.5e4 validation chunks, batch 1000,
Adam lr 1e-3, mean absolute error, 1000 epochs, initial conditions uniform in [-3.3,3.3] x [-29,29].
Their training samples (Table IV):

    1   uniform in the box                                           (Sec. III, Figs. 7, 9, 10b)
    2   uniform in the box minus [-2.24,2.24] x [-12.7,12.7]          (Fig. 11)
    3a  starts on the box boundary, transient 1000 dropped           (Fig. 12a)
    3b  the same, transient 10                                       (Fig. 12b)
    3c  the same, transient 1                                        (Fig. 12c)

Numbers the paper states and this script checks (for sample 1):
    - Bautin point of the map at (lam, mu) ~ (-0.27, 2.5); true (0, 0)
    - at mu = 4, lam = -1.78: fixed point near the origin at (0.0167, 0.0044), |multiplier| 0.9910
      (true 0.99114), and 4 further fixed points, two of them within (-5, 7) in x
    - Hopf line "deviates"; fold-of-cycles line "very accurate"
For sample 2 the paper reports no Hopf bifurcation at all (the origin stays stable everywhere).
For 3a a Bautin point near the true one; for 3b and 3c no Bautin point and a shifted Hopf line.

Writes runs/repro_kuptsov/<date>/report.md and results.json.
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

PAPER = {
    "gh": (-0.27, 2.5),
    "fp_params": {"lam": -1.78, "mu": 4.0},
    "fp": (0.0167, 0.0044),
    "fp_mod": 0.9910,
    "fp_all": [(0.0167, 0.0044), (-4.9417, -0.2726), (6.6377, 0.1099), (-8.3589, -1.5052), (8.6861, 0.3789)],
}
SAMPLES = {
    "1": {"sampling": "uniform", "label": "uniform in the box"},
    "2": {"sampling": "exclude_box", "exclude": {"x": [-2.24, 2.24], "y": [-12.7, 12.7]},
          "label": "box minus the centre"},
    "3a": {"sampling": "boundary", "transient": 1000.0, "label": "box boundary, transient 1000"},
    "3b": {"sampling": "boundary", "transient": 10.0, "label": "box boundary, transient 10"},
    "3c": {"sampling": "boundary", "transient": 1.0, "label": "box boundary, transient 1"},
}
PAPER_SAYS = {
    "1": "Bautin point of the map at (-0.27, 2.5); Hopf line deviates; fold-of-cycles line very accurate",
    "2": "no Hopf bifurcation (origin stable everywhere); fold-of-cycles line present but shifted",
    "3a": "Hopf, fold of cycles and a Bautin point all present, close to the true ones",
    "3b": "Hopf line shifted from lam = 0, no Bautin point",
    "3c": "fold of cycles good, Hopf line shifted, no Bautin point, spurious bistability near lam ~ 1",
}


def _log_to(path):
    f = open(path, "a", encoding="utf-8")

    def log(msg):
        line = f"[{_dt.datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def fixed_points(ls, params, region, n_starts=100, seed=0):
    """The paper's procedure: Newton from 100 random guesses in the region, duplicates removed."""
    rng = np.random.default_rng(seed)
    lo = np.array([region[s][0] for s in ("x", "y")])
    hi = np.array([region[s][1] for s in ("x", "y")])
    X = ls.solve_many(lo + (hi - lo) * rng.random((n_starts, 2)), params, iters=60)
    pts = []
    for x in X:
        if np.linalg.norm(ls.f(x, params)) > 1e-6 * (1 + np.abs(x).max()):
            continue
        if any(np.allclose(x, q, atol=1e-4 * (1 + np.abs(q).max())) for q in pts):
            continue
        pts.append(x)
    out = []
    for x in sorted(pts, key=lambda v: np.hypot(v[0] / (hi[0] - lo[0]), v[1] / (hi[1] - lo[1]))):
        mult = ls.multipliers(x, params)
        out.append({"x": [float(x[0]), float(x[1])], "mod": float(np.max(np.abs(mult))),
                    "multipliers": [f"{complex(m):.6f}" for m in mult]})
    return out


def map_checks(root, run_id, system, vary):
    from .compare.learned import LearnedSystem
    from .registry import Registry
    model = Registry(root).load_model(run_id)
    ls = LearnedSystem(model, system, vary)
    p = dict(PAPER["fp_params"])
    fps = fixed_points(ls, p, system.region)
    fps_wide = fixed_points(ls, p, {"x": [-15, 15], "y": [-90, 90]}, n_starts=400, seed=1)
    return {"fp": fps[0] if fps else None, "n_fp_region": len(fps), "n_fp_wide": len(fps_wide),
            "fp_wide": [f["x"] for f in fps_wide]}


def run(root="runs", epochs=1000, seeds=(0, 1, 2), samples=("1", "2"), n_train=100_000, out=None, parent=None) -> Path:
    """parent: the portal job's Status, which then shows the progress of the whole run."""
    from . import jobs as J
    from .project import Project
    from .systems import get_system

    root = Path(root)
    system = get_system("vdp_bautin")
    vary = ["lam", "mu"]
    stamp = f"{_dt.datetime.now():%Y%m%d-%H%M}"
    out = Path(out) if out else root / "repro_kuptsov" / stamp
    out.mkdir(parents=True, exist_ok=True)
    log = _log_to(out / "log.txt")
    if parent is not None:
        parent.update(None, None, out=str(out))
    share = 0.92 / max(len(samples), 1)       # training share of the progress bar, per sample
    log(f"Reproducing Kuptsov et al. (2026) on {system.name}: samples {list(samples)}, seeds {list(seeds)}, "
        f"{epochs} epochs, {n_train} training chunks")

    proj = Project(root, system.name)
    proj.save_system(system)
    if not proj.load_analysis():
        log("Ground truth: running Analyse")
        J.run_analyse_system({"system": system.to_dict()}, root, J.SubStatus(out / "analysis", "analysis", parent, (0, 0.02), "Ground truth"))

    true_mod = float(np.max(np.abs(np.exp(0.01 * np.linalg.eigvals(
        system.jac(np.zeros(2), system.param_dict(PAPER["fp_params"])))))))
    results = {"system": system.to_dict(), "epochs": epochs, "seeds": list(seeds), "n_train": n_train,
               "true_fp_mod": true_mod, "paper": PAPER, "runs": {}}
    # 1e5 training + 2.5e4 validation chunks, as in the paper (plus a small test share for NLD-Lab's own score)
    n_chunks = int(round(n_train / 0.75))
    split = {"train": 0.75, "val": 0.1875, "test": 0.0625}
    train = {"epochs": epochs, "batch_size": 1000, "lr": 1e-3, "lr_min": 1e-3, "loss": "mae",
             "patience": 10 ** 6}
    for key in samples:
        smp = SAMPLES[key]
        data = {"n_chunks": n_chunks, "chunk_len": 10, "dt": 0.01, "sampling": smp["sampling"],
                "region": {"x": [-3.3, 3.3], "y": [-29.0, 29.0]}, "param_sampling": "uniform"}
        for k in ("exclude", "transient"):
            if k in smp:
                data[k] = smp[k]
        log(f"Sample {key} ({smp['label']}): training {len(seeds)} Euler map(s)")
        t0 = time.time()
        cfg = {"system": system.to_dict(), "vary": vary, "split": split, "seeds": list(seeds), "data": data,
               "models": [{"name": "euler_map", "kind": "euler_map", "arch": {"n_hidden": 100}, "train": train}],
               "tag": f"kuptsov-{stamp}-s{key}"}
        i = list(samples).index(key)
        r = J.run_train(cfg, root, J.SubStatus(out / f"train_{key}", f"train_{key}", parent,
                                              (0.02 + i * share, 0.02 + (i + 1) * share), f"Sample {key}"))
        for seed, rid in zip(seeds, r["run_ids"]):
            results["runs"][rid] = {"sample": key, "seed": seed}
        log(f"  done in {(time.time() - t0) / 60:.1f} min: runs {r['run_ids']}")

    log(f"Comparing {len(results['runs'])} maps with the ground truth")
    J.run_analyse({"run_ids": list(results["runs"]), "quick": False, "lpc": True, "prob": False,
                   "out": str(out / "compare")}, root, J.SubStatus(out / "compare_status", "compare", parent, (0.94, 0.99), "Comparison"))
    sc = json.loads((out / "compare" / "scorecard.json").read_text())
    results["truth"] = {k: sc["truth"].get(k) for k in ("gh", "bt")}
    for name, m in sc["models"].items():
        rid = int(name.split(":")[0])
        info = results["runs"].get(rid)
        if info is None:
            continue
        met = m["metrics"]
        info["score"] = {k: met.get(k) for k in ("hopf_err_rel", "hopf_found", "gh_err", "gh_learned", "lpc_err_rel",
                                                 "lpc_found", "stability_agree", "extra_fixed", "replicates", "fails")}
        info["map"] = map_checks(root, rid, system, vary)
        log(f"  run {rid} (sample {info['sample']}, seed {info['seed']}): GH {met.get('gh_learned')}, "
            f"fixed point {info['map']['fp']}")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (out / "report.md").write_text(report_md(results), encoding="utf-8")
    log(f"Report: {out / 'report.md'}")
    return out


def _ms(vals, fmt="{:.3g}"):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and not math.isfinite(x))]
    if not v:
        return "not found" if vals and any(isinstance(x, float) and math.isinf(x) for x in vals) else "–"
    m = float(np.mean(v))
    return fmt.format(m) + (f" ± {np.std(v, ddof=1):.2g}" if len(v) > 1 else "")


def report_md(res) -> str:
    L = ["# Kuptsov, Panyushev & Stankevich (2026), reproduced with NLD-Lab", "",
         "Chaos 36, 053138. Van der Pol oscillator with a Bautin point (their model 4), "
         "x' = y, y' = (lam + mu x^2 - x^4) y - 5.1^2 x, lam in [-3, 1], mu in [-1, 5].", "",
         f"Their map (Eq. 8, N_h = 100), their training settings: {res['n_train']:,} training chunks of 10 steps, "
         f"dt 0.01, batch 1000, Adam lr 1e-3, mean absolute error, {res['epochs']} epochs. "
         f"Seeds {res['seeds']} (different initial weights, same data).", "",
         "Differences on our side: inputs are scaled to [-1, 1] before the network and the output by a fixed factor "
         "(the map is otherwise Eq. 8 exactly); bifurcations are found by continuation of the map itself rather than "
         "read off probability charts.", ""]
    by = {}
    for rid, info in res["runs"].items():
        by.setdefault(info["sample"], []).append(info)
    # the headline table: sample 1 against the paper's stated numbers
    s1 = by.get("1", [])
    if s1:
        gh = [i["score"].get("gh_learned") for i in s1]
        ghx = [g[0][0] if g else None for g in gh]
        ghy = [g[0][1] if g else None for g in gh]
        fp = [i["map"]["fp"] for i in s1]
        L += ["## Sample 1 (uniform), against the numbers in the paper", "",
              "| Quantity | True system | Kuptsov et al. | NLD-Lab Euler map |", "|---|---|---|---|",
              f"| Bautin point lam | 0 | -0.27 | {_ms(ghx)} |",
              f"| Bautin point mu | 0 | 2.5 | {_ms(ghy)} |",
              f"| Bautin found (seeds) | yes | yes | {sum(1 for g in gh if g)} of {len(gh)} |",
              f"| Fixed point x at mu=4, lam=-1.78 | 0 | 0.0167 | {_ms([f['x'][0] if f else None for f in fp])} |",
              f"| Fixed point y | 0 | 0.0044 | {_ms([f['x'][1] if f else None for f in fp])} |",
              f"| Its multiplier modulus | {res['true_fp_mod']:.5f} | 0.9910 | "
              f"{_ms([f['mod'] if f else None for f in fp], '{:.5f}')} |",
              f"| Fixed points found in [-15,15] x [-90,90] | 1 | 5 | {_ms([i['map']['n_fp_wide'] for i in s1], '{:.1f}')} |",
              "", "Paper's Bautin point is 0.42 of the parameter box away from the true one "
              "(the same normalised distance our scorecard calls gh_err).", ""]
    L += ["## Every sample, NLD-Lab's scorecard", "",
          "Errors are fractions of the parameter range (scorecard units). 'Replicates' uses the default 5% tolerances.", "",
          "| Sample | What the paper reports | Hopf err | Bautin err | Fold-of-cycles err | Fold found | Replicates |",
          "|---|---|---|---|---|---|---|"]
    for key in SAMPLES:
        if key not in by:
            continue
        rs = by[key]
        sc = [r["score"] for r in rs]
        L.append(f"| {key} ({SAMPLES[key]['label']}) | {PAPER_SAYS[key]} | {_ms([s.get('hopf_err_rel') for s in sc])} | "
                 f"{_ms([s.get('gh_err') for s in sc])} | {_ms([s.get('lpc_err_rel') for s in sc])} | "
                 f"{_ms([s.get('lpc_found') for s in sc], '{:.0%}')} | {sum(bool(s.get('replicates')) for s in sc)} of {len(sc)} |")
    L += ["", "## Run by run", ""]
    for rid, info in sorted(res["runs"].items(), key=lambda kv: int(kv[0])):
        s, m = info["score"], info["map"]
        L.append(f"- run {rid}, sample {info['sample']}, seed {info['seed']}: Bautin {s.get('gh_learned') or 'not found'}; "
                 f"fixed point {m['fp']['x'] if m['fp'] else '–'} (|mult| {m['fp']['mod']:.5f})" if m["fp"] else
                 f"- run {rid}, sample {info['sample']}, seed {info['seed']}: no fixed point found")
        if s.get("fails"):
            L.append(f"    - fails: {'; '.join(s['fails'])}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="runs")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--samples", default="1,2", help="any of 1,2,3a,3b,3c (3a integrates 1000 time units per chunk: slow)")
    ap.add_argument("--quick", action="store_true", help="200 epochs instead of 1000")
    ap.add_argument("--n-train", type=int, default=100_000, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    run(a.root, 200 if a.quick else a.epochs, [int(s) for s in a.seeds.split(",")],
        [s.strip() for s in a.samples.split(",")], a.n_train)
    return 0


if __name__ == "__main__":
    sys.exit(main())
