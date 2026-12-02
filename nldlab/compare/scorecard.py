"""Replication scorecard: does a trained model have the true system's bifurcation structure?

The same analyses run on the true system and on each learned system, then the
results are compared number by number:

  hopf_err          mean |p1 error| of the Hopf (or Neimark-Sacker) curve, over p2 slices
  hopf_found        share of true Hopf points the model reproduces
  hopf_extra        Hopf points the model has and the true system does not
  type_agree        share of matched Hopf points with the right criticality (super/sub)
  gh_err            distance between Bautin points, in units of the parameter ranges
  lpc_err           mean |p1 error| of the fold-of-cycles curve, over p2 slices
  lpc_found         share of true fold-of-cycles points reproduced
  stability_agree   share of a parameter grid where the equilibrium's stability matches
  extra_fixed       mean number of fixed points the model has beyond the true ones
                    (in a box 1.5 times the region; Kuptsov et al. found such points)
  prob_mae          mean |difference| of the convergence-probability charts (optional)

A model "replicates" the system when every metric passes its threshold
(``THRESHOLDS``; errors are relative to the p1 range).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from ..analysis.basins import equilibrium_probability_chart
from ..analysis.continuation import bifurcation_diagram_1d
from ..analysis.cycles import cycle_fold_curve
from ..analysis.equilibria import analyse_point, find_equilibria, newton
from ..analysis.two_param import two_parameter_scan

THRESHOLDS = {
    "hopf_err_rel": 0.05,      # Hopf curve error below 5% of the p1 range
    "hopf_found": 0.95,
    "type_agree": 0.95,
    "gh_err": 0.05,            # Bautin point within 5% of the ranges
    "lpc_err_rel": 0.05,
    "lpc_found": 0.9,
    "stability_agree": 0.95,
    "extra_fixed": 0.0,
}


@dataclass
class Curves:
    name: str
    p1: str
    p2: str
    hopf: list = field(default_factory=list)      # (p2, p1, l1)
    lp: list = field(default_factory=list)        # (p2, p1)
    gh: list = field(default_factory=list)        # (p1, p2)
    bt: list = field(default_factory=list)
    lpc: list = field(default_factory=list)       # (p2, p1)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


def _offset_grid(rng, n):
    """Evenly spaced points, nudged off round values so none sits exactly on a bifurcation."""
    g = np.linspace(rng[0], rng[1], n)
    g[1:-1] += 0.0137 * (rng[1] - rng[0]) / max(n - 1, 1)
    return g


def bifurcation_curves(system, p1, p2, p2_values, p1_range=None, lpc_p2_values=None, center=None,
                       params=None, name=None) -> Curves:
    """Hopf, fold and fold-of-cycles curves plus codimension-2 points of one system."""
    r = two_parameter_scan(system, p1, p2, p1_range, p2_values, params=params)
    c = Curves(name or system.name, p1, p2)
    for v, pts in zip(r.p2_values, r.points):
        for s in pts:
            if s.kind == "H":
                c.hopf.append((float(v), float(s.p), float(s.data.get("l1", np.nan))))
            elif s.kind == "LP":
                c.lp.append((float(v), float(s.p)))
    c.gh = [(cc.p1, cc.p2) for cc in r.codim2 if cc.kind == "GH"]
    c.bt = [(cc.p1, cc.p2) for cc in r.codim2 if cc.kind == "BT"]
    if lpc_p2_values is not None and system.n == 2:
        try:
            hopf = {"p1": [h[1] for h in c.hopf], "p2": [h[0] for h in c.hopf]}
            lpc = cycle_fold_curve(system, p1, p2, lpc_p2_values, params, p1_range, center, hopf=hopf)
            c.lpc = [(float(a), float(b)) for a, b in zip(lpc["p2"], lpc["p1"])]
        except Exception as exc:  # noqa: BLE001 - a learned model may defeat the cycle finder
            c.lpc = []
            print(f"  fold-of-cycles curve failed for {c.name}: {exc}")
    return c


def _match_by_slice(true_pts, learned_pts, tol):
    """Pair points slice by slice (same p2), nearest p1 within tol. Returns pairs, n_true, n_extra."""
    by = {}
    for p in learned_pts:
        by.setdefault(round(p[0], 10), []).append(p)
    pairs, used = [], set()
    for t in true_pts:
        cands = [(abs(lp[1] - t[1]), i, lp) for i, lp in enumerate(by.get(round(t[0], 10), []))
                 if (round(t[0], 10), i) not in used]
        if cands:
            d, i, lp = min(cands)
            if d <= tol:
                pairs.append((t, lp))
                used.add((round(t[0], 10), i))
    n_extra = sum(len(v) for v in by.values()) - len(used)
    return pairs, len(true_pts), n_extra


def compare_curves(truth: Curves, learned: Curves, p1_range, p2_range) -> dict:
    w1 = float(p1_range[1] - p1_range[0])
    w2 = float(p2_range[1] - p2_range[0])
    out = {}
    pairs, n_true, extra = _match_by_slice(truth.hopf, learned.hopf, 0.25 * w1)
    errs = [abs(a[1] - b[1]) for a, b in pairs]
    out["hopf_err"] = float(np.mean(errs)) if errs else float("nan")
    out["hopf_err_max"] = float(np.max(errs)) if errs else float("nan")
    out["hopf_err_rel"] = out["hopf_err"] / w1
    out["hopf_found"] = len(pairs) / n_true if n_true else float("nan")
    out["hopf_extra"] = int(extra)
    typed = [(a, b) for a, b in pairs if np.isfinite(a[2]) and np.isfinite(b[2]) and abs(a[2]) > 1e-9]
    out["type_agree"] = float(np.mean([np.sign(a[2]) == np.sign(b[2]) for a, b in typed])) if typed else float("nan")
    if truth.gh:
        if learned.gh:
            d = min(np.hypot((g[0] - t[0]) / w1, (g[1] - t[1]) / w2) for t in truth.gh for g in learned.gh)
            out["gh_err"] = float(d)
        else:
            out["gh_err"] = float("inf")
        out["gh_learned"] = [list(map(float, g)) for g in learned.gh]
    if truth.lpc:
        pairs, n_true, _ = _match_by_slice(truth.lpc, learned.lpc, 0.25 * w1)
        errs = [abs(a[1] - b[1]) for a, b in pairs]
        out["lpc_err"] = float(np.mean(errs)) if errs else float("nan")
        out["lpc_err_rel"] = out["lpc_err"] / w1 if errs else float("nan")
        out["lpc_found"] = len(pairs) / n_true if n_true else float("nan")
        # A fold of cycles that lies closer to the Hopf curve than the tolerance on its position
        # (lpc_err_rel) cannot be told apart from the Hopf point itself. Missing such a point
        # (it happens next to a Bautin point, where the fold of cycles is born) is not counted
        # against a model; the raw share is kept as lpc_found_all.
        tol = THRESHOLDS["lpc_err_rel"] * w1
        hs = sorted((h[0], h[1]) for h in truth.hopf)

        def near_hopf(t):
            if len(hs) < 2 or not (hs[0][0] <= t[0] <= hs[-1][0]):
                return False
            return abs(t[1] - float(np.interp(t[0], [h[0] for h in hs], [h[1] for h in hs]))) <= tol
        resolvable = [t for t in truth.lpc if not near_hopf(t)]
        if len(resolvable) < len(truth.lpc):
            found = {(round(a[0], 10), round(a[1], 10)) for a, _ in pairs}
            hit = sum((round(t[0], 10), round(t[1], 10)) in found for t in resolvable)
            out["lpc_found_all"] = out["lpc_found"]
            out["lpc_found"] = hit / len(resolvable) if resolvable else float("nan")
            out["lpc_near_hopf"] = len(truth.lpc) - len(resolvable)
    return out


def stability_agreement(true_sys, learned_sys, p1, p1_values, p2, p2_values, params=None) -> dict:
    """Compare the stability of each true equilibrium with the model's nearest fixed point."""
    base_t = true_sys.param_dict(params)
    agree, total, missing = 0, 0, 0
    for a in p1_values:
        for b in p2_values:
            pt = dict(base_t, **{p1: float(a), p2: float(b)})
            pl = {p1: float(a), p2: float(b)}
            for eq in find_equilibria(true_sys, pt, n_starts=20):
                total += 1
                x, ok = newton(learned_sys, eq.x, pl)
                if not ok or np.linalg.norm(x - eq.x) > 0.05 * (1 + np.linalg.norm(eq.x)) + 0.05:
                    missing += 1
                    continue
                agree += analyse_point(learned_sys, x, pl).stable == eq.stable
    return {"stability_agree": agree / total if total else float("nan"),
            "fixed_missing": missing / total if total else float("nan")}


def extra_fixed_points(true_sys, learned_sys, p1, p2, samples, params=None, box=1.5) -> float:
    """Mean number of fixed points the model has beyond the true count, in a box ``box`` x the region."""
    base_t = true_sys.param_dict(params)
    extras = []
    for a, b in samples:
        nt = len(find_equilibria(true_sys, dict(base_t, **{p1: a, p2: b}), n_starts=60, region_scale=box))
        nl = len(find_equilibria(learned_sys, {p1: a, p2: b}, n_starts=200, region_scale=box))
        extras.append(max(nl - nt, 0))
    return float(np.mean(extras))


def learned_probability_chart(learned_sys, p1, p1_values, p2, p2_values, n_samples=300, t_end=30.0,
                              target=None, tol=None, seed=0, device="auto", chunk=200_000) -> np.ndarray:
    """Probability chart for a learned model, iterating its own step (GPU if available)."""
    import torch

    from ..training.trainer import pick_device

    dev = pick_device(device)
    model = learned_sys.model.float().to(dev)
    rng = np.random.default_rng(seed)
    lo, hi = learned_sys.region_box()
    target = np.zeros(learned_sys.n) if target is None else np.asarray(target, float)
    if tol is None:
        tol = 1e-2 * float(np.linalg.norm(hi - lo))
    P1, P2 = np.meshgrid(np.asarray(p1_values, float), np.asarray(p2_values, float))
    n_cells = P1.size
    X0 = lo + (hi - lo) * rng.random((n_cells * n_samples, learned_sys.n))
    names = learned_sys.vary
    Pall = np.zeros((n_cells * n_samples, len(names)))
    Pall[:, names.index(p1)] = np.repeat(P1.ravel(), n_samples)
    Pall[:, names.index(p2)] = np.repeat(P2.ravel(), n_samples)
    steps = int(round(t_end / learned_sys.dt))
    r_esc = 10 * float(np.linalg.norm(hi - lo))
    hit = np.zeros(len(X0), dtype=bool)
    with torch.no_grad():
        for s in range(0, len(X0), chunk):
            X = torch.tensor(X0[s:s + chunk], dtype=torch.float32, device=dev)
            P = torch.tensor(Pall[s:s + chunk], dtype=torch.float32, device=dev)
            alive = torch.ones(len(X), dtype=torch.bool, device=dev)
            for _ in range(steps):
                Xn = model.step(X, P)
                bad = ~torch.isfinite(Xn).all(1) | (Xn.norm(dim=1) > r_esc)
                alive &= ~bad
                X = torch.where(alive[:, None], Xn, X)
            d = (X - torch.tensor(target, dtype=torch.float32, device=dev)).norm(dim=1)
            hit[s:s + chunk] = ((d < tol) & alive).cpu().numpy()
    learned_sys.model.double().cpu()
    return hit.reshape(n_cells, n_samples).mean(axis=1).reshape(P1.shape)


def verdict(metrics: dict, thresholds: dict = THRESHOLDS) -> tuple[bool, list[str]]:
    """Whether every available metric passes; returns (passed, list of failures)."""
    fails = []
    for k, thr in thresholds.items():
        v = metrics.get(k)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        lower_is_better = k.endswith(("err", "err_rel")) or k in ("extra_fixed", "special_extra")
        ok = v <= thr if lower_is_better else v >= thr
        if not ok:
            fails.append(f"{k}={v:.3g} ({'<=' if lower_is_better else '>='} {thr})")
    return not fails, fails


def scorecard(
    true_sys,
    learned: dict,
    p1: str,
    p2: str,
    p2_values,
    p1_range=None,
    lpc_p2_values=None,
    stability_grid: int = 9,
    fixed_samples: int = 6,
    probability: dict | None = None,
    center=None,
    params=None,
    verbose: bool = True,
    truth_override: dict | None = None,
) -> dict:
    """Run every comparison for each learned system. ``learned`` maps names to systems.

    ``truth_override``: the system's ground truth from AUTO-07p (``nldlab.truth``); it replaces the computed
    true Hopf positions, fold-of-cycles curve and codimension-2 points.

    ``probability``: optional dict(p1_values=..., p2_values=..., n_samples=..., t_end=...)
    to also compare convergence-probability charts (slow on CPU).
    """
    p1_range = tuple(p1_range or true_sys.param_ranges[p1])
    p2_range = (float(np.min(p2_values)), float(np.max(p2_values)))
    log = print if verbose else (lambda *a, **k: None)
    log(f"Ground truth: {true_sys.name}")
    truth = bifurcation_curves(true_sys, p1, p2, p2_values, p1_range, lpc_p2_values, center, params, "truth")
    truth_source = "NLD-Lab engine"
    if truth_override:
        from ..truth import apply_to_curves
        notes = apply_to_curves(truth, truth_override, p1_range, lpc_p2_values)
        truth_source = f"{truth_override.get('tool', 'AUTO-07p')} ground truth" + (f" ({'; '.join(notes)})" if notes else "")
        log(f"  truth: {truth_source}")
    log(f"  {len(truth.hopf)} Hopf points, GH {truth.gh}, {len(truth.lpc)} fold-of-cycles points")
    grid1 = _offset_grid(p1_range, stability_grid)
    grid2 = _offset_grid(p2_range, stability_grid)
    rng = np.random.default_rng(0)
    samples = [(float(rng.uniform(*p1_range)), float(rng.uniform(*p2_range))) for _ in range(fixed_samples)]
    prob_truth = None
    if probability:
        prob_truth = equilibrium_probability_chart(true_sys, p1, probability["p1_values"], p2, probability["p2_values"],
                                                   params=params, n_samples=probability.get("n_samples", 200),
                                                   t_end=probability.get("t_end", 30.0))
    results = {"truth": truth.to_dict(), "models": {}, "thresholds": THRESHOLDS, "truth_source": truth_source}
    for name, ls in learned.items():
        log(f"Model: {name}")
        cur = bifurcation_curves(ls, p1, p2, p2_values, p1_range, lpc_p2_values, center, None, name)
        m = compare_curves(truth, cur, p1_range, p2_range)
        m.update(stability_agreement(true_sys, ls, p1, grid1, p2, grid2, params))
        m["extra_fixed"] = extra_fixed_points(true_sys, ls, p1, p2, samples, params)
        if probability and hasattr(ls, "model"):
            pl = learned_probability_chart(ls, p1, probability["p1_values"], p2, probability["p2_values"],
                                           n_samples=probability.get("n_samples", 200),
                                           t_end=probability.get("t_end", 30.0))
            m["prob_mae"] = float(np.mean(np.abs(pl - prob_truth)))
            results.setdefault("prob", {})[name] = pl.tolist()
        passed, fails = verdict(m)
        m["replicates"] = passed
        m["fails"] = fails
        results["models"][name] = {"metrics": m, "curves": cur.to_dict()}
        log("  " + ", ".join(f"{k}={v:.3g}" for k, v in m.items() if isinstance(v, float)))
        log(f"  replicates: {passed}" + ("" if passed else f" ({'; '.join(fails)})"))
    if prob_truth is not None:
        results.setdefault("prob", {})["truth"] = prob_truth.tolist()
    return results


def save_scorecard(results: dict, path) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1, default=default)


def scorecard_table(results: dict, extra: dict | None = None) -> str:
    """Plain-text table, one row per model."""
    cols = [("hopf_err", "Hopf err"), ("hopf_found", "found"), ("type_agree", "type ok"), ("gh_err", "GH err"),
            ("lpc_err", "LPC err"), ("lpc_found", "LPC found"), ("stability_agree", "stab ok"),
            ("extra_fixed", "extra FP"), ("prob_mae", "prob MAE")]
    head = f"{'model':<16}" + "".join(f"{h:>10}" for _, h in cols) + "  replicates"
    lines = [head, "-" * len(head)]
    for name, r in results["models"].items():
        m = r["metrics"]
        row = f"{name:<16}"
        for k, _ in cols:
            v = m.get(k, float("nan"))
            row += f"{v:>10.3g}" if isinstance(v, (int, float)) else f"{'-':>10}"
        lines.append(row + f"  {'yes' if m.get('replicates') else 'no'}")
    return "\n".join(lines)


# ------------------------------------------------------------------ one parameter
THRESHOLDS_1D = {"special_err_rel": 0.05, "special_found": 0.95, "special_extra": 0, "type_agree": 0.95,
                 "stability_agree": 0.95, "extra_fixed": 0.0}


def scorecard_1d(true_sys, learned: dict, p: str, p_range, params=None, grid: int = 21, samples: int = 5,
                 verbose: bool = True) -> dict:
    """Scorecard for models with one varied parameter: folds, branch points and Hopf points along p."""
    log = print if verbose else (lambda *a, **k: None)
    w = float(p_range[1] - p_range[0])
    base = true_sys.param_dict(params)
    dtrue = bifurcation_diagram_1d(true_sys, p, p_range, base)
    truth = [(s.kind, s.p, s.data.get("l1", np.nan)) for s in dtrue.special]
    log(f"Ground truth: {dtrue.summary()}")
    pv = _offset_grid(p_range, grid)
    results = {"truth": {"param": p, "points": truth}, "models": {}, "thresholds": THRESHOLDS_1D,
               "_diagrams": {"truth": dtrue}}
    for name, ls in learned.items():
        d = bifurcation_diagram_1d(ls, p, p_range)
        results["_diagrams"][name] = d
        pts = [(s.kind, s.p, s.data.get("l1", np.nan)) for s in d.special]
        used, errs, typed = set(), [], []
        for k, tp, tl1 in truth:
            cands = [(abs(lp - tp), i) for i, (lk, lp, _) in enumerate(pts) if lk == k and i not in used]
            if cands and min(cands)[0] <= 0.25 * w:
                dist, i = min(cands)
                used.add(i)
                errs.append(dist)
                if k == "H" and np.isfinite(tl1) and np.isfinite(pts[i][2]):
                    typed.append(np.sign(tl1) == np.sign(pts[i][2]))
        agree = total = 0
        for v in pv:
            for eq in find_equilibria(true_sys, dict(base, **{p: float(v)}), n_starts=20):
                total += 1
                x, ok = newton(ls, eq.x, {p: float(v)})
                if ok and np.linalg.norm(x - eq.x) <= 0.05 * (1 + np.linalg.norm(eq.x)) + 0.05:
                    agree += analyse_point(ls, x, {p: float(v)}).stable == eq.stable
        extras = []
        for v in np.unique(np.concatenate([np.linspace(*p_range, max(samples, grid)),
                                           [lp for _, lp, _ in pts]])):    # also where the model has extra folds
            nt = len(find_equilibria(true_sys, dict(base, **{p: float(v)}), n_starts=60, region_scale=1.5))
            nl = len(find_equilibria(ls, {p: float(v)}, n_starts=200, region_scale=1.5))
            extras.append(max(nl - nt, 0))
        m = {
            "special_err": float(np.mean(errs)) if errs else float("nan"),
            "special_err_rel": float(np.mean(errs)) / w if errs else float("nan"),
            "special_found": len(errs) / len(truth) if truth else float("nan"),
            "special_extra": len(pts) - len(used),
            "type_agree": float(np.mean(typed)) if typed else float("nan"),
            "stability_agree": agree / total if total else float("nan"),
            "extra_fixed": float(np.mean(extras)),
        }
        passed, fails = verdict(m, THRESHOLDS_1D)
        m["replicates"], m["fails"] = passed, fails
        results["models"][name] = {"metrics": m, "points": pts}
        log(f"Model {name}: " + ", ".join(f"{k}={v:.3g}" for k, v in m.items() if isinstance(v, float)))
    return results


def scorecard_1d_table(results: dict) -> str:
    cols = [("special_err", "point err"), ("special_found", "found"), ("special_extra", "extra"),
            ("type_agree", "type ok"), ("stability_agree", "stab ok"), ("extra_fixed", "extra FP")]
    head = f"{'model':<16}" + "".join(f"{h:>10}" for _, h in cols) + "  replicates"
    lines = [head, "-" * len(head)]
    for name, r in results["models"].items():
        m = r["metrics"]
        cells = "".join(f"{'-':>10}" if not np.isfinite(m.get(k, np.nan)) else f"{m[k]:>10.3g}" for k, _ in cols)
        lines.append(f"{name:<16}" + cells + f"  {'yes' if m.get('replicates') else 'no'}"
                     + ("" if m.get("replicates") else f"  ({'; '.join(m.get('fails', []))})"))
    lines.append("")
    lines.append("- : does not apply (e.g. 'type ok' compares Hopf criticality; there is no Hopf point here)")
    return "\n".join(lines)
