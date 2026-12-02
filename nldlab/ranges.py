"""Better parameter ranges after an analysis.

When part of a parameter range has no equilibrium at all, nothing happens there: in a planar system there can be
no limit cycle either (every cycle surrounds an equilibrium), and trajectories just run away. Such a stretch wastes
training data and scorecard slices. The suggestion keeps every feature that was found - folds (limit points),
Hopf points, limit cycles, Bautin / Bogdanov-Takens / cusp points, the Hopf, fold and fold-of-cycles curves, and
AUTO-07p's ground truth - with a margin, and drops the empty stretch.
"""
from __future__ import annotations

import numpy as np

from .analysis.firstlook import _nice

EMPTY_SHARE = 0.05          # suggest only when more than 5% of a range has no equilibrium


def _covered(branches, lo, hi) -> list[tuple[float, float]]:
    """The parts of [lo, hi] where some equilibrium branch exists (merged intervals)."""
    iv = sorted((max(lo, float(np.min(b["p"]))), min(hi, float(np.max(b["p"])))) for b in branches if len(b.get("p", [])))
    out = []
    for a, b in iv:
        if b < a:
            continue
        if out and a <= out[-1][1] + 1e-9 * (hi - lo):
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _gaps(cov, lo, hi, w):
    gaps, x = [], lo
    for a, b in cov:
        if a - x > 1e-3 * w:
            gaps.append([x, a])
        x = max(x, b)
    if hi - x > 1e-3 * w:
        gaps.append([x, hi])
    return gaps


def _features(p: str, fig: dict, truth: dict | None) -> list[float]:
    """Every parameter value of p at which something was found."""
    vals = []
    one = (fig.get("one_param") or {}).get(p) or {}
    vals += [s["p"] for s in one.get("special", [])]
    vals += [c["p"] for c in one.get("cycles", [])]
    two = fig.get("two_param") or {}
    for role in ("p1", "p2"):
        if two.get(role) != p:
            continue
        vals += [c[role] for c in two.get("codim2", [])]
        for c in list((two.get("curves") or {}).values()) + [two.get("lpc")]:
            if c and len(c.get(role) or []):
                vals += [float(np.min(c[role])), float(np.max(c[role]))]
    if truth:
        for r in truth.get("points", []):
            where, v = r["where"].split(", "), r.get("value")
            if v is None or p not in where:
                continue
            vals.append(float(v[where.index(p)]) if isinstance(v, list) else float(v))
        vary = truth.get("vary") or []
        for c in (truth.get("curves") or {}).values():
            if c and p in vary[:2]:
                key = "p1" if vary.index(p) == 0 else "p2"
                if len(c.get(key) or []):
                    vals += [float(np.min(c[key])), float(np.max(c[key]))]
    return [float(v) for v in vals if v is not None and np.isfinite(v)]


def suggest(system, fig: dict, truth: dict | None = None) -> dict:
    """{"ranges": {p: [lo, hi]}, "why": {p: text}, "empty": {p: [[a, b], ...]}} for the parameters whose range has
    a stretch without equilibria; empty when the ranges are fine."""
    out = {"ranges": {}, "why": {}, "empty": {}, "found": {}, "share": {}}
    for p, rng in (system.param_ranges or {}).items():
        one = (fig.get("one_param") or {}).get(p)
        if not one or not one.get("branches"):
            continue
        lo, hi = map(float, rng)
        w = hi - lo
        if w <= 0:
            continue
        cov = _covered(one["branches"], lo, hi)
        gaps = _gaps(cov, lo, hi, w)
        empty = sum(b - a for a, b in gaps)
        if not cov or empty / w <= EMPTY_SHARE:
            continue
        feats = [v for v in _features(p, fig, truth) if lo - 1e-9 <= v <= hi + 1e-9]
        c_lo, c_hi = cov[0][0], cov[-1][1]
        f_lo, f_hi = (min(feats), max(feats)) if feats else (c_lo, c_hi)
        span = max(f_hi - f_lo, 0.05 * w)
        m = max(0.1 * span, 0.03 * w)
        # cut only a side that has no equilibrium (where equilibria exist the dynamics is still worth training on);
        # keep a small margin of the empty side, to show where the equilibria appear
        a = max(lo, min(f_lo, c_lo) - m) if c_lo > lo + 1e-3 * w else lo
        b = min(hi, max(f_hi, c_hi) + m) if c_hi < hi - 1e-3 * w else hi
        a, b = _nice(a, False) if a != lo else lo, _nice(b, True) if b != hi else hi
        a, b = max(lo, a), min(hi, b)
        if b - a >= 0.97 * w or b <= a:
            continue
        out["ranges"][p] = [a, b]
        out["empty"][p] = gaps
        out["found"][p] = [f_lo, f_hi]
        out["share"][p] = round(100 * empty / w)
        f = lambda v: f"{0.0 if abs(v) < 1e-9 * w else v:.3g}"  # noqa: E731 - no 6e-28 for a zero
        where = " and ".join(f"{f(g[0])} to {f(g[1])}" for g in gaps)
        out["why"][p] = (f"no equilibrium for {p} from {where} ({100 * empty / w:.0f}% of the range): nothing happens there, "
                         f"not even limit cycles. Everything found (folds, Hopf points, limit cycles, codimension-2 points, "
                         f"curves) lies between {f(f_lo)} and {f(f_hi)}.")
    return out
