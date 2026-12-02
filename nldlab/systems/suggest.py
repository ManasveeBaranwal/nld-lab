"""Sensible parameter ranges and a region of states, found by exploring the system rather than guessed.

    suggest_region(system)          box that contains the equilibria and where trajectories actually go
    suggest_ranges(system, region)  for each parameter, a range that contains the values where the
                                    equilibria change (number or stability), or a window around its value
"""
from __future__ import annotations

import numpy as np

from .system import ODESystem


def _nice(x: float, up: bool) -> float:
    """Round outwards to two significant digits."""
    if x == 0 or not np.isfinite(x):
        return 0.0
    mag = 10 ** (np.floor(np.log10(abs(x))) - 1)
    return float(f"{(np.ceil if up else np.floor)(x / mag) * mag:.6g}")


def _with(system: ODESystem, **changes) -> ODESystem:
    d = system.to_dict()
    for k, v in changes.items():
        d[k] = v
    return ODESystem.from_dict(d)


def suggest_region(system: ODESystem, ranges: dict | None = None, n: int = 400, t_end: float = 30.0,
                   seed: int = 0) -> dict[str, tuple[float, float]]:
    """A box around the equilibria and the bulk of where trajectories go, over the whole parameter ranges
    (each trajectory gets random parameter values from the ranges). Escaping trajectories are ignored."""
    from ..analysis import find_equilibria
    from ..analysis.basins import _f_batch, suggest_dt

    ranges = {p: r for p, r in (ranges or {}).items() if p in system.params}
    rng = np.random.default_rng(seed)
    names = system.param_names
    base = system.param_vector()
    P = np.repeat(base[:, None], n, axis=1)
    for p, (a, b) in ranges.items():
        P[names.index(p)] = rng.uniform(a, b, n)
    samples = [dict(system.params)] + [
        {**system.params, **{p: float(rng.uniform(a, b)) for p, (a, b) in ranges.items()}} for _ in range(6)]
    wide = _with(system, region={s: (-10.0, 10.0) for s in system.states})
    eqs = []
    for prm in samples:
        try:
            eqs += [e.x for e in find_equilibria(wide, prm, n_starts=60) if np.all(np.isfinite(e.x))]
        except Exception:  # noqa: BLE001
            pass
    scale = max([1.0] + [float(np.max(np.abs(x))) * 2 for x in eqs])
    start = _with(system, region={s: (-scale, scale) for s in system.states})
    X = rng.uniform(-scale, scale, (system.n, n))
    dt = min(suggest_dt(start, P.T), 0.05)
    r_escape = 50 * scale
    pts = [(np.arange(n), X.copy())]
    alive = np.ones(n, dtype=bool)
    every = max(1, int(0.2 / dt))
    with np.errstate(all="ignore"):
        for k in range(int(t_end / dt)):
            idx = np.flatnonzero(alive)
            Xl, Pl = X[:, idx], P[:, idx]
            k1 = _f_batch(system, Xl, Pl)
            k2 = _f_batch(system, Xl + 0.5 * dt * k1, Pl)
            k3 = _f_batch(system, Xl + 0.5 * dt * k2, Pl)
            k4 = _f_batch(system, Xl + dt * k3, Pl)
            Xn = Xl + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = ~np.isfinite(Xn).all(axis=0) | (np.abs(Xn).max(axis=0) > r_escape)
            alive[idx[bad]] = False
            X[:, idx[~bad]] = Xn[:, ~bad]
            if k % every == 0 and alive.any():
                pts.append((np.flatnonzero(alive), X[:, alive].copy()))
            if not alive.any():
                break
    # only trajectories that stay bounded to the end: escaping ones say nothing about where the dynamics live
    keep = alive if alive.sum() >= max(10, n // 20) else np.ones(n, dtype=bool)
    Q = np.concatenate([Xs[:, keep[idx]] for idx, Xs in pts], axis=1)
    lo, hi = np.percentile(Q, 1, axis=1), np.percentile(Q, 99, axis=1)
    for x in eqs:
        lo, hi = np.minimum(lo, x), np.maximum(hi, x)
    span = np.maximum(hi - lo, 1e-3 * max(1.0, scale))
    lo, hi = lo - 0.15 * span, hi + 0.15 * span
    return {s: (_nice(a, False), _nice(b, True)) for s, a, b in zip(system.states, lo, hi)}


def _signature(system, params):
    from ..analysis import find_equilibria
    eqs = find_equilibria(system, params, n_starts=40)
    return len(eqs), sum(e.stable for e in eqs)


def _span(v: float, changes: list[float]) -> tuple[float, float]:
    s = max(1.0, abs(v))
    a, b = min(changes + [v]), max(changes + [v])
    pad = max(0.15 * (b - a), 0.25 * s)
    lo, hi = a - pad, b + pad
    if a > 0 and lo < 0:            # nothing happens at or below zero: stay on the default's side
        lo = 0.0
    if b < 0 and hi > 0:
        hi = 0.0
    return _nice(lo, False), _nice(hi, True)


def suggest_ranges(system: ODESystem, region: dict | None = None, n: int = 41, exact: bool = True) -> dict[str, dict]:
    """For each parameter: {'range', 'reason', 'changes', 'source', 'criticals'}.

    First from the exact analysis (bifurcation conditions solved for each parameter, see
    nldlab.analysis.critical): the range contains every critical value, and the reason is the condition.
    Parameters the exact analysis says nothing about are scanned numerically for changes in the equilibria."""
    out = {}
    if exact:
        from ..analysis.critical import critical_values
        crit = critical_values(system)["criticals"]
        for p, v in system.params.items():
            cs = [c for c in crit if c.param == p]
            if v != 0 and any(np.sign(c.value) == np.sign(v) for c in cs):     # mirror solutions, e.g. A = -0.71
                cs = [c for c in cs if np.sign(c.value) != -np.sign(v)]
            if cs:
                out[p] = {"range": _span(v, [c.value for c in cs]), "changes": [c.value for c in cs],
                          "reason": "; ".join(c.text() for c in cs), "criticals": cs,
                          "source": "exact" if all(c.source == "exact" for c in cs) else "exact and normal form"}
    system = _with(system, region=region or (system.region or {s: (-10.0, 10.0) for s in system.states}))
    for p, v in system.params.items():
        if p in out:
            continue
        s = max(1.0, abs(v))
        near = np.linspace(v - 5 * s, v + 5 * s, n)
        far = s * np.geomspace(6, 60, 8)
        vals = np.sort(np.concatenate([v - far[::-1], near, v + far]))
        vals = vals + 0.0137 * (near[1] - near[0])          # never sample exactly at special values such as 0
        sigs = []
        for x in vals:
            try:
                sigs.append(_signature(system, {**system.params, p: float(x)}))
            except Exception:  # noqa: BLE001
                sigs.append(None)
        changes = []
        for i in range(len(vals) - 1):
            if sigs[i] is None or sigs[i + 1] is None or sigs[i] == sigs[i + 1]:
                continue
            a, b, sa = vals[i], vals[i + 1], sigs[i]
            for _ in range(8):                      # bisection: locate the change to 1/256 of a grid step
                m = 0.5 * (a + b)
                try:
                    sm = _signature(system, {**system.params, p: float(m)})
                except Exception:  # noqa: BLE001
                    break
                a, b = (m, b) if sm == sa else (a, m)
            c = 0.5 * (a + b)
            changes.append(0.0 if abs(c) < 1e-3 * s else c)
        merged = []
        for c in sorted(changes):
            if not merged or abs(c - merged[-1]) > 1e-2 * s:
                merged.append(c)
        changes = merged
        if changes:
            where = ", ".join(f"{c:.2g}" for c in changes[:4])
            out[p] = {"range": _span(v, changes), "changes": changes, "source": "numerical scan", "criticals": [],
                      "reason": f"numerical scan: the equilibria change near {p} = {where}"}
        else:
            out[p] = {"range": (_nice(v - s, False), _nice(v + s, True)), "changes": [], "source": "none",
                      "criticals": [],
                      "reason": f"no bifurcation of the equilibria found for {p} between {vals[0]:.2g} and "
                                f"{vals[-1]:.2g}: a window around its value"}
    return out
