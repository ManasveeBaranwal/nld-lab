"""Limit cycles of planar systems via a Poincare return map.

For a 2D system with an equilibrium ``center`` surrounded by cycles, a ray from
the centre is a Poincare section. The return map P(r) follows the trajectory
from distance r along the ray until it has turned once around the centre. The
winding angle is integrated with the state, so the method works for either
direction of rotation.

Cycles are the roots of D(r) = P(r) - r: stable and unstable cycles alike,
since no long-time simulation is needed. The multiplier P'(r) gives stability.
A fold of cycles (saddle-node of cycles, LPC) is where two roots merge.

General n-dimensional periodic-orbit continuation (collocation) is planned for v0.2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from ..systems.system import ODESystem, ParamsLike
from .equilibria import find_equilibria


@dataclass
class Cycle:
    r: float
    period: float
    multiplier: float
    stable: bool
    x_min: np.ndarray
    x_max: np.ndarray
    start: np.ndarray
    params: dict[str, float]

    def __repr__(self) -> str:
        kind = "stable" if self.stable else "unstable"
        return (
            f"Cycle({kind}, r={self.r:.5g}, period={self.period:.5g}, multiplier={self.multiplier:.4g}, "
            f"x range {np.round(self.x_min, 3)}..{np.round(self.x_max, 3)})"
        )


class ReturnMap:
    """P(r) for a planar system at fixed parameters."""

    def __init__(self, system: ODESystem, params: ParamsLike = None, center=None, ray=(1.0, 0.0),
                 r_escape: float | None = None, t_max: float | None = None, rtol: float = 1e-10):
        if system.n != 2:
            raise ValueError("Return-map cycle detection is for planar (2D) systems.")
        self.system = system
        self.P = system.param_vector(params)
        self.params = system.param_dict(params)
        if center is None:
            center = default_center(system, params)
        self.c = np.asarray(center, dtype=float)
        e = np.asarray(ray, dtype=float)
        self.e = e / np.linalg.norm(e)
        lo, hi = system.region_box()
        self.r_escape = r_escape if r_escape is not None else 10 * float(np.linalg.norm(hi - lo))
        if t_max is None:
            ev = np.linalg.eigvals(system.jac(self.c, self.P))
            w = float(np.max(np.abs(ev.imag))) if np.any(np.abs(ev.imag) > 1e-9) else 0.0
            t_max = 200 * 2 * np.pi / w if w > 0 else 1e3
        self.t_max = t_max
        self.rtol = rtol

    def _rhs(self, t, z):
        f0, f1 = self.system.rhs((z[0], z[1]), self.P)
        d0, d1 = z[0] - self.c[0], z[1] - self.c[1]
        return [f0, f1, (d0 * f1 - d1 * f0) / (d0 * d0 + d1 * d1)]

    def __call__(self, r: float, dense: bool = False):
        """Return (P(r), period[, solution]). P = inf if the orbit escapes, nan if it never returns."""
        z0 = np.append(self.c + r * self.e, 0.0)

        def turned(t, z):
            return abs(z[2]) - 2 * np.pi
        turned.terminal, turned.direction = True, 1

        def escaped(t, z):
            return np.linalg.norm(z[:2] - self.c) - self.r_escape
        escaped.terminal, escaped.direction = True, 1

        speed0 = float(np.hypot(*self.system.rhs(tuple(z0[:2]), self.P))) or 1.0

        def settled(t, z):
            # the orbit has come to rest at an equilibrium that is not the centre: it will never turn
            d = np.hypot(z[0] - self.c[0], z[1] - self.c[1])
            return np.hypot(*self.system.rhs((z[0], z[1]), self.P)) - 1e-9 * speed0 if d > 1e-6 * max(1.0, r) else 1.0
        settled.terminal, settled.direction = True, -1

        sol = solve_ivp(self._rhs, (0, self.t_max), z0, method="DOP853", rtol=self.rtol,
                        atol=self.rtol * max(1.0, r) * 1e-2, events=(turned, escaped, settled), dense_output=dense)
        if sol.t_events[1].size:
            return (np.inf, np.nan, sol) if dense else (np.inf, np.nan)
        if not sol.t_events[0].size:
            return (np.nan, np.nan, sol) if dense else (np.nan, np.nan)
        zf = sol.y_events[0][0][:2]
        out = (float((zf - self.c) @ self.e), float(sol.t_events[0][0]))
        return (*out, sol) if dense else out

    def D(self, r: float) -> float:
        P, _ = self(r)
        return P - r

    def profile(self, r: float):
        """(period, x_min, x_max) of the orbit started at distance r, over one turn."""
        _, period, sol = self(r, dense=True)
        Y = sol.sol(np.linspace(0, sol.t[-1], 800))[:2]
        return period, Y.min(axis=1), Y.max(axis=1)


def return_map(system, params=None, center=None, ray=(1.0, 0.0), rtol: float = 1e-10):
    """The return map for ``system``; a system may provide its own (e.g. a learned map)."""
    hook = getattr(system, "make_return_map", None)
    if hook is not None:
        return hook(params, center, ray)
    return ReturnMap(system, params, center, ray, rtol=rtol)


def _D_many(rm, rs) -> np.ndarray:
    """D(r) = P(r) - r at many radii; in one batch when the return map supports it."""
    rs = np.asarray(rs, dtype=float)
    if hasattr(rm, "batch"):
        P, _ = rm.batch(rs)
        return P - rs
    return np.array([rm.D(r) for r in rs])


def default_center(system: ODESystem, params: ParamsLike = None) -> np.ndarray:
    """The focus nearest the centre of the region (or the nearest equilibrium)."""
    eqs = find_equilibria(system, params, n_starts=60)
    if not eqs:
        raise ValueError("No equilibrium found to centre the return map on; pass center=.")
    lo, hi = system.region_box()
    mid = (lo + hi) / 2
    foci = [e for e in eqs if np.any(np.abs(e.eigenvalues.imag) > 1e-9)] or eqs
    return min(foci, key=lambda e: np.linalg.norm((e.x - mid) / (hi - lo))).x


def default_r_max(system: ODESystem, center, ray=(1.0, 0.0)) -> float:
    lo, hi = system.region_box()
    e = np.asarray(ray, float) / np.linalg.norm(ray)
    with np.errstate(divide="ignore"):
        t = np.where(e > 0, (hi - center) / e, np.where(e < 0, (lo - center) / e, np.inf))
    return 0.95 * float(np.min(t))


def _bisect_sign(fun, a, b, fa, iters=80):
    for _ in range(iters):
        m = 0.5 * (a + b)
        fm = fun(m)
        if not np.isfinite(fm) and fm != np.inf:
            return m
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
        if b - a < 1e-12 * max(1.0, abs(b)):
            break
    return 0.5 * (a + b)


def find_planar_cycles(
    system: ODESystem,
    params: ParamsLike = None,
    center=None,
    r_max: float | None = None,
    r_min: float | None = None,
    n_grid: int = 60,
    ray=(1.0, 0.0),
    profile: bool = True,
) -> list[Cycle]:
    """All cycles crossing the section ray between r_min and r_max."""
    if center is None:
        try:
            center = default_center(system, params)
        except ValueError:
            # In the plane every cycle surrounds an equilibrium: none found, so no cycles (not an error).
            return []
    rm = return_map(system, params, center, ray)
    if r_max is None:
        r_max = default_r_max(system, rm.c, ray)
    if r_min is None:
        r_min = 1e-3 * r_max
    rs = np.geomspace(r_min, r_max, n_grid)
    Ds = _D_many(rm, rs)

    roots = []
    for i in range(n_grid - 1):
        a, b, fa, fb = rs[i], rs[i + 1], Ds[i], Ds[i + 1]
        if np.isnan(fa) or np.isnan(fb) or np.sign(fa) == np.sign(fb):
            continue
        if np.isfinite(fa) and np.isfinite(fb):
            roots.append(brentq(rm.D, a, b, xtol=1e-12 * max(1.0, b), rtol=1e-12))
        else:
            roots.append(_bisect_sign(rm.D, a, b, fa))
    cycles = [_make_cycle(rm, r, profile) for r in roots]
    # A sign change of the displacement next to an escaping trajectory marks a separatrix
    # (the stable manifold of a saddle), not a cycle: a real cycle returns in finite time
    # with a finite multiplier.
    return [c for c in cycles if np.isfinite(c.period) and np.isfinite(c.multiplier) and c.period > 0]


def _make_cycle(rm: ReturnMap, r: float, profile: bool) -> Cycle:
    h = 1e-5 * max(r, 1e-6)
    mult = (rm(r + h)[0] - rm(r - h)[0]) / (2 * h)
    if profile:
        period, x_min, x_max = rm.profile(r)
    else:
        period = rm(r)[1]
        x_min = x_max = np.full(2, np.nan)
    return Cycle(float(r), float(period), float(mult), bool(abs(mult) < 1), x_min, x_max,
                 rm.c + r * rm.e, rm.params)


def _fold_measure(system, params, center, window, sign, ray=(1.0, 0.0), n=12):
    """sign * max of sign*D(r) over the window: > 0 when the two cycles exist."""
    rm = return_map(system, params, center, ray)
    rs = np.linspace(window[0], window[1], n)
    vals = sign * _D_many(rm, rs)
    vals = np.where(np.isfinite(vals), vals, -np.inf)
    i = int(np.argmax(vals))
    a, b = rs[max(i - 1, 0)], rs[min(i + 1, n - 1)]
    res = minimize_scalar(lambda r: -sign * rm.D(r), bounds=(a, b), method="bounded",
                          options={"xatol": 1e-10 * max(1.0, b)})
    best = max(vals[i], -res.fun)
    r_best = res.x if -res.fun >= vals[i] else rs[i]
    return float(best), float(r_best)


def _fold_in_bracket(system, param, pa, pb, base, center, window, sign, rtol=1e-9):
    def g(p):
        return _fold_measure(system, dict(base, **{param: p}), center, window, sign)[0]

    ga, gb = g(pa), g(pb)
    if not (np.isfinite(ga) and np.isfinite(gb)) or np.sign(ga) == np.sign(gb):
        return None
    p_fold = brentq(g, pa, pb, xtol=rtol * max(1.0, abs(pb - pa)))
    _, r_fold = _fold_measure(system, dict(base, **{param: p_fold}), center, window, sign)
    return float(p_fold), float(r_fold)


def cycle_fold(
    system: ODESystem,
    param: str,
    bracket: tuple[float, float],
    params: ParamsLike = None,
    center=None,
    r_max: float | None = None,
    n_grid: int = 60,
    profile: bool = True,
) -> dict:
    """Locate a fold of cycles in ``param`` inside ``bracket``.

    One end of the bracket must have two more cycles than the other.
    Returns ``{param: value, "r": radius, "cycle": Cycle, "window": ..., "sign": ...}``.
    """
    base = system.param_dict(params)
    pa, pb = map(float, bracket)
    mid = dict(base, **{param: 0.5 * (pa + pb)})
    # the return map turns around the focus at this bracket, not wherever the caller's parameters put it
    if center is None or not _is_equilibrium(system, mid, center, tol=1e-6):
        center = default_center(system, mid)
    ca = find_planar_cycles(system, dict(base, **{param: pa}), center, r_max, n_grid=n_grid, profile=False)
    cb = find_planar_cycles(system, dict(base, **{param: pb}), center, r_max, n_grid=n_grid, profile=False)
    if abs(len(ca) - len(cb)) < 2:
        raise ValueError(f"No fold of cycles bracketed: {len(ca)} and {len(cb)} cycles at the ends.")
    many, p_many = (ca, pa) if len(ca) > len(cb) else (cb, pb)
    rm = return_map(system, dict(base, **{param: p_many}), center)
    # The merging pair: adjacent cycles whose gap has the smallest |D| extremum.
    best = None
    for c1, c2 in zip(many[:-1], many[1:]):
        val = rm.D(0.5 * (c1.r + c2.r))
        if best is None or abs(val) < abs(best[2]):
            best = (c1.r, c2.r, val)
    r1, r2, dmid = best
    sign = 1.0 if dmid > 0 else -1.0
    width = r2 - r1
    window = (max(r1 - width, 0.5 * r1), r2 + width)
    res = _fold_in_bracket(system, param, pa, pb, base, center, window, sign)
    if res is None:
        raise ValueError("Fold measure does not change sign over the bracket.")
    p_fold, r_fold = res
    out = {param: p_fold, "r": r_fold, "window": window, "sign": sign}
    if profile:
        out["cycle"] = _make_cycle(return_map(system, dict(base, **{param: p_fold}), center), r_fold, True)
    return out


NEAR_HOPF = (5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)   # offsets from a Hopf point, as shares of the range


def cycle_values(lo: float, hi: float, n: int, hopf=()) -> np.ndarray:
    """Parameter values at which to look for cycles: an even grid plus values on both sides of each Hopf point,
    closer and closer to it. Cycles born at a Hopf point can live in a window far narrower than the grid step
    (e.g. a supercritical Hopf followed closely by a fold of cycles); this is where they are found."""
    lo, hi = float(lo), float(hi)
    w = hi - lo
    vals = list(np.linspace(lo, hi, n))
    for h in hopf:
        if lo <= h <= hi:
            vals += [h + s * f * w for f in NEAR_HOPF for s in (-1, 1) if lo <= h + s * f * w <= hi]
    return np.unique(np.round(vals, 12))


def cycle_count_scan(system, param, values, params=None, center=None, r_max=None, n_grid=60):
    """The cycles found at each parameter value.

    The centre of the return map follows the focus as the parameter changes (a fixed centre that
    is no longer an equilibrium makes every orbit miss it, which is slow and finds nothing)."""
    base = system.param_dict(params)
    out = []
    for v in values:
        pv = dict(base, **{param: float(v)})
        try:
            c = default_center(system, pv) if center is None or not _is_equilibrium(system, pv, center) else center
            out.append(find_planar_cycles(system, pv, c, r_max, n_grid=n_grid, profile=False))
        except ValueError:          # no equilibrium to turn around: no cycle in a planar system
            out.append([])
    return out


def _is_equilibrium(system, params, x, tol=1e-8):
    f = np.asarray(system.f(np.asarray(x, float), params), float)
    return bool(np.linalg.norm(f) <= tol * max(1.0, float(np.linalg.norm(x))))


def fold_newton(system, param, params, center, r0, p0, p_scale, max_iter=25, rtol=1e-11):
    """Newton on D(r, p) = 0, dD/dr(r, p) = 0 for a fold of cycles near (r0, p0).

    About six return maps per iteration, so much cheaper than bracketing when a
    good starting guess is available (e.g. the previous slice of a curve).
    Returns (p, r) or None.
    """
    base = system.param_dict(params)

    def D(r, p):
        return return_map(system, dict(base, **{param: p}), center, rtol=rtol).D(r)

    r, p = float(r0), float(p0)
    for _ in range(max_iter):
        h, hp = 1e-3 * r, 1e-6 * p_scale
        d0, dp1, dm1 = D(r, p), D(r + h, p), D(r - h, p)
        e0, ep1, em1 = D(r, p + hp), D(r + h, p + hp), D(r - h, p + hp)
        vals = (d0, dp1, dm1, e0, ep1, em1)
        if not all(np.isfinite(v) for v in vals):
            return None
        Dr = (dp1 - dm1) / (2 * h)
        Drr = (dp1 - 2 * d0 + dm1) / h**2
        Dp = (e0 - d0) / hp
        Drp = ((ep1 - em1) / (2 * h) - Dr) / hp
        J = np.array([[Dr, Dp], [Drr, Drp]])
        try:
            dr, dp = np.linalg.solve(J, [-d0, -Dr])
        except np.linalg.LinAlgError:
            return None
        scale = max(abs(dr) / (0.3 * r), abs(dp) / (0.1 * p_scale), 1.0)
        r, p = r + dr / scale, p + dp / scale
        if r <= 0:
            return None
        if abs(dp) < 1e-10 * p_scale and abs(dr) < 1e-9 * r:
            return p, r
    return None


def _hopf_at(hp1, hp2, v):
    """Hopf points (p1 values) of the slice p2 = v, interpolated between the nearest Hopf slices."""
    levels = np.unique(hp2)
    if not len(levels):
        return np.array([])
    if np.any(np.isclose(levels, v)):
        return np.sort(hp1[np.isclose(hp2, v)])
    below, above = levels[levels < v], levels[levels > v]
    if not len(below) or not len(above):
        near = levels[np.argmin(np.abs(levels - v))]
        return np.sort(hp1[hp2 == near])
    a, b = below[-1], above[0]
    pa, pb = np.sort(hp1[hp2 == a]), np.sort(hp1[hp2 == b])
    if len(pa) == len(pb):
        return pa + (v - a) / (b - a) * (pb - pa)
    return np.concatenate([pa, pb])


def cycle_fold_curve(
    system: ODESystem,
    p1: str,
    p2: str,
    p2_values,
    params: ParamsLike = None,
    p1_range=None,
    center=None,
    r_max: float | None = None,
    n_scan: int = 25,
    n_grid: int = 50,
    track: bool = True,
    hopf=None,
) -> dict[str, np.ndarray]:
    """Fold-of-cycles curve in (p1, p2).

    The first slice is scanned for folds; later slices follow the previous fold
    (``track=True``) and fall back to a scan if tracking fails. With
    ``track=False`` every slice is scanned, which finds all folds but is slower.
    ``hopf`` (optional) is the Hopf curve ``{"p1": [...], "p2": [...]}``: each slice's scan then also looks
    right next to its Hopf points, where narrow cycle windows sit.
    """
    base = system.param_dict(params)
    if p1_range is None:
        p1_range = system.param_ranges[p1]
    width1 = float(p1_range[1] - p1_range[0])
    out_p1, out_p2, out_r, out_edge = [], [], [], []
    hp1 = hp2 = None
    if hopf is not None and len(hopf.get("p1", [])):
        hp1, hp2 = np.asarray(hopf["p1"], float), np.asarray(hopf["p2"], float)

    def focus(pv):
        # the return map turns around the focus at these parameter values (it moves with p1)
        if center is not None and _is_equilibrium(system, pv, center, tol=1e-6):
            return center
        return default_center(system, pv)

    def add(p, v, r, edge=False):
        out_p1.append(float(p)); out_p2.append(float(v)); out_r.append(float(r)); out_edge.append(edge)

    prev = None
    for v in p2_values:
        pd = dict(base, **{p2: float(v)})
        if track and prev is not None and not prev[2]:
            p_guess, r_guess = prev[0], prev[1]
            if len(out_p1) >= 2 and out_p2[-2] != out_p2[-1] and not out_edge[-2]:
                # linear prediction along the curve from the last two points
                frac = (float(v) - out_p2[-1]) / (out_p2[-1] - out_p2[-2])
                p_guess = out_p1[-1] + frac * (out_p1[-1] - out_p1[-2])
                r_guess = max(out_r[-1] + frac * (out_r[-1] - out_r[-2]), 0.5 * out_r[-1])
            try:
                res = fold_newton(system, p1, pd, focus(dict(pd, **{p1: p_guess})), r_guess, p_guess, width1)
            except ValueError:
                res = None
            if res is not None and p1_range[0] <= res[0] <= p1_range[1]:
                add(res[0], v, res[1])
                prev = (res[0], res[1], False)
                continue
        prev = None
        here = _hopf_at(hp1, hp2, float(v)) if hp1 is not None else np.array([])
        xs = cycle_values(p1_range[0], p1_range[1], n_scan, here)
        found = cycle_count_scan(system, p1, xs, pd, None, r_max, n_grid)
        counts = [len(cs) for cs in found]
        for i in range(len(xs) - 1):
            if abs(counts[i] - counts[i + 1]) >= 2:
                try:
                    res = cycle_fold(system, p1, (xs[i], xs[i + 1]), pd, None, r_max, n_grid, profile=False)
                except ValueError:
                    continue
                add(res[p1], v, res["r"])
                if prev is None:
                    prev = (res[p1], res["r"], False)
            elif abs(counts[i] - counts[i + 1]) == 1 and not np.any((here >= xs[i]) & (here <= xs[i + 1])):
                # A large stable cycle that vanishes without a visible partner, away from any Hopf point: its
                # unstable partner hugs the saddle's separatrix (a fold right next to a homoclinic loop). The
                # point where the stable cycle disappears is the fold, to within the bisection tolerance.
                k = i if counts[i] > counts[i + 1] else i + 1
                outer = max(found[k], key=lambda cy: cy.r)
                if outer.stable:
                    edge = _cycle_edge(system, p1, xs[k], xs[i + 1 if k == i else i], pd, outer.r, r_max, n_grid)
                    # a stable cycle can only end without a partner at a homoclinic loop, which needs a saddle;
                    # at a Hopf point it is the Hopf point, and with no saddle it is a numerical artefact
                    if edge is not None and (np.any(np.abs(here - edge[0]) < 1e-3 * width1)
                                             or not _has_saddle(system, dict(pd, **{p1: edge[0]}))):
                        edge = None
                    if edge is not None:
                        add(edge[0], v, edge[1], edge=True)
                        if prev is None:
                            prev = (edge[0], edge[1], True)
    return {"p1": np.array(out_p1), "p2": np.array(out_p2), "r": np.array(out_r), "edge": np.array(out_edge, bool)}


def _has_saddle(system, pv) -> bool:
    """True if a saddle equilibrium exists in the region at these parameter values."""
    try:
        return any("saddle" in e.kind for e in find_equilibria(system, pv, n_starts=60))
    except Exception:  # noqa: BLE001 - if equilibria cannot be found, keep the point
        return True


def _cycle_edge(system, param, p_in, p_out, base, r_ref, r_max=None, n_grid=50, tol=None):
    """Bisect between p_in (a large stable cycle exists) and p_out (it does not) for where it disappears."""
    tol = tol or 1e-5 * abs(p_out - p_in) + 1e-10
    r_last = r_ref

    def has(p):
        pv = dict(base, **{param: float(p)})
        try:
            cs = find_planar_cycles(system, pv, default_center(system, pv), r_max, n_grid=n_grid, profile=False)
        except ValueError:
            return None
        big = [cy for cy in cs if cy.stable and cy.r > 0.3 * r_ref]
        return max(big, key=lambda cy: cy.r).r if big else None

    a, b = float(p_in), float(p_out)
    for _ in range(40):
        if abs(b - a) <= tol:
            break
        m = 0.5 * (a + b)
        r = has(m)
        if r is not None:
            a, r_last = m, r
        else:
            b = m
    return 0.5 * (a + b), r_last      # p_in has the cycle (the caller's scan found it there)
