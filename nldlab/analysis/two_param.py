"""Two-parameter bifurcation analysis of equilibria.

Version 0.1 uses a sampled approach: one-parameter diagrams in ``p1`` are
computed for a set of ``p2`` values, giving points on the fold (LP), Hopf (H)
and branch-point (BP) curves. Codimension-two points are detected between
neighbouring ``p2`` values and refined by bisection:

* GH  (Bautin / generalised Hopf): l1 changes sign along the Hopf curve.
* BT  (Bogdanov-Takens): a second eigenvalue crosses zero along the fold curve.
* CP  (cusp, approximate): two folds meet and disappear.

Direct continuation of these curves (defining systems) is planned for v0.2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..systems.system import ODESystem, ParamsLike
from .continuation import SpecialPoint, bifurcation_diagram_1d, continue_equilibrium
from .equilibria import newton


@dataclass
class Codim2Point:
    kind: str  # "GH", "BT" or "CP"
    p1: float
    p2: float
    x: np.ndarray
    approx: bool = False
    data: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        xs = np.array2string(self.x, precision=4, suppress_small=True)
        tag = " (approximate)" if self.approx else ""
        return f"{self.kind} at ({self.p1:.5g}, {self.p2:.5g}), x={xs}{tag}"


@dataclass
class TwoParamResult:
    system: str
    p1: str
    p2: str
    params: dict[str, float]
    p1_range: tuple[float, float]
    p2_values: np.ndarray
    points: list[list[SpecialPoint]]
    codim2: list[Codim2Point]

    def curve(self, kind: str) -> dict[str, np.ndarray]:
        """All sampled points of one kind as arrays ``p1``, ``p2`` (and ``l1`` for H)."""
        rows = [(s.p, v, s) for v, pts in zip(self.p2_values, self.points) for s in pts if s.kind == kind]
        out = {"p1": np.array([r[0] for r in rows]), "p2": np.array([r[1] for r in rows])}
        if kind == "H":
            out["l1"] = np.array([r[2].data.get("l1", np.nan) for r in rows])
        return out

    def summary(self) -> str:
        lines = [f"{self.system}: two-parameter scan in ({self.p1}, {self.p2}), {len(self.p2_values)} slices"]
        for kind in ("LP", "H", "BP"):
            lines.append(f"  {kind}: {len(self.curve(kind)['p1'])} points")
        lines += [f"  {c!r}" for c in self.codim2]
        return "\n".join(lines)


def special_near(
    system: ODESystem,
    kind: str,
    param: str,
    params: ParamsLike,
    x_guess,
    p_guess: float,
    window: float,
) -> SpecialPoint | None:
    """Locate the special point of ``kind`` closest to (x_guess, p_guess)."""
    base = system.param_dict(params)
    best, best_d = None, np.inf
    for offset in (0.0, -0.5 * window, 0.5 * window):
        ps = p_guess + offset
        x0, ok = newton(system, x_guess, dict(base, **{param: ps}))
        if not ok:
            continue
        pd = dict(base, **{param: ps})
        rng = (p_guess - window, p_guess + window)
        for direction in (1, -1):
            try:
                br = continue_equilibrium(
                    system, x0, param, pd, p_range=rng, direction=direction,
                    ds=window / 40, ds_max=window / 10, max_steps=400,
                )
            except ValueError:
                continue
            for s in br.special:
                if s.kind != kind:
                    continue
                d = abs(s.p - p_guess) / window + np.linalg.norm(s.x - x_guess) / (1 + np.linalg.norm(x_guess))
                if d < best_d:
                    best, best_d = s, d
        if best is not None:
            return best
    return best


def _match(a: list[SpecialPoint], b: list[SpecialPoint], w1: float, xs: np.ndarray, max_d=0.25):
    pairs = []
    used = set()
    for s in a:
        dists = [
            (abs(s.p - t.p) / w1 + np.linalg.norm((s.x - t.x) / xs), j)
            for j, t in enumerate(b)
            if j not in used
        ]
        if not dists:
            continue
        d, j = min(dists)
        if d < max_d:
            pairs.append((s, b[j]))
            used.add(j)
    return pairs


def _second_eigenvalue(s: SpecialPoint) -> float:
    ev = s.eigenvalues[np.argsort(np.abs(s.eigenvalues))]
    if ev.size < 2:
        return np.nan
    e = ev[1]
    return float(e.real) if abs(e.imag) < 1e-8 * max(1.0, abs(e)) else np.nan


def _bisect_codim2(system, kind, p1, p2, base, s_a, s_b, va, vb, w1, test, iters=30):
    """Bisect in p2 between two matched special points for a sign change of ``test``."""
    fa = test(s_a)
    lo_v, hi_v = va, vb
    s_mid = s_a
    for _ in range(iters):
        vm = 0.5 * (lo_v + hi_v)
        frac = (vm - va) / (vb - va)
        p_guess = s_a.p + frac * (s_b.p - s_a.p)
        x_guess = s_a.x + frac * (s_b.x - s_a.x)
        pd = dict(base, **{p2: vm})
        win = max(0.05 * w1, 4 * abs(s_b.p - s_a.p))
        s_m = special_near(system, kind, p1, pd, x_guess, p_guess, win)
        fm = test(s_m) if s_m is not None else np.nan
        if not np.isfinite(fm):
            # The point degenerates right at the codim-2 point; report how close we got.
            unc = hi_v - lo_v
            return s_mid, 0.5 * (lo_v + hi_v), unc > 1e-3 * abs(vb - va)
        s_mid = s_m
        if np.sign(fm) == np.sign(fa):
            lo_v, fa = vm, fm
        else:
            hi_v = vm
        if abs(hi_v - lo_v) < 1e-9 * max(1.0, abs(vb - va)):
            break
    return s_mid, 0.5 * (lo_v + hi_v), False


def _solve_fold(system, p1, pd, x_guess, p_guess):
    """Newton on the fold system f(x, p1) = 0, det J(x, p1) = 0. Returns (x, p1) or None."""
    from scipy.optimize import root

    n = system.n

    def G(z):
        P = dict(pd, **{p1: z[n]})
        return np.append(system.f(z[:n], P), np.linalg.det(system.jac(z[:n], P)))

    sol = root(G, np.append(x_guess, p_guess), method="hybr", options={"xtol": 1e-13})
    if not sol.success or np.linalg.norm(G(sol.x)) > 1e-10:
        return None
    return sol.x[:n], float(sol.x[n])


def _refine_cusp(system, p1, p2, base, v_with, v_without, p_mid, x_mid, extra, w1, iters=60):
    """Bisect in p2 between a slice where two folds exist and one where they do not."""
    guesses = [(s.x, s.p) for s in extra]
    for _ in range(iters):
        vm = 0.5 * (v_with + v_without)
        pd = dict(base, **{p2: vm})
        sols = [_solve_fold(system, p1, pd, x, p) for x, p in guesses]
        sols = [s for s in sols if s is not None]
        distinct = len(sols) == 2 and np.linalg.norm(np.append(sols[0][0] - sols[1][0], sols[0][1] - sols[1][1])) > 1e-9
        if distinct:
            v_with = vm
            guesses = sols
            p_mid = 0.5 * (sols[0][1] + sols[1][1])
            x_mid = 0.5 * (sols[0][0] + sols[1][0])
        else:
            v_without = vm
        if abs(v_with - v_without) < 1e-10 * max(1.0, abs(v_with)):
            break
    return v_with, v_without, p_mid, x_mid

def two_parameter_scan(
    system: ODESystem,
    p1: str,
    p2: str,
    p1_range=None,
    p2_values=None,
    n2: int = 21,
    params: ParamsLike = None,
    refine: bool = True,
    n_seed_values: int = 3,
    n_starts: int = 60,
) -> TwoParamResult:
    """Sample fold, Hopf and branch-point curves in (p1, p2) and find codim-2 points."""
    if p1_range is None:
        p1_range = system.param_ranges[p1]
    if p2_values is None:
        lo2, hi2 = system.param_ranges[p2]
        p2_values = np.linspace(lo2, hi2, n2)
    p2_values = np.asarray(p2_values, dtype=float)
    base = system.param_dict(params)
    w1 = float(p1_range[1] - p1_range[0])
    rlo, rhi = system.region_box()
    xs = rhi - rlo

    points = []
    for v in p2_values:
        d = bifurcation_diagram_1d(
            system, p1, p1_range, dict(base, **{p2: float(v)}),
            n_seed_values=n_seed_values, n_starts=n_starts,
        )
        points.append(d.special)

    codim2: list[Codim2Point] = []
    l1 = lambda s: s.data.get("l1", np.nan)
    all_h = [s for pts in points for s in pts if s.kind == "H"]
    all_lp = [s for pts in points for s in pts if s.kind == "LP"]
    tol_l1 = 1e-9 * max([1.0] + [abs(l1(s)) for s in all_h if np.isfinite(l1(s))])
    tol_ev = 1e-6 * max([1.0] + [abs(_second_eigenvalue(s)) for s in all_lp if np.isfinite(_second_eigenvalue(s))])
    seen: set = set()

    def record(kind, s, v, approx, data=None):
        key = (kind, round(s.p, 9), round(float(v), 9))
        if key not in seen:
            seen.add(key)
            codim2.append(Codim2Point(kind, s.p, float(v), s.x, approx, data or {}))

    def scan_pairs(kind, test, tol, label):
        for k in range(len(p2_values) - 1):
            va, vb = p2_values[k], p2_values[k + 1]
            A = [s for s in points[k] if s.kind == kind]
            B = [s for s in points[k + 1] if s.kind == kind]
            for s_a, s_b in _match(A, B, w1, xs):
                fa, fb = test(s_a), test(s_b)
                if not (np.isfinite(fa) and np.isfinite(fb)):
                    continue
                # A sample that lands exactly on the codim-2 point.
                if abs(fa) <= tol:
                    record(label, s_a, va, False)
                    continue
                if abs(fb) <= tol:
                    record(label, s_b, vb, False)
                    continue
                if np.sign(fa) != np.sign(fb):
                    if refine:
                        s, v, approx = _bisect_codim2(system, kind, p1, p2, base, s_a, s_b, va, vb, w1, test)
                    else:
                        s, v, approx = s_a, 0.5 * (va + vb), True
                    record(label, s, v, approx)

    scan_pairs("H", l1, tol_l1, "GH")
    scan_pairs("LP", _second_eigenvalue, tol_ev, "BT")

    # Cusps: two folds that meet and vanish between neighbouring slices.
    for k in range(len(p2_values) - 1):
        va, vb = p2_values[k], p2_values[k + 1]
        LA = [s for s in points[k] if s.kind == "LP"]
        LB = [s for s in points[k + 1] if s.kind == "LP"]
        if abs(len(LA) - len(LB)) != 2:
            continue
        L = _match(LA, LB, w1, xs)
        matched = {id(s) for pair in L for s in pair}
        side_a = len(LA) > len(LB)
        extra = [s for s in (LA if side_a else LB) if id(s) not in matched]
        if len(extra) != 2:
            continue
        if any(c.kind == "BT" and min(va, vb) <= c.p2 <= max(va, vb) for c in codim2):
            continue
        p_mid = float(np.mean([s.p for s in extra]))
        x_mid = np.mean([s.x for s in extra], axis=0)
        v_with, v_without = (va, vb) if side_a else (vb, va)
        if refine:
            v_with, v_without, p_mid, x_mid = _refine_cusp(
                system, p1, p2, base, v_with, v_without, p_mid, x_mid, extra, w1
            )
        unc = abs(v_with - v_without)
        codim2.append(Codim2Point("CP", p_mid, 0.5 * (v_with + v_without), x_mid, unc > 1e-3 * abs(vb - va),
                                  {"p2_uncertainty": unc}))

    return TwoParamResult(system.name, p1, p2, base, tuple(p1_range), p2_values, points, codim2)
