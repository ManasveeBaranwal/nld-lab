"""Equilibria and their linear stability."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root

from ..systems.system import ODESystem, ParamsLike


@dataclass
class Equilibrium:
    x: np.ndarray
    params: dict[str, float]
    eigenvalues: np.ndarray
    kind: str
    stable: bool
    extra: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        xs = np.array2string(self.x, precision=5, suppress_small=True)
        ev = np.array2string(self.eigenvalues, precision=4, suppress_small=True)
        return f"Equilibrium(x={xs}, {self.kind}, eigenvalues={ev})"


def classify(eigenvalues: np.ndarray, tol: float = 1e-9) -> tuple[str, bool]:
    """Name an equilibrium from its eigenvalues. Returns (kind, is_stable)."""
    ev = np.asarray(eigenvalues)
    re = ev.real
    scale = max(1.0, float(np.max(np.abs(ev)))) if ev.size else 1.0
    if np.any(np.abs(re) <= tol * scale):
        return "non-hyperbolic", False
    n_unstable = int(np.sum(re > 0))
    complex_ = bool(np.any(np.abs(ev.imag) > tol * scale))
    n = ev.size
    if n == 1:
        return ("stable", True) if n_unstable == 0 else ("unstable", False)
    if n_unstable == 0:
        return ("stable focus" if complex_ else "stable node"), True
    if n_unstable == n:
        return ("unstable focus" if complex_ else "unstable node"), False
    return ("saddle-focus" if complex_ else "saddle"), False


def stability_eigenvalues(system, x, params=None) -> np.ndarray:
    """Eigenvalues that decide stability: those of the Jacobian for a flow.

    A system may supply ``stability_eigenvalues`` itself; a learned discrete map
    returns log(multipliers)/dt, so Re < 0 still means stable.
    """
    hook = getattr(system, "stability_eigenvalues", None)
    if hook is not None:
        return np.asarray(hook(x, params))
    return np.linalg.eigvals(system.jac(x, params))


def analyse_point(system: ODESystem, x, params: ParamsLike = None) -> Equilibrium:
    x = np.asarray(x, dtype=float)
    ev = stability_eigenvalues(system, x, params)
    ev = ev[np.lexsort((ev.imag, -ev.real))]
    kind, stable = classify(ev)
    return Equilibrium(x=x, params=system.param_dict(params), eigenvalues=ev, kind=kind, stable=stable)


def newton(system: ODESystem, x0, params: ParamsLike = None, tol: float = 1e-11, max_iter: int = 50):
    """Newton's method for f(x) = 0. Returns (x, converged)."""
    x = np.array(x0, dtype=float)
    for _ in range(max_iter):
        fx = system.f(x, params)
        if not np.all(np.isfinite(fx)):
            return x, False
        try:
            dx = np.linalg.solve(system.jac(x, params), -fx)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(system.jac(x, params), -fx, rcond=None)[0]
        x = x + dx
        if np.linalg.norm(dx) <= tol * (1 + np.linalg.norm(x)):
            return x, bool(np.linalg.norm(system.f(x, params)) < 1e-8 * (1 + np.linalg.norm(x)))
    return x, False


def find_equilibria(
    system: ODESystem,
    params: ParamsLike = None,
    n_starts: int = 200,
    seed: int = 0,
    region_scale: float = 1.0,
    extra_starts=None,
) -> list[Equilibrium]:
    """Find equilibria inside the region of interest by multi-start root finding.

    Numerical, so it can miss equilibria in very small basins of the root finder.
    Use :func:`nldlab.analysis.symbolic.symbolic_equilibria` for exact results
    when the system is small and polynomial.
    """
    lo, hi = system.region_box(region_scale)
    rng = np.random.default_rng(seed)
    starts = [np.zeros(system.n), (lo + hi) / 2]
    starts += list(lo + (hi - lo) * rng.random((n_starts, system.n)))
    if extra_starts is not None:
        starts += [np.asarray(s, dtype=float) for s in extra_starts]

    pd = system.param_dict(params)
    found: list[np.ndarray] = []
    lo_ok, hi_ok = system.region_box(region_scale * 1.05)
    if hasattr(system, "solve_many"):
        # Batched Newton from all starts at once (learned models evaluate faster in batches).
        starts = list(system.solve_many(np.array(starts), pd))
    for s in starts:
        sol = root(lambda x: system.f(x, pd), s, jac=lambda x: system.jac(x, pd), method="hybr")
        x = sol.x
        if not np.all(np.isfinite(x)):
            continue
        if np.linalg.norm(system.f(x, pd)) > 1e-9 * (1 + np.linalg.norm(x)):
            continue
        x, ok = newton(system, x, pd)
        if not ok or np.any(x < lo_ok) or np.any(x > hi_ok):
            continue
        if all(np.linalg.norm(x - y) > 1e-6 * (1 + np.linalg.norm(y)) for y in found):
            found.append(x)

    found.sort(key=lambda v: tuple(np.round(v, 8)))
    return [analyse_point(system, x, pd) for x in found]


def line_of_equilibria(system: ODESystem, x, params: ParamsLike = None) -> bool:
    """True when x sits on a curve of equilibria (e.g. Lorenz at beta = 0: every (0, 0, z) is an equilibrium).
    There the zero eigenvalue is not a bifurcation of an isolated equilibrium but a degenerate system."""
    x = np.asarray(x, dtype=float)
    J = system.jac(x, params)
    _, S, Vt = np.linalg.svd(J)
    null = [Vt[i] for i in range(len(S)) if S[i] <= 1e-8 * max(1.0, S[0])]
    if len(null) >= 2:              # a null plane: look along directions spread over it, not only the SVD's basis
        a, b = null[0], null[1]
        null = null + [np.cos(t) * a + np.sin(t) * b for t in np.linspace(0, np.pi, 13)[1:-1]]
    for v in null:
        if all(np.linalg.norm(system.f(x + h * v, params)) <= 1e-10 * (1 + np.linalg.norm(x)) for h in (1e-2, 1e-1)):
            return True
    return False


def linear_centre(system: ODESystem, x, params: ParamsLike = None) -> bool:
    """True when the vector field is exactly linear on the plane of the imaginary eigenvalues at x (e.g. Rössler
    at b = 0, where z = 0 is invariant and linear). Then every Lyapunov coefficient vanishes: a degenerate centre,
    not a Bautin point."""
    x = np.asarray(x, dtype=float)
    J = system.jac(x, params)
    ev, V = np.linalg.eig(J)
    i = int(np.argmin(np.abs(ev.real) + (np.abs(ev.imag) < 1e-9) * 1e9))
    if abs(ev[i].imag) < 1e-9:
        return False
    v1, v2 = V[:, i].real, V[:, i].imag
    v1, v2 = v1 / (np.linalg.norm(v1) or 1), v2 / (np.linalg.norm(v2) or 1)
    scale = max(1.0, float(np.linalg.norm(x)))
    worst = 0.0
    for s_, t_ in ((0.3, 0.0), (0.0, 0.3), (0.7, 0.5), (-1.0, 0.8)):
        d = scale * (s_ * v1 + t_ * v2)
        worst = max(worst, float(np.linalg.norm(system.f(x + d, params) - J @ d)))
    return worst < 1e-9 * scale
