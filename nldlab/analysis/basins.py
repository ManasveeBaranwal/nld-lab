"""Basins of attraction and convergence-probability charts.

Many trajectories are integrated at once with a fixed-step RK4 written in
NumPy, vectorised over initial conditions and, for probability charts, over
parameter values too. The same quantities are later computed for trained
models, so true and learned systems can be compared point by point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..systems.system import ODESystem, ParamsLike
from .equilibria import Equilibrium, find_equilibria

ESCAPED = -1


def _f_batch(system: ODESystem, X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Vector field for N points with N parameter sets. X: (n, N), P: (m, N) or (m,)."""
    if P.ndim == 1:
        P = P[:, None]
    vals = [np.asarray(fn(*X, *P)) for fn in system._f_funcs]
    return np.stack([np.broadcast_to(v, X.shape[1:]) for v in vals]).astype(float)


def suggest_dt(system: ODESystem, P: np.ndarray | None = None, n: int = 400, seed: int = 0,
               safety: float = 1.0) -> float:
    """A fixed RK4 step that is stable over the region of interest.

    RK4 is stable for real eigenvalues down to about -2.78/dt. Stiff damping
    (e.g. the x^4 term of the van der Pol variants at |x| ~ 10) otherwise makes
    trajectories blow up numerically and look as if they escaped to infinity.
    The step keeps dt * |eigenvalue| <= 1 over sampled points (margin for
    transients slightly outside the box) and resolves oscillations with at
    least 20 steps per period.
    """
    rng = np.random.default_rng(seed)
    lo, hi = system.region_box(1.05)
    pts = lo + (hi - lo) * rng.random((n, system.n))
    if P is None:
        Ps = [system.param_vector()]
    else:
        P = np.asarray(P, dtype=float)
        Ps = [P] if P.ndim == 1 else list(P[rng.choice(len(P), size=min(len(P), 50), replace=False)])
    rad, wmax = 1e-12, 1e-12
    for Pi in Ps:
        for x in pts[: max(n // len(Ps), 20)]:
            ev = np.linalg.eigvals(system.jac(x, Pi))
            rad = max(rad, float(np.max(np.abs(ev))))
            wmax = max(wmax, float(np.max(np.abs(ev.imag))))
    return float(min(1.0 * safety / rad, 2 * np.pi / (20 * wmax), 0.05))


def integrate_batch(
    system: ODESystem,
    X0: np.ndarray,
    P: np.ndarray | None = None,
    t_end: float = 50.0,
    dt: float | None = None,
    r_escape: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """RK4 for many starting points. X0: (N, n). P: (m,) shared or (N, m) per point.

    ``dt=None`` picks a stable step with :func:`suggest_dt`. Returns final
    states (N, n) and a boolean ``escaped`` mask. Escaped trajectories are
    frozen once their norm exceeds ``r_escape``.
    """
    X = np.array(X0, dtype=float).T.copy()
    if P is None:
        P = system.param_vector()
    P = np.asarray(P, dtype=float)
    if dt is None:
        dt = suggest_dt(system, P)
    Pb = P if P.ndim == 1 else P.T
    lo, hi = system.region_box()
    if r_escape is None:
        r_escape = 10 * float(np.linalg.norm(hi - lo))
    escaped = np.zeros(X.shape[1], dtype=bool)
    steps = int(np.ceil(t_end / dt))
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            live = ~escaped
            if not live.any():
                break
            Xl = X[:, live]
            Pl = Pb if Pb.ndim == 1 else Pb[:, live]
            k1 = _f_batch(system, Xl, Pl)
            k2 = _f_batch(system, Xl + 0.5 * dt * k1, Pl)
            k3 = _f_batch(system, Xl + 0.5 * dt * k2, Pl)
            k4 = _f_batch(system, Xl + dt * k3, Pl)
            Xn = Xl + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = ~np.isfinite(Xn).all(axis=0) | (np.linalg.norm(Xn, axis=0) > r_escape)
            Xn[:, bad] = Xl[:, bad]
            X[:, live] = Xn
            idx = np.flatnonzero(live)
            escaped[idx[bad]] = True
    return X.T, escaped


@dataclass
class BasinMap:
    labels: np.ndarray  # (ny, nx): index of the stable equilibrium, ESCAPED, or len(attractors) for "other"
    extent: tuple[float, float, float, float]
    axes: tuple[str, str]
    attractors: list[Equilibrium]
    params: dict[str, float]

    @property
    def other_label(self) -> int:
        return len(self.attractors)

    def fractions(self) -> dict[str, float]:
        out = {f"eq{i} {a.x.round(3)}": float(np.mean(self.labels == i)) for i, a in enumerate(self.attractors)}
        out["other (e.g. cycle)"] = float(np.mean(self.labels == self.other_label))
        out["escaped"] = float(np.mean(self.labels == ESCAPED))
        return out


def classify_endpoints(X, escaped, attractors, tol) -> np.ndarray:
    labels = np.full(len(X), len(attractors), dtype=int)
    for i, a in enumerate(attractors):
        labels[np.linalg.norm(X - a.x, axis=1) < tol] = i
    labels[escaped] = ESCAPED
    return labels


def basin_map(
    system: ODESystem,
    params: ParamsLike = None,
    axes=(0, 1),
    ranges=None,
    resolution: int = 150,
    t_end: float = 50.0,
    dt: float | None = None,
    fixed=None,
    tol: float | None = None,
) -> BasinMap:
    """Basins of the stable equilibria on a 2D grid of initial conditions.

    Points not converging to a stable equilibrium are labelled "other" (for
    example, attracted by a limit cycle) or ESCAPED.
    """
    if system.n == 1:
        return _basin_line(system, params, ranges, resolution, t_end, dt, tol)
    i, j = axes
    lo, hi = system.region_box()
    if ranges is None:
        ranges = ((lo[i], hi[i]), (lo[j], hi[j]))
    (x0, x1), (y0, y1) = ranges
    gx, gy = np.linspace(x0, x1, resolution), np.linspace(y0, y1, resolution)
    GX, GY = np.meshgrid(gx, gy)
    base = np.zeros(system.n) if fixed is None else np.asarray(fixed, float)
    X0 = np.tile(base, (GX.size, 1))
    X0[:, i], X0[:, j] = GX.ravel(), GY.ravel()

    pd = system.param_dict(params)
    attractors = [e for e in find_equilibria(system, pd, n_starts=80) if e.stable]
    XT, esc = integrate_batch(system, X0, system.param_vector(pd), t_end, dt)
    if tol is None:
        tol = 1e-2 * float(np.linalg.norm(hi - lo))
    labels = classify_endpoints(XT, esc, attractors, tol).reshape(GX.shape)
    return BasinMap(labels, (x0, x1, y0, y1), (system.states[i], system.states[j]), attractors, pd)


def _basin_line(system, params, ranges, resolution, t_end, dt, tol) -> BasinMap:
    """One-state systems: basins on the phase line, stored as a grid one cell high."""
    lo, hi = system.region_box()
    x0, x1 = ranges[0] if ranges else (lo[0], hi[0])
    gx = np.linspace(x0, x1, resolution)
    pd = system.param_dict(params)
    attractors = [e for e in find_equilibria(system, pd, n_starts=80) if e.stable]
    XT, esc = integrate_batch(system, gx[:, None], system.param_vector(pd), t_end, dt)
    if tol is None:
        tol = 1e-2 * float(abs(hi[0] - lo[0]))
    labels = classify_endpoints(XT, esc, attractors, tol).reshape(1, -1)
    return BasinMap(labels, (x0, x1, 0.0, 1.0), (system.states[0], ""), attractors, pd)


def equilibrium_probability_chart(
    system: ODESystem,
    p1: str,
    p1_values,
    p2: str,
    p2_values,
    params: ParamsLike = None,
    target=None,
    n_samples: int = 300,
    t_end: float = 50.0,
    dt: float | None = None,
    tol: float | None = None,
    seed: int = 0,
    chunk: int = 200_000,
) -> np.ndarray:
    """Probability that a random initial condition in the region converges to ``target``.

    Reproduces the probability charts of Kuptsov et al. (2026), Fig. 3.
    Returns an array of shape (len(p2_values), len(p1_values)).
    ``target`` defaults to the origin.
    """
    rng = np.random.default_rng(seed)
    lo, hi = system.region_box()
    target = np.zeros(system.n) if target is None else np.asarray(target, float)
    if tol is None:
        tol = 1e-2 * float(np.linalg.norm(hi - lo))
    base = system.param_dict(params)
    names = list(system.params)
    k1, k2 = names.index(p1), names.index(p2)
    P1, P2 = np.meshgrid(np.asarray(p1_values, float), np.asarray(p2_values, float))
    n_cells = P1.size

    # One batch holds every (parameter cell, sample) pair, split into chunks.
    X0 = lo + (hi - lo) * rng.random((n_cells * n_samples, system.n))
    Pall = np.tile(system.param_vector(base), (n_cells * n_samples, 1))
    Pall[:, k1] = np.repeat(P1.ravel(), n_samples)
    Pall[:, k2] = np.repeat(P2.ravel(), n_samples)
    hit = np.zeros(n_cells * n_samples, dtype=bool)
    if dt is None:
        dt = suggest_dt(system, Pall)
    for s in range(0, len(X0), chunk):
        XT, esc = integrate_batch(system, X0[s:s + chunk], Pall[s:s + chunk], t_end, dt)
        hit[s:s + chunk] = (np.linalg.norm(XT - target, axis=1) < tol) & ~esc
    return hit.reshape(n_cells, n_samples).mean(axis=1).reshape(P1.shape)
