"""Pseudo-arclength continuation of equilibria in one parameter.

Detects and locates three codimension-one events along each branch:

* LP (limit point / fold): the parameter component of the tangent changes sign.
* BP (branch point): det([f_x f_p; t^T]) changes sign (tangent kept oriented).
* H  (Andronov-Hopf): a complex eigenvalue pair crosses the imaginary axis.
  The first Lyapunov coefficient l1 is computed at each Hopf point.

Branch points can be switched onto the other branch (one level deep).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..systems.system import ODESystem, ParamsLike
from .equilibria import classify, find_equilibria, newton, stability_eigenvalues
from .lyapunov import first_lyapunov_coefficient, hopf_type


@dataclass
class SpecialPoint:
    kind: str  # "LP", "BP" or "H"
    param: str
    p: float
    x: np.ndarray
    params: dict[str, float]
    eigenvalues: np.ndarray
    data: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        xs = np.array2string(self.x, precision=5, suppress_small=True)
        extra = ""
        if self.kind == "H":
            extra = f", omega={self.data['omega']:.5g}, l1={self.data['l1']:.4g} ({self.data['type']})"
        return f"{self.kind} at {self.param}={self.p:.6g}, x={xs}{extra}"


@dataclass
class Branch:
    param: str
    params: dict[str, float]
    p: np.ndarray
    x: np.ndarray
    eigenvalues: np.ndarray
    stable: np.ndarray
    special: list[SpecialPoint]
    stop_reason: str = ""

    def __len__(self) -> int:
        return len(self.p)

    def stability_segments(self):
        """Yield (start, stop, is_stable) index ranges of constant stability."""
        if len(self.p) == 0:
            return
        start = 0
        for i in range(1, len(self.p)):
            if self.stable[i] != self.stable[start]:
                yield start, i + 1, bool(self.stable[start])
                start = i
        yield start, len(self.p), bool(self.stable[start])


@dataclass
class Diagram:
    system: str
    param: str
    params: dict[str, float]
    p_range: tuple[float, float]
    branches: list[Branch]
    special: list[SpecialPoint]
    states: list = field(default_factory=list)        # names of the state variables, for labels

    def points(self, kind: str) -> list[SpecialPoint]:
        return [s for s in self.special if s.kind == kind]

    def summary(self) -> str:
        lines = [f"{self.system}: {len(self.branches)} equilibrium branch(es) in {self.param} in {self.p_range}"]
        lines += [f"  {s!r}" for s in sorted(self.special, key=lambda s: s.p)]
        return "\n".join(lines)


class _Curve:
    """Equilibrium curve F(x, p) = 0 in the (n+1)-dimensional space z = (x, p)."""

    def __init__(self, system: ODESystem, param: str, params: ParamsLike):
        self.system = system
        self.param = param
        self.n = system.n
        self.names = list(system.params)
        if param not in self.names:
            raise KeyError(f"Unknown parameter '{param}'")
        self.k = self.names.index(param)
        self.pvec = system.param_vector(params)

    def pv(self, pval: float) -> np.ndarray:
        v = self.pvec.copy()
        v[self.k] = pval
        return v

    def pdict(self, pval: float) -> dict[str, float]:
        return dict(zip(self.names, self.pv(pval).tolist()))

    def F(self, z):
        return self.system.f(z[: self.n], self.pv(z[self.n]))

    def Fz(self, z):
        x, P = z[: self.n], self.pv(z[self.n])
        return np.hstack([self.system.jac(x, P), self.system.dfdp(x, P, self.param)[:, None]])

    def correct(self, z_pred, t, max_iter=15, tol=1e-11):
        """Newton on [F(z); t.(z - z_pred)] = 0. Returns (z, iterations, converged)."""
        z = z_pred.copy()
        for it in range(1, max_iter + 1):
            G = np.append(self.F(z), t @ (z - z_pred))
            if not np.all(np.isfinite(G)):
                return z, it, False
            A = np.vstack([self.Fz(z), t])
            try:
                dz = np.linalg.solve(A, -G)
            except np.linalg.LinAlgError:
                dz = np.linalg.lstsq(A, -G, rcond=None)[0]
            z = z + dz
            if np.linalg.norm(dz) <= tol * (1 + np.linalg.norm(z)):
                ok = np.linalg.norm(self.F(z)) < 1e-8 * (1 + np.linalg.norm(z))
                return z, it, bool(ok)
        return z, max_iter, False

    def tangent(self, z, t_prev=None):
        """Unit tangent at z, oriented to agree with t_prev."""
        A = self.Fz(z)
        if t_prev is None:
            t = np.linalg.svd(A)[2][-1]
            return t / np.linalg.norm(t)
        M = np.vstack([A, t_prev])
        rhs = np.zeros(self.n + 1)
        rhs[-1] = 1.0
        try:
            t = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            t = np.linalg.lstsq(M, rhs, rcond=None)[0]
        return t / np.linalg.norm(t)

    def eig(self, z):
        return stability_eigenvalues(self.system, z[: self.n], self.pv(z[self.n]))


def _hopf_test(ev: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(ev))))
    cplx = ev[np.abs(ev.imag) > 1e-8 * scale]
    if cplx.size == 0:
        return np.nan
    return float(cplx.real[np.argmin(np.abs(cplx.real))])


def _sign(v: float) -> int:
    return 0 if (v == 0 or not np.isfinite(v)) else (1 if v > 0 else -1)


def _trace_curve(
    curve: _Curve,
    z0: np.ndarray,
    t0: np.ndarray,
    p_range: tuple[float, float],
    ds: float,
    ds_min: float,
    ds_max: float,
    max_steps: int,
    region: tuple[np.ndarray, np.ndarray],
    detect: bool,
) -> Branch:
    n = curve.n
    lo, hi = p_range
    zs, ts = [z0], [t0]
    eigs = [curve.eig(z0)]
    special: list[SpecialPoint] = []
    reason = "max steps reached"
    z, t = z0, t0

    def tests(z, t, ev):
        return {
            "lp": t[n],
            "bp": float(np.linalg.det(np.vstack([curve.Fz(z), t]))),
            "nu": int(np.sum(ev.real > 0)),
            "h": _hopf_test(ev),
        }

    cur = tests(z, t, eigs[0])
    for step in range(max_steps):
        z_pred = z + ds * t
        z_new, iters, ok = curve.correct(z_pred, t)
        if not ok or np.linalg.norm(z_new - z) > 3 * ds:
            ds *= 0.5
            if ds < ds_min:
                reason = "step size too small (singular point or sharp turn)"
                break
            continue
        if not (lo - 1e-12 <= z_new[n] <= hi + 1e-12):
            # End the branch exactly on the boundary so branches can be matched there.
            pb = lo if z_new[n] < lo else hi
            w = (pb - z[n]) / (z_new[n] - z[n])
            xg = z[:n] + w * (z_new[:n] - z[:n])
            xb, okb = newton(curve.system, xg, curve.pv(pb))
            if okb and np.linalg.norm(xb - xg) < 3 * ds:
                zb = np.append(xb, pb)
                zs.append(zb)
                ts.append(curve.tangent(zb, t))
                eigs.append(curve.eig(zb))
            reason = "left parameter range"
            break
        if np.any(z_new[:n] < region[0]) or np.any(z_new[:n] > region[1]):
            reason = "left state region"
            break

        t_new = curve.tangent(z_new, t)
        ev_new = curve.eig(z_new)
        new = tests(z_new, t_new, ev_new)

        if detect:
            found = _detect(curve, z, t, ds, cur, new)
            special += found
            for s in sorted(found, key=lambda s: np.linalg.norm(np.append(s.x, s.p) - z)):
                zs.append(np.append(s.x, s.p))
                ts.append(t)
                eigs.append(curve.eig(zs[-1]))

        zs.append(z_new)
        ts.append(t_new)
        eigs.append(ev_new)
        z, t, cur = z_new, t_new, new

        if step > 10 and np.linalg.norm(z - z0) < 0.5 * ds:
            reason = "closed curve"
            break
        if iters <= 3:
            ds = min(ds * 1.4, ds_max)
        elif iters >= 7:
            ds = max(ds * 0.6, ds_min)

    Z = np.array(zs)
    E = np.array(eigs)
    stable = np.array([classify(e)[1] for e in E])
    return Branch(
        param=curve.param,
        params=curve.pdict(float(Z[0, n])),
        p=Z[:, n],
        x=Z[:, :n],
        eigenvalues=E,
        stable=stable,
        special=special,
        stop_reason=reason,
    )


def _locate(curve: _Curve, z, t, h, func, f0, iters=60):
    """Bisect along the predictor direction for a sign change of func(z, t)."""
    a, b = 0.0, h
    fa = f0
    zc, tc = z, t
    for _ in range(iters):
        m = 0.5 * (a + b)
        zc, _, ok = curve.correct(z + m * t, t)
        if not ok:
            break
        tc = curve.tangent(zc, t)
        fm = func(zc, tc)
        if not np.isfinite(fm):
            break
        if _sign(fm) == 0:
            break
        if _sign(fm) == _sign(fa):
            a, fa = m, fm
        else:
            b = m
        if abs(b - a) < 1e-13 * max(1.0, abs(h)):
            break
    return zc, tc


def _detect(curve: _Curve, z, t, h, cur, new) -> list[SpecialPoint]:
    n = curve.n
    out: list[SpecialPoint] = []

    def make(kind, zc, tc, data=None):
        ev = curve.eig(zc)
        ev = ev[np.lexsort((ev.imag, -ev.real))]
        return SpecialPoint(kind, curve.param, float(zc[n]), zc[:n].copy(), curve.pdict(float(zc[n])), ev, data or {})

    if _sign(cur["lp"]) * _sign(new["lp"]) < 0:
        zc, tc = _locate(curve, z, t, h, lambda zz, tt: tt[n], cur["lp"])
        out.append(make("LP", zc, tc))

    if _sign(cur["bp"]) * _sign(new["bp"]) < 0:
        f = lambda zz, tt: float(np.linalg.det(np.vstack([curve.Fz(zz), tt])))
        zc, tc = _locate(curve, z, t, h, f, cur["bp"])
        out.append(make("BP", zc, tc, {"tangent": tc.copy()}))

    if cur["nu"] != new["nu"] and _sign(cur["h"]) * _sign(new["h"]) < 0:
        f = lambda zz, tt: _hopf_test(curve.eig(zz))
        zc, tc = _locate(curve, z, t, h, f, cur["h"])
        try:
            l1, omega = first_lyapunov_coefficient(curve.system, zc[:n], curve.pv(zc[n]))
            data = {"omega": omega, "l1": l1, "type": hopf_type(l1)}
        except (ValueError, np.linalg.LinAlgError):
            data = {"omega": np.nan, "l1": np.nan, "type": "unknown"}
        out.append(make("H", zc, tc, data))
    return out


def _defaults(system, param, p_range, ds, ds_max):
    if p_range is None:
        p_range = system.param_ranges.get(param)
        if p_range is None:
            raise ValueError(f"Give p_range for '{param}' (no default range in the system).")
    lo, hi = map(float, p_range)
    width = hi - lo
    ds = 0.01 * width if ds is None else ds
    ds_max = 0.05 * width if ds_max is None else ds_max
    return (lo, hi), ds, ds_max, 1e-9 * width


def continue_equilibrium(
    system: ODESystem,
    x0,
    param: str,
    params: ParamsLike = None,
    p_range=None,
    direction: int = 1,
    ds: float | None = None,
    ds_max: float | None = None,
    max_steps: int = 5000,
    region_scale: float = 3.0,
    detect: bool = True,
) -> Branch:
    """Follow the equilibrium through x0 at the current value of ``param``.

    ``direction=+1`` starts towards increasing ``param`` and ``-1`` towards
    decreasing; after a fold the branch turns back as it should.
    """
    (lo, hi), ds, ds_max, ds_min = _defaults(system, param, p_range, ds, ds_max)
    curve = _Curve(system, param, params)
    p0 = float(curve.pvec[curve.k])
    x, ok = newton(system, x0, curve.pv(p0))
    if not ok:
        raise ValueError("Starting point is not close to an equilibrium.")
    z0 = np.append(x, p0)
    t0 = curve.tangent(z0)
    lead = t0[curve.n] if abs(t0[curve.n]) > 1e-10 else t0[0]
    if lead * direction < 0:
        t0 = -t0
    region = system.region_box(region_scale)
    return _trace_curve(curve, z0, t0, (lo, hi), ds, ds_min, ds_max, max_steps, region, detect)


def _join(backward: Branch, forward: Branch) -> Branch:
    """Join a backward and a forward branch from the same start point."""
    def cat(a, b):
        return np.concatenate([a[::-1], b[1:]])

    return Branch(
        param=forward.param,
        params=forward.params,
        p=cat(backward.p, forward.p),
        x=cat(backward.x, forward.x),
        eigenvalues=cat(backward.eigenvalues, forward.eigenvalues),
        stable=cat(backward.stable, forward.stable),
        special=backward.special + forward.special,
        stop_reason=f"backward: {backward.stop_reason}; forward: {forward.stop_reason}",
    )


def _covered(x0, p0, branches, scale, tol=5e-3) -> bool:
    """True if (x0, p0) lies on one of the branches.

    Distances are measured to the branch polyline in coordinates normalised by
    ``scale = (xscale, pscale)``, so steep and flat branches are treated alike.
    """
    xs, ps = scale
    q = np.append(np.asarray(x0) / xs, p0 / ps)
    for b in branches:
        if len(b.p) < 2:
            continue
        P = np.hstack([b.x / xs, b.p[:, None] / ps])
        A, B = P[:-1], P[1:]
        AB = B - A
        L2 = np.einsum("ij,ij->i", AB, AB)
        w = np.clip(np.einsum("ij,ij->i", q - A, AB) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
        d = np.linalg.norm(A + w[:, None] * AB - q, axis=1)
        if d.min() < tol:
            return True
    return False


def _is_duplicate(new: Branch, branches, scale) -> bool:
    if len(new.p) < 4:
        return True
    idx = [len(new.p) // 4, len(new.p) // 2, 3 * len(new.p) // 4]
    return all(_covered(new.x[i], new.p[i], branches, scale) for i in idx)


def switch_branch(system: ODESystem, bp: SpecialPoint, p_range=None, ds=None, ds_max=None, region_scale=3.0) -> list[Branch]:
    """Start the other branch through a branch point, in both directions."""
    (lo, hi), ds, ds_max, ds_min = _defaults(system, bp.param, p_range, ds, ds_max)
    curve = _Curve(system, bp.param, bp.params)
    zb = np.append(bp.x, bp.p)
    t_old = bp.data["tangent"]
    V = np.linalg.svd(curve.Fz(zb))[2][-2:]
    cands = [v - (v @ t_old) * t_old for v in V]
    d = max(cands, key=np.linalg.norm)
    d = d / np.linalg.norm(d)
    region = system.region_box(region_scale)
    out = []
    for sgn in (1, -1):
        dd = sgn * d
        z_start = zb + ds * dd
        z0, _, ok = curve.correct(z_start, dd)
        if not ok:
            continue
        t0 = curve.tangent(z0)
        if t0 @ dd < 0:
            t0 = -t0
        out.append(_trace_curve(curve, z0, t0, (lo, hi), ds, ds_min, ds_max, 5000, region, True))
    return out


def _dedupe_special(points: list[SpecialPoint], width: float, xscale: float) -> list[SpecialPoint]:
    def close(a, b, k=1.0):
        return abs(a.p - b.p) < 1e-6 * k * max(width, 1.0) and np.linalg.norm(a.x - b.x) < 1e-5 * k * max(xscale, 1.0)

    kept: list[SpecialPoint] = []
    for s in points:
        if not any(s.kind == k.kind and close(s, k) for k in kept):
            kept.append(s)
    # A symmetric branch (e.g. the parabola of a pitchfork) turns exactly at the
    # branch point, which also registers as a fold. Report it as BP only.
    bps = [s for s in kept if s.kind == "BP"]
    kept = [s for s in kept if not (s.kind == "LP" and any(close(s, b, 100.0) for b in bps))]
    return sorted(kept, key=lambda s: s.p)


def bifurcation_diagram_1d(
    system: ODESystem,
    param: str,
    p_range=None,
    params: ParamsLike = None,
    n_seed_values: int = 5,
    n_starts: int = 120,
    switch: bool = True,
    ds: float | None = None,
    ds_max: float | None = None,
    region_scale: float = 3.0,
) -> Diagram:
    """All equilibrium branches in ``param`` over ``p_range``, with special points.

    Equilibria are seeded at several parameter values, each new one is
    continued both ways, and branch points are switched (one level).
    """
    (lo, hi), ds, ds_max, _ = _defaults(system, param, p_range, ds, ds_max)
    base = system.param_dict(params)
    rlo, rhi = system.region_box()
    xscale = float(np.max(rhi - rlo))
    tol = (rhi - rlo, hi - lo)  # per-coordinate normalisation for branch matching

    # Seed at both ends and at interior values offset from round numbers, so a
    # seed does not land exactly on a bifurcation (e.g. a pitchfork at 0).
    seeds = np.linspace(lo, hi, max(n_seed_values, 2))
    seeds[1:-1] += 0.0137 * (hi - lo)
    branches: list[Branch] = []
    for ps in seeds:
        pd = dict(base, **{param: float(ps)})
        for eq in find_equilibria(system, pd, n_starts=n_starts):
            if eq.kind == "non-hyperbolic" or _covered(eq.x, ps, branches, tol):
                continue
            kw = dict(p_range=(lo, hi), ds=ds, ds_max=ds_max, region_scale=region_scale)
            fwd = continue_equilibrium(system, eq.x, param, pd, direction=1, **kw)
            bwd = continue_equilibrium(system, eq.x, param, pd, direction=-1, **kw)
            branches.append(_join(bwd, fwd))

    if switch:
        for bp in [s for b in list(branches) for s in b.special if s.kind == "BP"]:
            for nb in switch_branch(system, bp, (lo, hi), ds, ds_max, region_scale):
                if not _is_duplicate(nb, branches, tol):
                    branches.append(nb)

    special = _dedupe_special([s for b in branches for s in b.special], hi - lo, xscale)
    return Diagram(system.name, param, base, (lo, hi), branches, special, list(system.states))
