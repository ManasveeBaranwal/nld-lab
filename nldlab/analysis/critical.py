"""Critical parameter values from the exact analysis: where bifurcations happen, and why.

For each equilibrium known in closed form, the bifurcation conditions are written symbolically:

    fold or branch point    det J = 0
    Hopf (2 states)         trace J = 0 with det J > 0
    Hopf (3 states)         a1 a2 - a3 = 0 with a1, a3 > 0   (Routh-Hurwitz, J's polynomial l^3 + a1 l^2 + a2 l + a3)
    Bautin (2 states)       the first Lyapunov coefficient of a Hopf point changes sign

Each condition is solved for each parameter, the others held at their values. The result keeps the condition
itself as the justification, e.g. "Hopf: trace J = lam = 0".
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sympy as sp

from ..systems import ODESystem
from .symbolic import MAX_CLOSED_FORM_OPS, _with_timeout, symbolic_equilibria


@dataclass
class Critical:
    param: str
    value: float
    kind: str           # "fold or branch point" | "Hopf" | "Bautin"
    condition: str      # the equation that gives it, as text
    source: str         # "exact" | "normal form"
    equilibrium: str = ""

    def text(self) -> str:
        v = 0.0 if abs(self.value) < 1e-12 else self.value
        return f"{self.kind} at {self.param} = {v:.4g} ({self.condition})"


def _grid(v: float, n: int = 81) -> np.ndarray:
    s = max(1.0, abs(v))
    near = np.linspace(v - 5 * s, v + 5 * s, n)
    far = s * np.geomspace(6, 100, 10)
    g = np.sort(np.concatenate([v - far[::-1], near, v + far]))
    return g + 0.00731 * (near[1] - near[0])


def _roots(fn, v: float) -> list[float]:
    """Real roots of a scalar function near and far from v (sign changes, refined)."""
    from scipy.optimize import brentq
    g = _grid(v)
    with np.errstate(all="ignore"):
        y = np.array([_safe(fn, x) for x in g])
    out = []
    for i in range(len(g) - 1):
        a, b = y[i], y[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0:
            continue
        if a == 0:
            out.append(g[i])
            continue
        try:
            r = brentq(lambda x: _safe(fn, x), g[i], g[i + 1], xtol=1e-12)
        except (ValueError, RuntimeError):
            continue
        # a sign change across a pole is not a root
        if abs(_safe(fn, r)) < 1e-6 * (1 + abs(a) + abs(b)):
            out.append(r)
    merged = []
    for r in sorted(out):
        if not merged or abs(r - merged[-1]) > 1e-6 * max(1.0, abs(r)):
            merged.append(r)
    return merged


def _safe(fn, x):
    try:
        val = complex(fn(x))
    except (ZeroDivisionError, ValueError, OverflowError, TypeError):
        return np.nan
    return val.real if abs(val.imag) < 1e-9 * (1 + abs(val.real)) else np.nan


def _clean(e) -> str:
    return sp.sstr(e).replace("**", "^")


def critical_inline(system: ODESystem, timeout: float = 10.0) -> dict:
    """{'criticals': [Critical...], 'note': str}. Runs SymPy, so use critical_values() to isolate it."""
    t0 = time.time()
    from .symbolic import isolated
    eqs, _ = isolated(system, symbolic_equilibria(system, timeout))
    if eqs is None:
        return {"criticals": [], "note": "No closed-form equilibria within the time limit."}
    if max((sp.count_ops(v) for sol in eqs for v in sol.values()), default=0) > MAX_CLOSED_FORM_OPS:
        return {"criticals": [], "note": "The equilibria have no compact closed form."}
    lam = sp.Symbol("l_")
    psyms = {s.name: s for s in system.p_sym}
    defaults = system.params
    out: list[Critical] = []

    def conditions():
        conds = []
        for k, sol in enumerate(eqs):
            subs = {s: sol[s.name] for s in system.x_sym}
            J = sp.simplify(system.jac_expr.subs(subs))
            where = ", ".join(f"{s.name} = {_clean(sol[s.name])}" for s in system.x_sym)
            det = sp.factor(sp.simplify(J.det()))
            conds.append(("fold or branch point", det, f"det J = {_clean(det)} = 0", [], where, sol))
            if system.n == 2:
                tr = sp.simplify(J.trace())
                conds.append(("Hopf", tr, f"trace J = {_clean(tr)} = 0, det J > 0", [det], where, sol))
            elif system.n == 3:
                c = sp.Poly(J.charpoly(lam).as_expr(), lam).all_coeffs()      # [1, a1, a2, a3]
                a1, a2, a3 = (sp.simplify(x) for x in c[1:])
                h = sp.factor(sp.simplify(a1 * a2 - a3))
                conds.append(("Hopf", h, f"a1 a2 - a3 = {_clean(h)} = 0 (Routh-Hurwitz)", [a1, a3], where, sol))
        return conds

    conds = _with_timeout(conditions, max(1.0, timeout - (time.time() - t0)))
    if conds is None:
        return {"criticals": [], "note": "The bifurcation conditions took too long to write down."}

    from .firstlook import _odd_part
    for kind, expr, text, positive, where, sol in conds:
        expr = _odd_part(expr)              # det J = sqrt(D): two equilibria meet where D changes sign
        if expr is None or expr == 0 or not expr.free_symbols & set(psyms.values()):
            continue
        for p, ps in psyms.items():
            if ps not in expr.free_symbols:
                continue
            others = {psyms[q]: v for q, v in defaults.items() if q != p}
            f = sp.lambdify(ps, expr.subs(others), "numpy")
            side = [sp.lambdify(ps, c.subs(others), "numpy") for c in positive]
            eq_vals = [sp.lambdify(ps, sol[s.name].subs(others), "numpy") for s in system.x_sym]
            for r in _roots(f, defaults[p]):
                if any(not (_safe(g, r) > 0) for g in side):            # e.g. det J > 0 for a Hopf point
                    continue
                h = 1e-6 * max(1.0, abs(r))       # at a fold the equilibrium exists on one side only
                if not any(all(np.isfinite(_safe(g, r + d)) for g in eq_vals) for d in (0.0, h, -h)):
                    continue                          # the equilibrium must exist (be real)
                if _equation_vanishes(system, {**defaults, p: float(r)}):
                    continue        # a whole equation vanishes there: a degenerate system, not a bifurcation
                if kind.startswith("fold"):
                    from .equilibria import line_of_equilibria
                    prm = {**defaults, p: float(r)}
                    def _near(g):                      # tiny imaginary parts at the edge of existence
                        try:
                            z = complex(g(r + 0j))
                        except (ZeroDivisionError, ValueError, OverflowError, TypeError):
                            return np.nan
                        return z.real if abs(z.imag) < 1e-6 * (1 + abs(z.real)) else np.nan
                    xv = np.array([_near(g) for g in eq_vals])
                    if np.all(np.isfinite(xv)) and line_of_equilibria(system, xv, prm):
                        continue    # a curve of equilibria (Lorenz at beta = 0): degenerate, not a fold
                out.append(Critical(p, float(r), kind, text, "exact", where))

    if system.n == 2:
        out += _bautin(system, [c for c in out if c.kind == "Hopf"], eqs)
    # one entry per (parameter, kind, value)
    seen, uniq = set(), []
    for c in sorted(out, key=lambda c: (c.param, c.value)):
        key = (c.param, c.kind, round(c.value, 6))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return {"criticals": uniq, "note": ""}


def _equation_vanishes(system: ODESystem, params: dict) -> bool:
    """True when some f_i is identically 0 at these parameter values (checked at random states)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(system.n, 12)) * 2
    with np.errstate(all="ignore"):
        F = np.stack([np.asarray(fn(*X, *system.param_vector(params))) * np.ones(12) for fn in system._f_funcs])
    return bool(np.any(np.all(np.abs(F) < 1e-12, axis=1)))


def _bautin(system: ODESystem, hopfs: list[Critical], eqs) -> list[Critical]:
    """Where the first Lyapunov coefficient of a Hopf point changes sign, as another parameter varies."""
    from scipy.optimize import brentq

    from .equilibria import linear_centre, newton
    from .lyapunov import first_lyapunov_coefficient
    out = []
    defaults = system.params
    for h in hopfs:
        for q in defaults:
            if q == h.param:
                continue

            def l1_at(qv, h=h, q=q):
                prm = {**defaults, q: float(qv)}

                def tr(pv):
                    pp = {**prm, h.param: float(pv)}
                    x = _eq_numeric(system, eqs, h.equilibrium, pp)
                    return np.nan if x is None else float(np.trace(system.jac(x, pp)))
                try:
                    lo, hi = h.value - 0.5 * max(1.0, abs(h.value)), h.value + 0.5 * max(1.0, abs(h.value))
                    pv = brentq(tr, lo, hi, xtol=1e-12)
                    pp = {**prm, h.param: pv}
                    x = _eq_numeric(system, eqs, h.equilibrium, pp)
                    if x is None:
                        return np.nan
                    x, ok = newton(system, x, pp)
                    if not ok or linear_centre(system, x, pp):
                        return np.nan
                    return first_lyapunov_coefficient(system, x, pp)[0]
                except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError):
                    return np.nan

            g = _grid(defaults[q], n=31)[::2]
            vals = [l1_at(x) for x in g]
            for i in range(len(g) - 1):
                a, b = vals[i], vals[i + 1]
                if np.isfinite(a) and np.isfinite(b) and a * b < 0:
                    try:
                        r = brentq(l1_at, g[i], g[i + 1], xtol=1e-10)
                    except (ValueError, RuntimeError):
                        continue
                    out.append(Critical(q, float(r), "Bautin",
                                        f"the first Lyapunov coefficient of the Hopf in {h.param} changes sign (l1 = 0)",
                                        "normal form", h.equilibrium))
    return out


def _eq_numeric(system, eqs, where: str, params: dict):
    """The closed-form equilibrium named by 'where', evaluated at params."""
    subs = {s: params[s.name] for s in system.p_sym}
    for sol in eqs:
        w = ", ".join(f"{s.name} = {_clean(sol[s.name])}" for s in system.x_sym)
        if w == where:
            try:
                x = np.array([complex(sol[s.name].subs(subs)) for s in system.x_sym])
            except (TypeError, ValueError):
                return None
            if np.all(np.abs(x.imag) < 1e-9) and np.all(np.isfinite(x.real)):
                return x.real
            return None
    return None


_CACHE: dict = {}


def critical_values(system: ODESystem, timeout: float = 15.0) -> dict:
    """critical_inline in a separate process with a hard time limit (SymPy cannot be interrupted)."""
    import json
    key = (json.dumps(system.to_dict(), sort_keys=True, default=str), float(timeout))
    if key in _CACHE:
        return _CACHE[key]
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
    try:
        r = subprocess.run([sys.executable, "-m", "nldlab.analysis._symbolic_worker", "critical"],
                           input=pickle.dumps((system.to_dict(), timeout)), capture_output=True,
                           timeout=timeout + 60, env=env, creationflags=flags)
        if r.returncode == 0:
            res = pickle.loads(r.stdout)
            res["criticals"] = [Critical(**c) for c in res["criticals"]]
        else:
            res = {"criticals": [], "note": "The exact analysis failed: "
                   + (r.stderr.decode(errors="replace").strip().splitlines() or ["?"])[-1][:200]}
    except subprocess.TimeoutExpired:
        res = {"criticals": [], "note": f"The exact analysis did not finish within {timeout:.0f} s."}
    _CACHE[key] = res
    return res


def to_plain(res: dict) -> dict:
    return {"criticals": [asdict(c) for c in res["criticals"]], "note": res.get("note", "")}
