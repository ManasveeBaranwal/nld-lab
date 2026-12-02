"""First look: what can be said about a system from its equations, before choosing parameter values.

    reading       states, parameters, polynomial degree, how each parameter enters
    structure     symmetries, invariant sets (positivity), divergence
    scaling       parameters that rescaling of time and states can set to 1 (how many really matter)
    equilibria    closed-form equilibria and when they exist (are real)
    stability     the stability conditions of each equilibrium (trace/det, Routh-Hurwitz)
    conditions    fold and Hopf conditions, solved for each parameter where possible
    codim2        Bogdanov-Takens / zero-Hopf, Bautin and cusp points in the chosen pair of parameters
    plane         the chosen pair, a box around the organising points, and a map of the regions
                  (number and stability of equilibria) with the bifurcation curves
    boundedness   trapping ball and escape test (numerical)
    timescales    rates and periods at the equilibria, and a time step
    region        a box of states where the dynamics happen over the parameter box
    defaults      whether the values sit on a bifurcation, and suggested values

Everything is plain JSON (no pickles), so it is stored in the project and exported safely. Each fact says
where it comes from: "exact" (closed form), "normal form", or "numerical".
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp

from ..systems import ODESystem
from .equilibria import classify, line_of_equilibria, linear_centre
from .symbolic import MAX_CLOSED_FORM_OPS, _with_timeout, symbolic_equilibria
from .. import tex as T

MAX_TEXT_OPS = 45
ENGINE = 4                 # bump when the analysis changes, so saved first looks are recomputed          # longer formulas are summarised instead of printed


def look_key(system: ODESystem, signs: dict | None = None) -> str:
    """Depends on the equations and values only (not the ranges or region), so ranges can change freely."""
    d = system.to_dict()
    key = {"states": d["states"], "params": d["params"], "equations": d["equations"], "signs": signs or {},
           "engine": ENGINE}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]


def equations_key(system: ODESystem) -> str:
    """Depends on the equations only (what the AI recognises does not change with the values)."""
    d = system.to_dict()
    key = {"states": d["states"], "params": sorted(d["params"]), "equations": d["equations"]}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _txt(e) -> str:
    return sp.sstr(e).replace("**", "^")


def _short(e) -> str | None:
    return _txt(e) if sp.count_ops(e) <= MAX_TEXT_OPS else None


def _fact(label: str, text: str, source: str = "exact", **extra) -> dict:
    return {"label": label, "text": text, "source": source, **extra}


def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 6) if np.isfinite(x) else None


def _nice(x: float, up: bool) -> float:
    if x == 0 or not np.isfinite(x):
        return 0.0
    mag = 10 ** (np.floor(np.log10(abs(x))) - 1)
    return float(f"{(np.ceil if up else np.floor)(x / mag) * mag:.6g}")


# ====================================================================== reading and structure
def reading(system: ODESystem) -> dict:
    xs = list(system.x_sym)
    degs, poly = [], True
    for f in system.f_expr:
        try:
            degs.append(sp.Poly(f, *xs).total_degree())
        except sp.PolynomialError:
            poly = False
            degs.append(None)
    roles = {}
    for p in system.p_sym:
        where, kinds = [], set()
        for s, f in zip(xs, system.f_expr):
            if p not in f.free_symbols:
                continue
            where.append(s.name)
            d = sp.diff(f, p)
            if p in d.free_symbols:
                kinds.add("nonlinear")
            elif d.free_symbols & set(xs):
                kinds.add("rate")
            else:
                kinds.add("input")
        role = ("enters nonlinearly" if "nonlinear" in kinds else
                "multiplies state terms (a rate, gain or coupling)" if "rate" in kinds else
                "adds a constant (an input, forcing or threshold)")
        roles[p.name] = {"equations": where, "role": role}
    facts = [_fact("Size", f"{system.n} state{'s' if system.n > 1 else ''} ({', '.join(system.states)}), "
                           f"{len(system.params)} parameter{'s' if len(system.params) != 1 else ''}"
                           + (f" ({', '.join(system.params)})" if system.params else "") + ".")]
    facts.append(_fact("Form", f"Polynomial of degree {max(degs)} in the states." if poly else
                       "Not polynomial in the states (closed forms may not exist)."))
    for p, r in roles.items():
        facts.append(_fact(f"Parameter {p}", f"{r['role']}; appears in d{'/dt, d'.join(r['equations'])}/dt."))
    return {"polynomial": poly, "degree": max(degs) if poly else None, "roles": roles, "facts": facts}


def structure(system: ODESystem, budget: float = 4.0) -> list[dict]:
    xs = list(system.x_sym)
    f = list(system.f_expr)
    facts = []

    def zero(e) -> bool:
        e = sp.expand(e)
        if e == 0:
            return True
        return sp.count_ops(e) < 200 and sp.simplify(e) == 0

    t0 = time.time()
    syms = []
    for signs in itertools.product((1, -1), repeat=system.n) if system.n <= 4 else []:
        if all(s == 1 for s in signs) or time.time() - t0 > budget:
            continue
        sub = {x: s * x for x, s in zip(xs, signs)}
        if all(zero(fi.subs(sub, simultaneous=True) - s * fi) for fi, s in zip(f, signs)):
            syms.append(signs)
    for signs in syms:
        flip = [x.name for x, s in zip(xs, signs) if s == -1]
        facts.append(_fact("Symmetry", f"Unchanged under {', '.join(flip)} → −{', −'.join(flip)}: equilibria come in "
                           "mirror pairs, and on the symmetric branch folds become pitchforks.", sym=flip))
    inv = [x.name for x, fi in zip(xs, f) if zero(fi.subs(x, 0))]
    if inv:
        if len(inv) == system.n:
            txt = ("Each state that starts at 0 stays at 0, so a state that starts positive stays positive "
                   "(typical of concentrations and populations).")
        else:
            txt = f"{', '.join(n + ' = 0' for n in inv)} {'is' if len(inv) == 1 else 'are'} invariant: once there, always there."
        facts.append(_fact("Invariant sets", txt, invariant=inv))
    div = sp.simplify(sum(sp.diff(fi, x) for fi, x in zip(f, xs)))
    if div == 0:
        facts.append(_fact("Divergence", "0: the flow preserves area/volume, so there are no attractors"
                           + (" (a Hamiltonian system)." if system.n == 2 else ".")))
    elif not (div.free_symbols & set(xs)):
        val = (float(div.subs(dict(zip(system.p_sym, system.param_vector()))))
               if div.free_symbols <= set(system.p_sym) else np.nan)
        facts.append(_fact("Divergence", f"div f = {_txt(div)}, the same everywhere"
                           + (f" ({val:.3g} at the values): volumes {'shrink' if val < 0 else 'grow'}, "
                              f"so the flow is {'dissipative' if val < 0 else 'expanding'}." if np.isfinite(val) else ".")))
    else:
        s = _short(div)
        facts.append(_fact("Divergence", f"div f = {s}." if s else "div f depends on the state (long formula)."))
    return facts


def scaling(system: ODESystem) -> dict:
    """Which parameters can be set to 1 by rescaling time and states (x -> a^e x, t -> a^tau t, p -> a^q p)."""
    xs, ps = list(system.x_sym), list(system.p_sym)
    n, m = len(xs), len(ps)
    if not m:
        return {"essential": 0, "removable": [], "facts": []}
    rows = []
    for i, f in enumerate(system.f_expr):
        try:
            P = sp.Poly(sp.expand(f), *(xs + ps))
        except sp.PolynomialError:
            return {"essential": m, "removable": [], "facts": [_fact(
                "Rescaling", "Not checked: the equations are not polynomial in the states and parameters.", "exact")]}
        for mon, _ in P.terms():
            row = [0] * (n + 1 + m)
            for k, e in enumerate(mon[:n]):
                row[k] += e
            row[i] -= 1
            row[n] += 1
            for k, e in enumerate(mon[n:]):
                row[n + 1 + k] += e
            rows.append(row)
    basis = sp.Matrix(rows).nullspace() if rows else []
    if not basis:
        return {"essential": m, "removable": [], "facts": [_fact(
            "Rescaling", f"No rescaling removes a parameter: all {m} matter.")]}
    B = sp.Matrix.hstack(*basis)                       # (n + 1 + m) x k
    Q = B[n + 1:, :]
    # prefer setting to 1 the parameters that enter as rates over inputs, and later ones first
    order = sorted(range(m), key=lambda j: (0 if len(system.f_expr) and any(
        ps[j] in fi.free_symbols for fi in system.f_expr) else 1, -j))
    _, piv = Q.T.extract(list(range(Q.shape[1])), order).rref()
    removable = [ps[order[c]].name for c in piv]
    facts = []
    for c in piv:
        j = order[c]
        # a scaling with q_j != 0
        for vec in basis:
            if vec[n + 1 + j] != 0:
                moved = (["time"] if vec[n] != 0 else []) + [xs[k].name for k in range(n) if vec[k] != 0]
                facts.append(_fact("Rescaling", f"{ps[j].name} can be set to 1 or −1 by rescaling "
                                   f"{', '.join(moved) if moved else 'the other parameters'}.", scaling=[str(v) for v in vec]))
                break
    ess = m - len(removable)
    facts.insert(0, _fact("Rescaling", f"{ess} of the {m} parameters really matter; for "
                          f"{', '.join(removable)} only the sign matters, the size just changes units."
                          if removable else f"All {m} parameters matter."))
    return {"essential": ess, "removable": removable, "facts": facts}


# ====================================================================== equilibria and conditions
def _existence(expr) -> list[str]:
    conds = set()
    for a in sp.preorder_traversal(expr):
        if isinstance(a, sp.Pow) and isinstance(a.exp, sp.Rational) and a.exp.q % 2 == 0:
            conds.add(f"{_txt(a.base)} ≥ 0")
    den = sp.denom(sp.together(expr))
    if den.free_symbols:
        conds.add(f"{_txt(den)} ≠ 0")
    return sorted(conds)


def _odd_part(e):
    """The factors of e that can change sign (odd multiplicity, depending on the parameters), or None.
    det J = A^2 never changes sign, so it is not a fold; poles (denominators) are not bifurcations."""
    if e is None:
        return None
    num, _ = sp.fraction(sp.together(e))
    try:
        _, facs = sp.factor_list(num)
    except (sp.PolynomialError, NotImplementedError, ValueError):
        return e
    keep = [f for f, m in facs if sp.Rational(m).p % 2 == 1 and f.free_symbols]     # D^(1/2) keeps D
    # sqrt(D) = 0 is where two equilibria meet; D itself changes sign there, so use D
    keep = [f.base if isinstance(f, sp.Pow) and f.exp == sp.Rational(1, 2) else f for f in keep]
    return sp.Mul(*keep) if keep else None


class Closed:
    """Closed-form equilibria with numerical evaluators over all parameters."""

    def __init__(self, system: ODESystem, eqs: list[dict]):
        self.system, self.eqs = system, eqs
        ps = list(system.p_sym)
        lam = sp.Symbol("l_")
        self.x_fn, self.cond = [], []
        self.text = []
        for sol in eqs:
            subs = {s: sol[s.name] for s in system.x_sym}
            self.x_fn.append(sp.lambdify(ps, [sol[s.name] for s in system.x_sym], "numpy"))
            J = system.jac_expr.subs(subs)
            c = sp.Poly(J.charpoly(lam).as_expr(), lam).all_coeffs()[1:]      # a1 .. an
            c = [sp.simplify(a) for a in c]
            det = sp.factor(c[-1])            # a_n = (-1)^n det J
            item = {"fold": det, "hopf": None, "hopf_side": []}
            if system.n == 2:
                item["hopf"], item["hopf_side"] = sp.simplify(-c[0]), [c[1]]          # trace J = -a1, det J = a2
            elif system.n == 3:
                item["hopf"], item["hopf_side"] = sp.factor(sp.simplify(c[0] * c[1] - c[2])), [c[0], c[2]]
            item["coeffs"] = c
            item["fold_odd"], item["hopf_odd"] = _odd_part(item["fold"]), _odd_part(item["hopf"])
            self.cond.append({k: (sp.lambdify(ps, item[k + "_odd"], "numpy") if item[k + "_odd"] is not None else None)
                              for k in ("fold", "hopf")})
            self.cond[-1]["hopf_side"] = [sp.lambdify(ps, v, "numpy") for v in item["hopf_side"]]
            self.text.append(item)

    def x(self, k: int, pv) -> np.ndarray | None:
        try:
            v = np.array(self.x_fn[k](*pv), dtype=complex).ravel()
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            return None
        if np.all(np.isfinite(v)) and np.all(np.abs(v.imag) <= 1e-9 * (1 + np.abs(v.real))):
            return v.real
        return None

    def x_near(self, k: int, pv, tol: float = 1e-6) -> np.ndarray | None:
        """Like x, but accepts a tiny imaginary part (at a fold the square root's argument is ~0)."""
        try:
            v = np.array(self.x_fn[k](*pv), dtype=complex).ravel()
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            return None
        if np.all(np.isfinite(v)) and np.all(np.abs(v.imag) <= tol * (1 + np.abs(v.real))):
            return v.real
        return None

    def raw(self, k: int, which: str, pv) -> float:
        fn = self.cond[k][which]
        if fn is None:
            return np.nan
        try:
            v = complex(fn(*pv))
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            return np.nan
        return v.real if abs(v.imag) <= 1e-9 * (1 + abs(v.real)) else np.nan

    def value(self, k: int, which: str, pv) -> float:
        fn = self.cond[k][which]
        if fn is None:
            return np.nan
        if which == "fold":
            return self.raw(k, which, pv)          # defined on both sides of the fold
        if self.x(k, pv) is None:
            return np.nan
        try:
            v = complex(fn(*pv))
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            return np.nan
        if abs(v.imag) > 1e-9 * (1 + abs(v.real)):
            return np.nan
        if which == "hopf":
            try:
                if any(not (complex(g(*pv)).real > 0) for g in self.cond[k]["hopf_side"]):
                    return np.nan
            except (ZeroDivisionError, ValueError, TypeError, OverflowError):
                return np.nan
        return v.real

    def equilibria(self, pv) -> list[np.ndarray]:
        out = []
        for k in range(len(self.eqs)):
            x = self.x(k, pv)
            if x is not None and all(np.linalg.norm(x - y) > 1e-9 * (1 + np.linalg.norm(y)) for y in out):
                out.append(x)
        return out


def equilibria_facts(system: ODESystem, closed: Closed | None, note: str) -> tuple[list[dict], list[dict], list[dict]]:
    if closed is None:
        return [_fact("Equilibria", note or "No closed form: equilibria are found numerically.", "numerical")], [], []
    eq_facts, stab, conds = [], [], []
    ps = list(system.p_sym)
    for k, sol in enumerate(closed.eqs):
        where = ", ".join(f"{s.name} = {_txt(sol[s.name])}" for s in system.x_sym)
        ex = sorted({c for s in system.x_sym for c in _existence(sol[s.name])})
        eq_facts.append(_fact(f"Equilibrium E{k + 1}", where + (f" (exists when {' and '.join(ex)})" if ex else
                                                                " (exists for all parameter values)"), eq=k,
                              tex=",\\ ".join(f"{T.name(s.name)} = {T.expr(sol[s.name])}" for s in system.x_sym),
                              tex_note=("exists when " + " and ".join(ex)) if ex else "exists for all parameter values"))
        item = closed.text[k]
        c = item["coeffs"]
        def tx(e):
            return T.expr(e) if sp.count_ops(e) <= 3 * MAX_TEXT_OPS else r"\dots"
        if system.n == 1:
            s = _short(-c[0])
            stab.append(_fact(f"E{k + 1} stable when", f"f'(x) = {s} < 0" if s else "f'(x) < 0 (long formula)", eq=k,
                              tex=f"f'(x^*) = {tx(-c[0])} < 0"))
        elif system.n == 2:
            tr, dt = _short(-c[0]), _short(c[1])
            stab.append(_fact(f"E{k + 1} stable when", f"trace J = {tr or '(long)'} < 0 and det J = {dt or '(long)'} > 0",
                              eq=k, tex=rf"\operatorname{{tr}} J = {tx(-c[0])} < 0,\quad \det J = {tx(c[1])} > 0"))
        else:
            a = [(_short(v) or "(long)") for v in c]
            stab.append(_fact(f"E{k + 1} stable when", "all of a1, a3 > 0 and a1 a2 > a3 (Routh-Hurwitz), with "
                              + ", ".join(f"a{i + 1} = {v}" for i, v in enumerate(a)), eq=k,
                              tex=r"a_1 > 0,\ a_3 > 0,\ a_1 a_2 > a_3,\quad " +
                              ",\\ ".join(f"a_{i + 1} = {tx(v)}" for i, v in enumerate(c))))
        for kind, label in (("fold", "Fold or branch point"), ("hopf", "Hopf")):
            full, expr = item[kind], item[kind + "_odd"]
            if expr is None or expr == 0 or not (expr.free_symbols & set(ps)):
                continue
            solved = {}
            for p in ps:
                if p not in expr.free_symbols:
                    continue
                sols = _with_timeout(lambda p=p: sp.solve(expr, p), 2.0) or []
                good = [_txt(sp.simplify(s)) for s in sols if sp.count_ops(s) <= MAX_TEXT_OPS and s.is_real is not False]
                if good:
                    solved[p.name] = good
            base = (f"det J = {_short(sp.factor(full * (-1) ** system.n)) or '(long)'} = 0" if kind == "fold" else
                    f"trace J = {_short(full) or '(long)'} = 0 with det J > 0" if system.n == 2 else
                    f"a1 a2 − a3 = {_short(full) or '(long)'} = 0 with a1, a3 > 0")
            sol_txt = "; ".join(f"{p} = {' or '.join(v)}" for p, v in solved.items())
            if kind == "fold":
                btex = rf"\det J = {tx(sp.factor(full * (-1) ** system.n))} = 0"
            elif system.n == 2:
                btex = rf"\operatorname{{tr}} J = {tx(full)} = 0,\ \det J > 0"
            else:
                btex = rf"a_1 a_2 - a_3 = {tx(full)} = 0,\ a_1, a_3 > 0"
            stex = [rf"{T.name(p)} = " + r" \ \text{or}\ ".join(T.expr(sp.sympify(v.replace('^', '**'), locals={q.name: q for q in ps})) for v in vs)
                    for p, vs in solved.items()]
            conds.append(_fact(f"{label} of E{k + 1}", base + (f", that is {sol_txt}" if sol_txt else ""), eq=k,
                               kind=kind, solved=solved, tex=btex, tex_solved=stex))
    return eq_facts, stab, conds


# ====================================================================== the plane of two parameters
def _signature(system, closed, pv, numeric_eq=None) -> tuple:
    if closed is not None:
        xs = closed.equilibria(pv)
        kinds = []
        for x in xs:
            try:
                ev = np.linalg.eigvals(system.jac(x, pv))
            except (ValueError, np.linalg.LinAlgError):
                continue
            kinds.append(_stability_name(ev))
    else:
        kinds = [_stability_name(e.eigenvalues) for e in numeric_eq(pv)]
    return tuple(sorted(kinds))


def _stability_name(ev) -> str:
    """Regions are told apart by the number and stability of equilibria only: node versus focus (eigenvalues
    turning complex) is not a bifurcation, so it does not split a region."""
    ev = np.asarray(ev)
    n, nu = ev.size, int(np.sum(ev.real > 1e-9 * max(1.0, float(np.max(np.abs(ev))) if ev.size else 1.0)))
    if np.any(np.abs(ev.real) <= 1e-9 * max(1.0, float(np.max(np.abs(ev))))):
        return "non-hyperbolic"
    if nu == 0:
        return "stable"
    if nu == n:
        return "unstable"
    return "saddle" if n <= 2 else f"saddle ({nu} unstable direction{'s' if nu > 1 else ''})"


def _label(sig: tuple) -> str:
    if not sig:
        return "no equilibrium"
    counts = {}
    for k in sig:
        counts[k] = counts.get(k, 0) + 1
    order = ["stable", "saddle", "saddle (1 unstable direction)", "saddle (2 unstable directions)", "unstable",
             "non-hyperbolic"]
    parts = []
    for k in sorted(counts, key=lambda k: order.index(k) if k in order else 99):
        n = counts[k]
        name = {"stable": "stable", "unstable": "unstable"}.get(k, k)
        if n > 1 and k.startswith("saddle"):
            name = k.replace("saddle", "saddles", 1)
        parts.append(f"{n} {name}")
    return ", ".join(parts)


def _numeric_eq(system: ODESystem, scale: float):
    from .equilibria import find_equilibria
    d = system.to_dict()
    d["region"] = {s: [-scale, scale] for s in system.states}
    wide = ODESystem.from_dict(d)
    names = list(system.params)

    def fn(pv):
        try:
            return find_equilibria(wide, dict(zip(names, map(float, pv))), n_starts=16)
        except Exception:  # noqa: BLE001
            return []
    return fn


def codim2(system: ODESystem, closed: Closed | None, pair: tuple[str, str], box: dict, budget: float = 8.0) -> list[dict]:
    """Organising points in the plane of `pair`: fold-Hopf (Bogdanov-Takens or zero-Hopf), Bautin, cusp."""
    from scipy.optimize import fsolve
    if closed is None:
        return []
    names = list(system.params)
    i, j = names.index(pair[0]), names.index(pair[1])
    base = system.param_vector()
    (a0, a1), (b0, b1) = box[pair[0]], box[pair[1]]
    t0 = time.time()
    out = []

    def pv_of(u, v):
        pv = base.copy()
        pv[i], pv[j] = u, v
        return pv

    def add(kind, u, v, k, why, source="exact"):
        for o in out:
            if o["kind"] == kind and abs(o[pair[0]] - u) < 1e-5 * max(1, abs(u)) and abs(o[pair[1]] - v) < 1e-5 * max(1, abs(v)):
                return
        out.append({"kind": kind, pair[0]: _num(u), pair[1]: _num(v), "eq": k, "why": why, "source": source})

    starts = [(u, v) for u in np.linspace(a0, a1, 6) for v in np.linspace(b0, b1, 6)]
    for k in range(len(closed.eqs)):
        if closed.cond[k]["hopf"] is None or closed.cond[k]["fold"] is None:
            if system.n in (2, 3) and closed.cond[k]["hopf"] is not None:
                out += _bautin_points(system, closed, k, pair, box, pv_of, budget / 2)
            continue
        # fold and Hopf conditions together: two zero eigenvalues (Bogdanov-Takens) or 0 and ±iω (zero-Hopf)
        fold_fn, hopf_fn = closed.cond[k]["fold"], closed.cond[k]["hopf"]

        def F(z, k=k):
            pv = pv_of(*z)
            try:
                a, b = complex(fold_fn(*pv)), complex(hopf_fn(*pv))
            except (ZeroDivisionError, ValueError, TypeError, OverflowError):
                return [1e3, 1e3]
            if not (np.isfinite(a) and np.isfinite(b)):
                return [1e3, 1e3]
            return [a.real + abs(a.imag), b.real + abs(b.imag)]
        for s in starts:
            if time.time() - t0 > budget:
                break
            z, info, ok, _ = fsolve(F, s, full_output=True, xtol=1e-12)
            if ok != 1 or np.max(np.abs(info["fvec"])) > 1e-8:
                continue
            pv = pv_of(*z)
            x = closed.x_near(k, pv)
            if x is None or line_of_equilibria(system, x, pv):
                continue
            ev = np.linalg.eigvals(system.jac(x, pv))
            sc = max(1.0, float(np.max(np.abs(ev))))
            n_zero = int(np.sum(np.abs(ev) < 1e-5 * sc))
            imag = [e for e in ev if abs(e.real) < 1e-5 * sc and e.imag > 1e-5 * sc]
            if n_zero >= 2:
                add("Bogdanov-Takens", *z, k, "det J = 0 and trace J = 0: a double zero eigenvalue")
            elif n_zero == 1 and imag:
                add("zero-Hopf", *z, k, "det J = 0 and the Hopf condition: eigenvalues 0 and ±iω")
        if system.n in (2, 3):
            out += [o for o in _bautin_points(system, closed, k, pair, box, pv_of, budget / 2) if o not in out]
        if time.time() - t0 > budget:
            break
    # cusp: two fold curves meeting, where the quadratic coefficient of the fold vanishes
    out += _cusps(system, closed, pair, box, pv_of, starts, min(4.0, budget))
    # keep the points inside the box (with a margin) and well defined
    keep = []
    for o in out:
        u, v = o[pair[0]], o[pair[1]]
        if u is None or v is None:
            continue
        if a0 - 2 * (a1 - a0) <= u <= a1 + 2 * (a1 - a0) and b0 - 2 * (b1 - b0) <= v <= b1 + 2 * (b1 - b0):
            keep.append(o)
    # isolated points only: three or more of one kind on a line p = const are a degenerate family
    # (e.g. Lorenz at beta = 0, where a whole line of equilibria appears), not organising points
    bad = set()
    for p in pair:
        for kind in {o["kind"] for o in keep}:
            same = [o for o in keep if o["kind"] == kind]
            vals = [round(o[p], 4) for o in same]
            for v in set(vals):
                if vals.count(v) >= 3:
                    bad |= {id(o) for o in same if round(o[p], 4) == v}
    keep = [o for o in keep if id(o) not in bad]
    seen, uniq = set(), []
    for o in keep:
        key = (o["kind"], round(o[pair[0]], 5), round(o[pair[1]], 5))
        if key not in seen:
            seen.add(key)
            uniq.append(o)
    return uniq


def _bautin_points(system, closed, k, pair, box, pv_of, budget):
    from scipy.optimize import brentq
    from .equilibria import newton
    from .lyapunov import first_lyapunov_coefficient
    t0 = time.time()
    out = []
    for a, b in ((0, 1), (1, 0)):           # Hopf curve in pair[a], parametrised by pair[b]
        lo_a, hi_a = box[pair[a]]
        lo_b, hi_b = box[pair[b]]
        w = hi_a - lo_a

        def hopf_at(qv):
            def g(pa):
                z = [0.0, 0.0]
                z[a], z[b] = pa, qv
                return closed.value(k, "hopf", pv_of(*z))
            grid = np.linspace(lo_a - w, hi_a + w, 61) + 0.00731 * w
            vals = np.array([g(x) for x in grid])
            roots = []
            for i in range(60):
                if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
                    try:
                        roots.append(brentq(g, grid[i], grid[i + 1], xtol=1e-12))
                    except (ValueError, RuntimeError):
                        pass
            return roots

        def l1_at(qv, which=0):
            r = hopf_at(qv)
            if len(r) <= which:
                return np.nan
            z = [0.0, 0.0]
            z[a], z[b] = r[which], qv
            pv = pv_of(*z)
            x = closed.x(k, pv)
            if x is None:
                return np.nan
            x, ok = newton(system, x, pv)
            if not ok or linear_centre(system, x, pv):
                return np.nan
            try:
                return first_lyapunov_coefficient(system, x, pv)[0]
            except (ValueError, np.linalg.LinAlgError):
                return np.nan

        qs = np.linspace(lo_b - 0.5 * (hi_b - lo_b), hi_b + 0.5 * (hi_b - lo_b), 25) + 1.37e-3 * (hi_b - lo_b)
        vals = []
        for q in qs:
            if time.time() - t0 > budget:
                return out
            vals.append(l1_at(q))
        for i in range(len(qs) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
                try:
                    q = brentq(l1_at, qs[i], qs[i + 1], xtol=1e-10)
                except (ValueError, RuntimeError):
                    continue
                r = hopf_at(q)
                if r:
                    z = [0.0, 0.0]
                    z[a], z[b] = r[0], q
                    out.append({"kind": "Bautin", pair[0]: _num(z[0]), pair[1]: _num(z[1]), "eq": k,
                                "why": "a Hopf point whose first Lyapunov coefficient changes sign (l1 = 0)",
                                "source": "normal form"})
        if out:
            break
    return out


def _cusps(system, closed, pair, box, pv_of, starts, budget):
    from scipy.optimize import fsolve
    t0 = time.time()
    out = []

    def quad_coeff(x, pv):
        J = system.jac(x, pv)
        U, S, Vt = np.linalg.svd(J)
        v, w = Vt[-1], U[:, -1]
        h = 1e-5 * max(1.0, np.linalg.norm(x))
        DJv = (system.jac(x + h * v, pv) - system.jac(x - h * v, pv)) / (2 * h)
        return float(w @ (DJv @ v)), S[-1]

    for k in range(len(closed.eqs)):
        fold_fn = closed.cond[k]["fold"]
        if fold_fn is None:
            continue
        samples = []

        def F(z, k=k):
            pv = pv_of(*z)
            x = closed.x_near(k, pv)
            if x is None:
                return [1e3, 1e3]
            try:
                return [float(np.real(fold_fn(*pv))), quad_coeff(x, pv)[0]]
            except (ZeroDivisionError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
                return [1e3, 1e3]
        for s in starts[::3]:
            if time.time() - t0 > budget:
                break
            z, info, ok, _ = fsolve(F, s, full_output=True, xtol=1e-12)
            if ok == 1 and np.max(np.abs(info["fvec"])) < 1e-7:
                samples.append(z)
        if not samples:
            continue
        # a branch where the coefficient vanishes all along the fold (symmetry: pitchforks) is not a cusp
        degenerate = 0
        for s in starts[1::4]:
            z, info, ok, _ = fsolve(lambda z: [F(z)[0], 0.0][:1] + [z[1] - s[1]], s, full_output=True)
            if ok == 1 and abs(info["fvec"][0]) < 1e-8 and abs(F(z)[1]) < 1e-6:
                degenerate += 1
        if degenerate >= 2:
            continue
        for z in samples:
            x = closed.x_near(k, pv_of(*z))
            if x is None or line_of_equilibria(system, x, pv_of(*z)):
                continue
            out.append({"kind": "cusp", pair[0]: _num(z[0]), pair[1]: _num(z[1]), "eq": k,
                        "why": "two fold curves meet: det J = 0 and the fold's quadratic coefficient is 0",
                        "source": "exact"})
    return out


def plane_map(system: ODESystem, closed: Closed | None, pair: list[str], box: dict, n: int = 61,
              numeric_scale: float = 10.0) -> dict:
    """Regions (by number and stability of equilibria) and the bifurcation-condition values on a grid."""
    names = list(system.params)
    base = system.param_vector()
    numeric = None if closed is not None else _numeric_eq(system, numeric_scale)
    if numeric is not None:
        n = min(n, 21)
    axes = [np.linspace(*box[p], n) for p in pair]
    labels, legend, curves = [], [], {}
    if len(pair) == 1:
        pts = [(u,) for u in axes[0]]
        shape = (n,)
    else:
        pts = [(u, v) for v in axes[1] for u in axes[0]]
        shape = (n, n)
    sig_index: dict[tuple, int] = {}
    off = [0.0123 * (a[1] - a[0]) for a in axes]          # never exactly on a curve such as lam = 0
    for z in pts:
        pv = base.copy()
        for p, val, o in zip(pair, z, off):
            pv[names.index(p)] = val + o
        sig = _signature(system, closed, pv, numeric)
        if sig not in sig_index:
            sig_index[sig] = len(sig_index)
            legend.append(_label(sig))
        labels.append(sig_index[sig])
        if closed is not None:
            for k in range(len(closed.eqs)):
                for which in ("fold", "hopf"):
                    if closed.cond[k][which] is None:
                        continue
                    curves.setdefault(f"{which}:{k}", []).append(closed.value(k, which, pv))
    lab = np.array(labels).reshape(shape)
    frac = [float(np.mean(lab == i)) for i in range(len(legend))]
    out = {"pair": list(pair), "axes": [a.round(8).tolist() for a in axes], "labels": lab.tolist(),
           "legend": legend, "fractions": [round(f, 4) for f in frac],
           "source": "exact" if closed is not None else "numerical", "curves": {}}
    for key, vals in curves.items():
        arr = np.array(vals, dtype=float).reshape(shape)
        if np.all(~np.isfinite(arr)):
            continue
        s = np.nanmax(np.abs(arr)) or 1.0
        out["curves"][key] = [[None if not np.isfinite(v) else round(float(v / s), 6) for v in row]
                              for row in (arr if arr.ndim == 2 else arr[None, :])]
    return out


def _window(v: float) -> tuple[float, float]:
    s = max(1.0, abs(v))
    return v - s, v + s


def _span(v: float, feats: list[float]) -> tuple[float, float]:
    s = max(1.0, abs(v))
    a, b = min(feats + [v]), max(feats + [v])
    pad = max(0.15 * (b - a), 0.25 * s)
    lo, hi = a - pad, b + pad
    if a > 0 and lo < 0:
        lo = 0.0
    if b < 0 and hi > 0:
        hi = 0.0
    return lo, hi


def choose_plane(system, closed, crit: list, budget: float = 12.0, signs: dict | None = None) -> dict:
    """The pair of parameters with the most organising points, and a box around them."""
    params = list(system.params)
    if not params:
        return {}
    by_p: dict[str, list[float]] = {}
    for c in crit:
        by_p.setdefault(c.param, []).append(c.value)
    for p, vals in by_p.items():          # mirror solutions (A = -0.71 when A = 1): keep the value's side
        v = system.params[p]
        if v != 0 and any(np.sign(x) == np.sign(v) for x in vals):
            by_p[p] = [x for x in vals if np.sign(x) != -np.sign(v)]

    def box_for(p):
        v = system.params[p]
        lo, hi = _span(v, by_p[p]) if by_p.get(p) else _window(v)
        return [lo, hi]

    ranked = sorted(params, key=lambda p: (-len(by_p.get(p, [])), params.index(p)))
    if len(params) == 1:
        p = params[0]
        box = {p: _apply_sign(box_for(p), (signs or {}).get(p))}
        return {"pair": [p], "box": box, "codim2": [], "reason": {p: _box_reason(p, by_p, [])}}
    cands = list(itertools.combinations(ranked[:4], 2))
    t0 = time.time()
    best = None
    for pr in cands:
        box = {p: box_for(p) for p in pr}
        pts = codim2(system, closed, pr, box, budget=max(1.0, (budget - (time.time() - t0)) / max(1, len(cands))))
        score = (len(pts), sum(len(by_p.get(p, [])) for p in pr))
        if best is None or score > best[0]:
            best = (score, pr, box, pts)
    _, pr, box, pts = best
    for p in pr:                                       # put the organising points well inside the box
        vals = [o[p] for o in pts if o[p] is not None]
        if vals:
            lo, hi = box[p]
            lo, hi = min([lo] + vals), max([hi] + vals)
            w = hi - lo
            lo, hi = min(lo, min(vals) - 0.4 * w), max(hi, max(vals) + 0.4 * w)
            feats = by_p.get(p, []) + vals + [system.params[p]]
            if min(feats) >= 0 and lo < 0 and min(feats) > 0:
                lo = 0.0
            box[p] = [lo, hi]
        box[p] = _apply_sign(box[p], (signs or {}).get(p))
    return {"pair": list(pr), "box": box, "codim2": pts, "reason": {p: _box_reason(p, by_p, pts) for p in pr}}


def _apply_sign(rng, sign):
    lo, hi = rng
    if sign == "positive" and lo < 0:
        lo = 0.0 if hi > 0 else lo
    if sign == "negative" and hi > 0:
        hi = 0.0 if lo < 0 else hi
    return [lo, hi]


def _box_reason(p, by_p, pts) -> str:
    parts = []
    if by_p.get(p):
        parts.append("contains the critical values " + ", ".join(f"{v:.3g}" for v in sorted(by_p[p])[:4]))
    names = sorted({o["kind"] for o in pts})
    if names:
        parts.append("centred on the " + " and ".join(names) + " point" + ("s" if len(pts) > 1 else ""))
    return "; ".join(parts) or "no bifurcation found near the value: a window around it"


def widen_for_regions(system, closed, plane: dict, numeric_scale: float) -> tuple[dict, list[str]]:
    """If a box twice as large shows regions the box misses, extend the box to include them (once)."""
    pair, box = plane["pair"], {p: list(v) for p, v in plane["box"].items()}
    big = {}
    for p in pair:
        lo, hi = box[p]
        c, h = (lo + hi) / 2, (hi - lo)
        big[p] = [c - h, c + h]
    m1 = plane_map(system, closed, pair, box, n=21, numeric_scale=numeric_scale)
    m2 = plane_map(system, closed, pair, big, n=21, numeric_scale=numeric_scale)
    new = [lab for lab in m2["legend"] if lab not in m1["legend"]]
    if not new:
        return box, []
    lab = np.array(m2["labels"])
    idx = [m2["legend"].index(x) for x in new]
    mask = np.isin(lab, idx)
    for d, p in enumerate(pair):
        ax = np.array(m2["axes"][d])
        # axis order: labels[row=v][col=u] for two parameters
        hits = ax[np.any(mask, axis=0)] if (len(pair) == 2 and d == 0) else (
            ax[np.any(mask, axis=1)] if len(pair) == 2 else ax[mask])
        if hits.size:
            step = ax[1] - ax[0]
            box[p] = [min(box[p][0], float(hits.min()) - step), max(box[p][1], float(hits.max()) + step)]
    return box, new


# ====================================================================== boundedness, timescales, region
def boundedness(system: ODESystem, scale: float, eqs_at_default: list[np.ndarray]) -> list[dict]:
    rng = np.random.default_rng(0)
    pv = system.param_vector()
    n = system.n
    facts = []
    centres = [np.zeros(n)] + [np.asarray(x) for x in eqs_at_default[:4]]
    for k in range(n):
        for s in (1, -1):
            for m in (0.5, 1.0, 2.0):
                c = np.zeros(n)
                c[k] = s * m * scale
                centres.append(c)
    U = rng.normal(size=(n, 1500))
    U /= np.linalg.norm(U, axis=0)
    found = None
    with np.errstate(all="ignore"):
        for R in scale * np.array([1, 2, 4, 8, 16, 32]):
            for c in centres:
                X = c[:, None] + R * U
                F = np.stack([np.asarray(fn(*X, *pv)) * np.ones(X.shape[1]) for fn in system._f_funcs])
                if np.all(np.isfinite(F)) and np.max(np.sum((X - c[:, None]) * F, axis=0)) < 0:
                    found = (R, c)
                    break
            if found:
                break
    if found:
        R, c = found
        cs = "the origin" if not np.any(c) else "(" + ", ".join(f"{v:.3g}" for v in c) + ")"
        facts.append(_fact("Trapping ball", f"Every trajectory enters the ball of radius {R:.3g} around {cs} and stays: "
                           "the dynamics are bounded at these values.", "numerical", radius=float(R),
                           centre=c.tolist()))
    # escape test
    from .basins import _f_batch
    N = 300
    X = rng.uniform(-3 * scale, 3 * scale, (n, N))
    alive = np.ones(N, bool)
    t, dt, T = 0.0, 1e-3, 15.0
    with np.errstate(all="ignore"):
        while t < T and alive.any():
            F = _f_batch(system, X, pv)
            sp_ = np.max(np.abs(F), axis=0)
            h = min(0.05, 0.1 * scale / max(1e-9, float(np.nanmax(sp_[alive])))) if alive.any() else dt
            k1 = F
            k2 = _f_batch(system, X + 0.5 * h * k1, pv)
            k3 = _f_batch(system, X + 0.5 * h * k2, pv)
            k4 = _f_batch(system, X + h * k3, pv)
            X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = ~np.isfinite(X).all(axis=0) | (np.abs(X).max(axis=0) > 1e4 * scale)
            alive &= ~bad
            X[:, bad] = 0.0
            t += h
            if h < 1e-7:
                break
    esc = int(N - alive.sum())
    facts.append(_fact("Escape test", (f"{esc} of {N} trajectories started up to {3 * scale:.3g} from the origin escape "
                                       "to infinity: some states are not attracted to anything."
                                       if esc else f"None of {N} trajectories started up to {3 * scale:.3g} from the "
                                       "origin escapes."), "numerical", escaped=esc))
    return facts


def timescales(system: ODESystem, eqs_at_default: list[np.ndarray]) -> tuple[list[dict], dict]:
    pv = system.param_vector()
    rates, freqs = [], []
    for x in eqs_at_default:
        ev = np.linalg.eigvals(system.jac(x, pv))
        rates += [abs(e.real) for e in ev if abs(e.real) > 1e-9]
        freqs += [abs(e.imag) for e in ev if abs(e.imag) > 1e-9]
    out = {"fastest": max(rates) if rates else None, "slowest": min(rates) if rates else None,
           "period": 2 * np.pi / max(freqs) if freqs else None}
    parts = []
    if rates:
        parts.append(f"rates from {min(rates):.3g} to {max(rates):.3g} per time unit")
    if freqs:
        parts.append(f"oscillation period about {2 * np.pi / max(freqs):.3g}")
    facts = [_fact("Timescales", ("At the equilibria: " + ", ".join(parts) + ".") if parts else
                   "No hyperbolic equilibrium at these values to read timescales from.", "numerical")]
    if rates and max(rates) / max(min(rates), 1e-12) > 100:
        facts.append(_fact("Stiffness", f"Rates differ by a factor of {max(rates) / min(rates):.0f}: the system is "
                           "stiff, so training needs a small step.", "numerical"))
    return facts, out


# ====================================================================== suggested values
def suggest_values(system, closed, plane: dict, pmap: dict) -> dict:
    """A value for each parameter of the pair: near the organising point, inside the richest region, off the curves."""
    pair, box = plane["pair"], plane["box"]
    lab = np.array(pmap["labels"])
    leg = pmap["legend"]
    if lab.ndim != 2 or len(pair) != 2:
        return {}
    axes = [np.array(a) for a in pmap["axes"]]
    if plane["codim2"]:
        cu = np.mean([o[pair[0]] for o in plane["codim2"]])
        cv = np.mean([o[pair[1]] for o in plane["codim2"]])
    else:
        cu, cv = system.params[pair[0]], system.params[pair[1]]
    w = [box[p][1] - box[p][0] for p in pair]

    def richness(i):
        name = leg[i]
        n_eq = sum(int(k) for k in re.findall(r"(\d+) ", name))
        n_stable = sum(int(k) for k in re.findall(r"(\d+) stable", name))
        return (n_eq, n_stable, "focus" in name)
    best, bd = None, None
    for r in range(lab.shape[0]):
        for c in range(lab.shape[1]):
            u, v = axes[0][c], axes[1][r]
            dist = np.hypot((u - cu) / w[0], (v - cv) / w[1])
            if dist < 0.12 or dist > 0.35:
                continue
            if any(np.sign(val) == -np.sign(system.params[p]) for p, val in zip(pair, (u, v))):
                continue                      # never flip the sign of a value the user gave
            nb = lab[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
            if np.any(nb != lab[r, c]):
                continue                      # not on or next to a curve
            score = (richness(lab[r, c]), -abs(dist - 0.2))
            if best is None or score > bd:
                best, bd = (u, v, leg[lab[r, c]]), score
    if best is None:
        return {}
    u, v, region = best
    return {"values": {pair[0]: float(f"{u:.3g}"), pair[1]: float(f"{v:.3g}")},
            "reason": f"close to the organising point, inside the region with {region}, away from the curves"}


def default_check(system, closed, plane: dict) -> list[dict]:
    if closed is None:
        return []
    pv = system.param_vector()
    facts = []
    for k in range(len(closed.eqs)):
        for which, name in (("fold", "a fold or branch point"), ("hopf", "a Hopf point")):
            v = closed.value(k, which, pv)
            if np.isfinite(v) and abs(v) < 1e-9:
                facts.append(_fact("Values", f"The values sit exactly on {name} of E{k + 1}: equilibria are "
                                   "non-hyperbolic there. Move a parameter slightly off it.", "exact"))
    return facts


# ====================================================================== everything
def first_look_inline(system: ODESystem, timeout: float = 40.0, signs: dict | None = None) -> dict:
    from .critical import critical_inline
    t0 = time.time()
    left = lambda: max(1.0, timeout - (time.time() - t0))   # noqa: E731
    out = {"key": look_key(system, signs), "system": system.name, "computed": time.strftime("%Y-%m-%d %H:%M"),
           "signs": signs or {}}
    def safe(name, fn, default):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - one failing part must not lose the rest
            import traceback
            out.setdefault("notes", []).append(f"{name} failed: {type(exc).__name__}: {exc}")
            out.setdefault("details", []).append(traceback.format_exc()[-1500:])
            return default

    out["names"] = {n: T.name(n) for n in list(system.states) + list(system.params)}
    out["plain"] = {n: T.plain(n) for n in list(system.states) + list(system.params)}
    out["equations_tex"] = safe("Equations", lambda: T.equations(system), [])
    out["reading"] = safe("Reading", lambda: reading(system), {"facts": []})
    out["structure"] = safe("Structure", lambda: structure(system, budget=min(4.0, left() / 4)), [])
    out["scaling"] = safe("Rescaling", lambda: scaling(system), {"essential": None, "removable": [], "facts": []})

    from .symbolic import isolated
    eqs, curves = isolated(system, symbolic_equilibria(system, min(8.0, left() / 3)))
    note = ""
    if curves:
        out.setdefault("notes", []).append("Curves of equilibria (a state left free): " + "; ".join(curves))
    if eqs == []:
        eqs = None
        note = "Only curves of equilibria in closed form: " + "; ".join(curves) + ". Isolated ones are found numerically."
    if eqs is None and not note:
        note = "No closed-form equilibria within the time limit: they are found numerically."
    elif max((sp.count_ops(v) for sol in eqs for v in sol.values()), default=0) > MAX_CLOSED_FORM_OPS:
        note, eqs = "The equilibria have no compact closed form: they are found numerically.", None
    closed = _with_timeout(lambda: Closed(system, eqs), min(8.0, left() / 3)) if eqs else None
    if eqs and closed is None:
        note = "The stability conditions took too long to write down: equilibria are used numerically."
    eq_f, stab_f, cond_f = safe("Equilibria", lambda: equilibria_facts(system, closed, note), ([], [], []))
    out["equilibria"], out["stability"], out["conditions"] = eq_f, stab_f, cond_f

    if closed is not None:
        crit = safe("Critical values", lambda: critical_inline(system, min(10.0, left() / 3))["criticals"], [])
    else:                                   # no closed form: where the equilibria change, by a numerical scan
        from ..systems.suggest import suggest_ranges
        from .critical import Critical
        crit = []
        try:
            for p, d in suggest_ranges(system, exact=False, n=31).items():
                crit += [Critical(p, float(v), "change of the equilibria", "numerical scan", "numerical")
                         for v in d["changes"]]
        except Exception:  # noqa: BLE001
            pass
    out["critical"] = [{"param": c.param, "value": c.value, "kind": c.kind, "condition": c.condition,
                        "source": c.source} for c in crit]

    # equilibria at the values (numerically, always)
    from .equilibria import find_equilibria
    def _at():
        if closed is not None:
            return closed.equilibria(system.param_vector())
        d = system.to_dict()
        d["region"] = d["region"] or {s: [-10, 10] for s in system.states}
        return [e.x for e in find_equilibria(ODESystem.from_dict(d), n_starts=60)]
    at = safe("Equilibria at the values", _at, [])
    scale = max([1.0] + [2 * float(np.max(np.abs(x))) for x in at])
    out["at_values"] = safe("Equilibria at the values", lambda: [
        {"x": [float(v) for v in x], "kind": classify(np.linalg.eigvals(system.jac(x)))[0]} for x in at], [])

    def _plane():
        plane = choose_plane(system, closed, crit, budget=min(12.0, left() / 3), signs=signs) if system.params else {}
        if not plane:
            return {}
        plane["box"], new = widen_for_regions(system, closed, plane, numeric_scale=2 * scale)
        for p in plane["pair"]:
            lo, hi = plane["box"][p]
            plane["box"][p] = [_nice(lo, False), _nice(hi, True)]
            if new:
                plane["reason"][p] += "; widened to include " + ", ".join(new)
        pmap = plane_map(system, closed, plane["pair"], plane["box"], n=61, numeric_scale=2 * scale)
        plane["map"] = pmap
        thin = [leg for leg, f in zip(pmap["legend"], pmap["fractions"]) if 0 < f < 0.03]
        plane["thin"] = thin
        plane["suggested"] = suggest_values(system, closed, plane, pmap)
        return plane
    plane = safe("The parameter plane", _plane, {})
    out["plane"] = plane
    out["defaults"] = safe("Value check", lambda: default_check(system, closed, plane), [])
    out["boundedness"] = (safe("Boundedness", lambda: boundedness(system, scale, at), [])
                          if time.time() - t0 < timeout else [])
    ts, ts_vals = safe("Timescales", lambda: timescales(system, at), ([], {}))
    out["timescales"], out["timescale_values"] = ts, ts_vals

    # region of states and time step over the box
    try:
        from ..systems.suggest import suggest_region
        ranges = {p: tuple(v) for p, v in (plane.get("box") or {}).items()}
        region = suggest_region(system, ranges, n=250, t_end=20.0)
        d = system.to_dict()
        d["region"] = {k: list(v) for k, v in region.items()}
        from .basins import suggest_dt
        sysr = ODESystem.from_dict(d)
        names = list(system.params)
        rng = np.random.default_rng(1)
        P = np.tile(system.param_vector(), (200, 1))
        for p, (lo, hi) in ranges.items():
            P[:, names.index(p)] = rng.uniform(lo, hi, 200)
        dt = float(min(suggest_dt(sysr, P), 0.05))
        out["region"] = {k: [float(a), float(b)] for k, (a, b) in region.items()}
        out["dt"] = float(f"{dt:.2g}")
    except Exception as exc:  # noqa: BLE001
        out["region"], out["dt"] = {}, None
        out.setdefault("notes", []).append(f"Region not suggested: {type(exc).__name__}: {exc}")
    out["seconds"] = round(time.time() - t0, 1)
    return out


_CACHE: dict = {}


def first_look(system: ODESystem, timeout: float = 40.0, signs: dict | None = None) -> dict:
    """first_look_inline in its own process (SymPy cannot be interrupted), with a hard time limit."""
    key = look_key(system, signs)
    if key in _CACHE:
        return _CACHE[key]
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
    try:
        r = subprocess.run([sys.executable, "-m", "nldlab.analysis._symbolic_worker", "firstlook"],
                           input=pickle.dumps((system.to_dict(), timeout, signs)), capture_output=True,
                           timeout=timeout + 90, env=env, creationflags=flags)
        if r.returncode != 0:
            err = r.stderr.decode(errors="replace").strip().splitlines() or ["?"]
            res = {"key": key, "error": f"The first look failed: {err[-1][:300]}",
                   "details": ["\n".join(err[-40:])]}
            _CACHE[key] = res
            return res
        res = json.loads(r.stdout.decode())
    except subprocess.TimeoutExpired:
        res = {"key": key, "error": f"The first look did not finish within {timeout + 90:.0f} s."}
    except Exception as exc:  # noqa: BLE001
        res = {"key": key, "error": f"The first look failed: {exc}"}
    _CACHE[key] = res
    return res


def compare_ranges(look: dict, system: ODESystem) -> list[str]:
    """Warnings when the system's own ranges miss what the first look found."""
    plane = look.get("plane") or {}
    out = []
    pair = plane.get("pair") or []
    rg = system.param_ranges
    for o in plane.get("codim2", []):
        miss = [p for p in pair if p in rg and not (rg[p][0] <= o[p] <= rg[p][1])]
        if miss:
            out.append(f"Your range of {', '.join(miss)} leaves out the {o['kind']} point at "
                       + ", ".join(f"{p} = {o[p]:.3g}" for p in pair) + ".")
    for c in look.get("critical", []):
        p = c["param"]
        if p in rg and not (rg[p][0] <= c["value"] <= rg[p][1]):
            out.append(f"Your range of {p} [{rg[p][0]:g}, {rg[p][1]:g}] leaves out the {c['kind']} at {p} = {c['value']:.3g}.")
    return out


# ====================================================================== balanced sampling for training
def region_map_for(system: ODESystem, vary: list[str], ranges: dict, n: int = 41, timeout: float = 8.0) -> dict:
    """Region labels over the training ranges of one or two varied parameters (closed form when possible)."""
    if len(vary) not in (1, 2):
        raise ValueError("balanced sampling needs one or two varied parameters")
    eqs = symbolic_equilibria(system, timeout)
    closed = None
    if eqs and max((sp.count_ops(v) for sol in eqs for v in sol.values()), default=0) <= MAX_CLOSED_FORM_OPS:
        closed = _with_timeout(lambda: Closed(system, eqs), timeout)
    scale = 10.0
    if system.region:
        scale = max(abs(float(v)) for ab in system.region.values() for v in ab) or 10.0
    return plane_map(system, closed, list(vary), {p: list(ranges[p]) for p in vary}, n=n, numeric_scale=scale)


def balanced_parameters(pmap: dict, n_samples: int, rng, mix: float = 0.5) -> tuple[np.ndarray, dict]:
    """Parameter samples where every region gets a fair share: share = mix / K + (1 - mix) * area."""
    lab = np.array(pmap["labels"])
    axes = [np.array(a) for a in pmap["axes"]]
    K = len(pmap["legend"])
    area = np.array([np.mean(lab == k) for k in range(K)])
    present = area > 0
    share = np.where(present, mix / present.sum() + (1 - mix) * area, 0.0)
    share /= share.sum()
    pick = rng.choice(K, size=n_samples, p=share)
    out = np.empty((n_samples, len(axes)))
    steps = [a[1] - a[0] if len(a) > 1 else 0.0 for a in axes]
    for k in range(K):
        idx = np.flatnonzero(pick == k)
        if not idx.size:
            continue
        cells = np.argwhere(lab == k)                    # (row, col) = (index of axis 1, index of axis 0) for 2D
        c = cells[rng.integers(0, len(cells), idx.size)]
        if len(axes) == 1:
            out[idx, 0] = axes[0][c[:, 0]] + rng.uniform(-0.5, 0.5, idx.size) * steps[0]
        else:
            out[idx, 0] = axes[0][c[:, 1]] + rng.uniform(-0.5, 0.5, idx.size) * steps[0]
            out[idx, 1] = axes[1][c[:, 0]] + rng.uniform(-0.5, 0.5, idx.size) * steps[1]
    for j, a in enumerate(axes):
        out[:, j] = np.clip(out[:, j], a[0], a[-1])
    return out, {lab_: round(float(sh), 4) for lab_, sh in zip(pmap["legend"], share)}
