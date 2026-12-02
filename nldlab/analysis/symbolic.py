"""Exact (symbolic) analysis with SymPy, for small systems where it succeeds.

Symbolic solving can be slow or impossible for general systems. A SymPy computation cannot be stopped from
inside the program that started it, so :func:`symbolic_summary` runs in a separate process that is ended at the
time limit, and closed forms too long to be useful (such as the roots of a cubic) are not analysed further.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import sympy as sp

from ..systems.system import ODESystem


def _with_timeout(fn, timeout: float):
    """Run fn() in a daemon thread; return its result or None on timeout/error."""
    box: dict[str, Any] = {}

    def target():
        try:
            box["value"] = fn()
        except Exception as exc:  # noqa: BLE001 - report as "not solved"
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive() or "error" in box:
        return None
    return box.get("value")


def symbolic_equilibria(system: ODESystem, timeout: float = 10.0) -> list[dict] | None:
    """Solve f(x; p) = 0 for x with the parameters kept symbolic.

    Returns a list of ``{state: expression}`` dicts, or None if SymPy could not
    solve the system within ``timeout`` seconds.
    """
    def solve():
        sols = sp.solve(list(system.f_expr), system.x_sym, dict=True)
        return [{s.name: sp.simplify(sol.get(s, s)) for s in system.x_sym} for sol in sols]

    return _with_timeout(solve, timeout)


MAX_CLOSED_FORM_OPS = 60      # larger closed forms (e.g. Cardano roots of a cubic) are not analysed further


def symbolic_summary(system: ODESystem, timeout: float = 10.0, isolate: bool = True) -> dict:
    """Jacobian, equilibria and local bifurcation conditions in closed form.

    For each equilibrium found symbolically the summary gives the Jacobian, its
    characteristic polynomial, and (for 2D systems) the trace and determinant.
    For 2D systems the fold condition is det J = 0 and the Hopf condition is
    trace J = 0 with det J > 0.

    With isolate=True (the default) the work runs in a separate Python process that is stopped at the time
    limit, so a slow SymPy computation can never keep running inside the caller.
    """
    if not isolate:
        return _summary_inline(system, timeout)
    key = (json.dumps(system.to_dict(), sort_keys=True, default=str), float(timeout))
    if key not in _CACHE:
        if len(_CACHE) >= 64:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = _summary_isolated(system, timeout)
    return _CACHE[key]


_CACHE: dict = {}


def _summary_isolated(system: ODESystem, timeout: float) -> dict:
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
    try:
        r = subprocess.run([sys.executable, "-m", "nldlab.analysis._symbolic_worker"],
                           input=pickle.dumps((system.to_dict(), timeout)), capture_output=True,
                           timeout=timeout + 40, env=env, creationflags=flags)   # +40 s to start Python
        if r.returncode == 0:
            return pickle.loads(r.stdout)          # our own child process: trusted
        err = (r.stderr.decode(errors="replace").strip().splitlines() or ["unknown error"])[-1]
        note = f"The exact analysis failed ({err[:200]}); NLD-Lab uses numerical analysis instead."
    except subprocess.TimeoutExpired:
        note = (f"SymPy could not finish the exact analysis within {timeout:.0f} s; "
                "NLD-Lab uses numerical analysis instead.")
    except OSError as exc:
        note = f"The exact analysis could not start ({exc}); NLD-Lab uses numerical analysis instead."
    return {"equations": system.equations_text(), "jacobian": system.jac_expr, "equilibria": None, "note": note}


def _summary_inline(system: ODESystem, timeout: float = 10.0) -> dict:
    t0 = time.time()
    lam = sp.Symbol("lambda_")
    J = system.jac_expr
    out: dict[str, Any] = {
        "equations": system.equations_text(),
        "jacobian": J,
        "equilibria": None,
    }
    eqs = symbolic_equilibria(system, timeout)
    if eqs is None:
        out["note"] = "SymPy could not solve f(x) = 0 within the time limit; use numerical analysis."
        return out
    ops = max((sp.count_ops(v) for sol in eqs for v in sol.values()), default=0)
    if ops > MAX_CLOSED_FORM_OPS:
        out["note"] = (f"SymPy found {len(eqs)} equilibria, but their closed forms are too long to be useful "
                       "(for example roots of a cubic); NLD-Lab uses numerical analysis instead.")
        return out

    def details():
        items = []
        for sol in eqs:
            subs = {s: sol[s.name] for s in system.x_sym}
            Jx = sp.simplify(J.subs(subs))
            item = {
                "x": sol,
                "jacobian": Jx,
                "char_poly": sp.factor(Jx.charpoly(lam).as_expr()),
            }
            if system.n == 2:
                tr, det = sp.simplify(Jx.trace()), sp.simplify(Jx.det())
                item.update(
                    trace=tr,
                    det=det,
                    fold_condition=sp.Eq(det, 0),
                    hopf_condition=(sp.Eq(tr, 0), sp.StrictGreaterThan(det, 0)),
                )
            elif system.n == 1:
                item["fold_condition"] = sp.Eq(Jx[0, 0], 0)
            items.append(item)
        return items

    items = _with_timeout(details, max(1.0, timeout - (time.time() - t0)))
    if items is None:
        out["note"] = "SymPy found the equilibria but could not finish analysing them within the time limit."
        return out
    out["equilibria"] = items
    return out


def format_summary(summary: dict) -> str:
    """Readable text version of :func:`symbolic_summary`."""
    lines = ["System:"] + [f"  {e}" for e in summary["equations"]]
    if summary.get("equilibria") is None:
        lines.append(summary.get("note", "No symbolic equilibria."))
        return "\n".join(lines)
    for i, item in enumerate(summary["equilibria"], 1):
        xs = ", ".join(f"{k} = {sp.sstr(v)}" for k, v in item["x"].items())
        lines.append(f"Equilibrium {i}: {xs}")
        lines.append(f"  characteristic polynomial: {sp.sstr(item['char_poly'])}")
        if "trace" in item:
            lines.append(f"  trace = {sp.sstr(item['trace'])},  det = {sp.sstr(item['det'])}")
            lines.append(f"  fold:  {sp.sstr(item['det'])} = 0")
            lines.append(f"  Hopf:  {sp.sstr(item['trace'])} = 0  with  {sp.sstr(item['det'])} > 0")
    return "\n".join(lines)


def isolated(system: ODESystem, eqs: list[dict] | None) -> tuple[list[dict] | None, list[str]]:
    """Split closed-form equilibria into isolated points and curves of equilibria (a state left free, e.g.
    'x = 0, y = 0, z = anything'). Curves are reported, not analysed as points."""
    if eqs is None:
        return None, []
    xs = set(system.x_sym)
    pts, curves = [], []
    for sol in eqs:
        if any(sp.sympify(v).free_symbols & xs for v in sol.values()):
            curves.append(", ".join(f"{k} = {sp.sstr(v)}" for k, v in sol.items()))
        else:
            pts.append(sol)
    return pts, curves
