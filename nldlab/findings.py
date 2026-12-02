"""The user's own analysis of a system: findings stated in words, read as structured claims, checked against the
engine, and used in training (extra targets) and in testing (extra scorecard checks).

A finding is plain JSON, stored with the project (runs/projects/<system>/findings.json):

    {"id": "f3", "text": "subcritical Hopf at mu = 2 when nu = 1",
     "kind": "bifurcation", "params": {"mu": 2.0, "nu": 1.0},
     "detail": {"type": "hopf", "criticality": "sub"},
     "state": null, "use_train": true, "use_test": true, "source": "",
     "check": {"status": "agrees", "detail": "Hopf point found at mu = 2.0003, l1 > 0 (subcritical)"}}

Kinds and what each needs:
    equilibrium   state (all states), params            -> f(x) = 0 there
    stability     state (an equilibrium near it), params, detail.stability in stable|unstable|saddle
    bifurcation   params (the critical values), detail.type in fold|hopf|pitchfork|transcritical|bt|bautin|cusp,
                  detail.criticality in sub|super (Hopf, optional)
    cycle         params, state (a point on the cycle), detail.period (optional), detail.stable (optional)
    conserved     detail.expression (in the states and parameters) -> dH/dt = 0
    note          anything else: kept, not checked

Every check works on the true system and on a trained model alike (both expose f, jac, params), so the same
finding scores the models on the Compare page.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import numpy as np

KINDS = ("equilibrium", "stability", "bifurcation", "cycle", "conserved", "note")
BIF_TYPES = ("fold", "hopf", "pitchfork", "transcritical", "bt", "bautin", "cusp")
_ALIASES = {"saddle-node": "fold", "saddle node": "fold", "limit point": "fold", "lp": "fold",
            "andronov-hopf": "hopf", "bogdanov-takens": "bt", "bogdanov takens": "bt", "takens-bogdanov": "bt",
            "generalized hopf": "bautin", "generalised hopf": "bautin", "gh": "bautin", "branch point": "pitchfork"}


# ------------------------------------------------------------------ storage
def path(root, system_name: str) -> Path:
    return Path(root) / "projects" / system_name / "findings.json"


def load(root, system_name: str) -> list[dict]:
    f = path(root, system_name)
    try:
        data = json.loads(f.read_text()) if f.exists() else []
    except json.JSONDecodeError:
        return []
    return [clean(d) for d in data if isinstance(d, dict)]


def save(root, system_name: str, findings: list[dict]) -> None:
    f = path(root, system_name)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([clean(d) for d in findings], indent=1))


def new_id() -> str:
    return "f" + uuid.uuid4().hex[:8]


def clean(d: dict) -> dict:
    """A well-formed finding from any dict (from the model, the form, or a file)."""
    kind = d.get("kind") if d.get("kind") in KINDS else "note"
    out = {"id": str(d.get("id") or new_id())[:24], "text": str(d.get("text", ""))[:500], "kind": kind,
           "params": {}, "state": None, "detail": {}, "use_train": bool(d.get("use_train", kind != "note")),
           "use_test": bool(d.get("use_test", kind != "note")), "source": str(d.get("source", ""))[:300],
           "check": d.get("check") if isinstance(d.get("check"), dict) else {"status": "unchecked", "detail": ""}}
    for k, v in (d.get("params") or {}).items():
        try:
            out["params"][str(k)] = float(v)
        except (TypeError, ValueError):
            pass
    st = d.get("state")
    if isinstance(st, dict):
        try:
            out["state"] = {str(k): float(v) for k, v in st.items()}
        except (TypeError, ValueError):
            out["state"] = None
    det = d.get("detail") or {}
    if isinstance(det, dict):
        t = str(det.get("type", "")).lower().strip()
        t = _ALIASES.get(t, t)
        if t in BIF_TYPES:
            out["detail"]["type"] = t
        if det.get("criticality") in ("sub", "super"):
            out["detail"]["criticality"] = det["criticality"]
        if det.get("stability") in ("stable", "unstable", "saddle"):
            out["detail"]["stability"] = det["stability"]
        for k in ("period", "amplitude"):
            try:
                if det.get(k) is not None:
                    out["detail"][k] = float(det[k])
            except (TypeError, ValueError):
                pass
        if isinstance(det.get("stable"), bool):
            out["detail"]["stable"] = det["stable"]
        if det.get("expression"):
            out["detail"]["expression"] = str(det["expression"])[:300]
    return out


# ------------------------------------------------------------------ reading words without a language model
_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def parse_text(text: str, system) -> dict:
    """A best-effort reading of a finding written in words, for when no language model is available.
    'subcritical Hopf at mu = 2 when nu = 1', 'fold at r = 0', 'equilibrium at x = 0, y = 0 for mu = 1',
    'stable equilibrium at x=1, y=0 when a = 0.5', 'conserved: x^2 + y^2', 'limit cycle through x=1, y=0 at mu=0.5'."""
    t = text.strip()
    low = t.lower()
    pairs = {m.group(1): float(m.group(2)) for m in re.finditer(rf"\b([A-Za-z_]\w*)\s*=\s*({_NUM})", t)}
    params = {k: v for k, v in pairs.items() if k in system.params}
    state = {k: v for k, v in pairs.items() if k in system.states}
    d: dict = {"text": t, "params": params, "state": state or None, "detail": {}}
    m = re.search(r"(conserved|invariant|first integral|hamiltonian)\s*[:=]?\s*(.+)$", t, re.I)
    if m:
        d["kind"] = "conserved"
        d["detail"]["expression"] = m.group(2).strip()
        d["state"] = None
        return clean(d)
    for word, typ in [("bogdanov", "bt"), ("takens", "bt"), ("bautin", "bautin"), ("generali", "bautin"),
                      ("cusp", "cusp"), ("hopf", "hopf"), ("saddle-node", "fold"), ("saddle node", "fold"),
                      ("fold", "fold"), ("limit point", "fold"), ("pitchfork", "pitchfork"),
                      ("transcritical", "transcritical")]:
        if word in low:
            d["kind"] = "bifurcation"
            d["detail"]["type"] = typ
            if "subcritical" in low:
                d["detail"]["criticality"] = "sub"
            elif "supercritical" in low:
                d["detail"]["criticality"] = "super"
            return clean(d)
    if "cycle" in low or "oscillat" in low or "periodic" in low:
        d["kind"] = "cycle"
        m = re.search(rf"period\s*(?:of|=|is|about|~)?\s*({_NUM})", low)
        if m:
            d["detail"]["period"] = float(m.group(1))
        if "unstable" in low:
            d["detail"]["stable"] = False
        elif "stable" in low:
            d["detail"]["stable"] = True
        return clean(d)
    for word in ("unstable", "saddle", "stable"):
        if re.search(rf"\b{word}\b", low) and state:
            d["kind"] = "stability"
            d["detail"]["stability"] = word
            return clean(d)
    if ("equilibri" in low or "fixed point" in low or "steady state" in low) and state:
        d["kind"] = "equilibrium"
        return clean(d)
    d["kind"] = "note"
    return clean(d)


# ------------------------------------------------------------------ checks (true system or trained model)
def _params(dyn, finding: dict, base: dict | None) -> dict:
    p = dict(base if base is not None else getattr(dyn, "params", {}))
    for k, v in finding["params"].items():
        if k in p or not hasattr(dyn, "vary"):
            p[k] = v
    return {k: v for k, v in p.items() if k in getattr(dyn, "params", p)}


def _x(dyn, finding: dict) -> np.ndarray | None:
    st = finding.get("state")
    if not st:
        return None
    try:
        return np.array([st[s] for s in dyn.states], dtype=float)
    except KeyError:
        return None


def _scale(dyn, pdict) -> float:
    return 1.0 + float(np.max(np.abs(list(pdict.values())))) if pdict else 1.0


def _nearest_eq(dyn, x0, p):
    from .analysis.equilibria import analyse_point, newton
    x, ok = newton(dyn, x0, p)
    if not ok or not np.all(np.isfinite(x)):
        return None
    return analyse_point(dyn, x, p)


def _signature(dyn, p, region_scale=1.5):
    from .analysis.equilibria import find_equilibria
    try:
        eqs = find_equilibria(dyn, p, n_starts=40, region_scale=region_scale)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for e in eqs:
        ev = np.asarray(e.eigenvalues)
        out.append((round(float(np.max(ev.real)) if ev.size else 0.0, 12), bool(np.any(np.abs(ev.imag) > 1e-9))))
    return out


def _bifurcation_near(dyn, p: dict, name: str, typ: str, delta: float) -> tuple[bool, str]:
    """Is there a bifurcation of this type near p[name]? Compares the equilibria a little below and above."""
    lo, hi = dict(p), dict(p)
    lo[name] = p[name] - delta
    hi[name] = p[name] + delta
    a, b = _signature(dyn, lo), _signature(dyn, hi)
    if typ in ("fold", "pitchfork", "transcritical", "bt", "cusp"):
        na, nb = len(a), len(b)
        sa = sorted(np.sign(m) for m, _ in a)
        sb = sorted(np.sign(m) for m, _ in b)
        ok = na != nb or sa != sb
        return ok, f"{na} equilibri{'um' if na == 1 else 'a'} below, {nb} above"
    # Hopf: a complex pair changes the sign of its real part on one equilibrium
    def osc(sig):
        return sorted((np.sign(m), c) for m, c in sig)
    ok = osc(a) != osc(b) and any(c for _, c in a + b)
    return ok, "a complex pair crosses the imaginary axis" if ok else "no complex pair crosses nearby"


def check(dyn, finding: dict, base: dict | None = None, ranges: dict | None = None, symbolic: bool = True) -> dict:
    """{'status': agrees | disagrees | unchecked, 'detail': str} for the true system or a trained model."""
    f = finding
    kind = f["kind"]
    try:
        p = _params(dyn, f, base)
        if kind == "note":
            return {"status": "unchecked", "detail": "A note: not checked automatically."}
        if kind == "equilibrium":
            x = _x(dyn, f)
            if x is None:
                return {"status": "unchecked", "detail": "Give a value for every state to check it."}
            r = float(np.linalg.norm(dyn.f(x, p)))
            if r <= 1e-6 * (1 + np.linalg.norm(x)):
                return {"status": "agrees", "detail": f"f(x) = 0 there (|f| = {r:.1e})."}
            e = _nearest_eq(dyn, x, p)
            if e is not None and np.linalg.norm(e.x - x) <= 0.05 * (1 + np.linalg.norm(x)):
                return {"status": "agrees", "detail": "An equilibrium lies at " + _fmtx(dyn, e.x) + " (within 5%)."}
            return {"status": "disagrees", "detail": f"|f(x)| = {r:.3g} there" +
                    (f"; the nearest equilibrium is at {_fmtx(dyn, e.x)}" if e is not None else "") + "."}
        if kind == "stability":
            x = _x(dyn, f)
            want = f["detail"].get("stability")
            if x is None or not want:
                return {"status": "unchecked", "detail": "Give the equilibrium's states and stable/unstable/saddle."}
            e = _nearest_eq(dyn, x, p)
            if e is None:
                return {"status": "disagrees", "detail": "No equilibrium found near that point."}
            ev = np.asarray(e.eigenvalues)
            nu = int(np.sum(ev.real > 1e-9))
            got = "stable" if nu == 0 else ("unstable" if nu == ev.size else "saddle")
            ok = got == want
            return {"status": "agrees" if ok else "disagrees",
                    "detail": f"The equilibrium at {_fmtx(dyn, e.x)} is {got} (eigenvalues {_fmtev(ev)})."}
        if kind == "bifurcation":
            typ = f["detail"].get("type")
            names = [k for k in f["params"] if k in getattr(dyn, "params", {})]
            if not typ or not names:
                return {"status": "unchecked", "detail": "Give the type and the parameter value(s)."}
            if typ in ("bautin", "bt", "cusp") and len(names) < 2 and symbolic:
                return {"status": "unchecked", "detail": "A codimension-2 point needs two parameter values."}
            name = names[0]
            w = (ranges or {}).get(name)
            delta = 0.03 * (w[1] - w[0]) if w else 0.03 * max(1.0, abs(p[name]))
            if typ in ("bautin",):
                return _check_bautin(dyn, p, names, delta)
            ok, why = _bifurcation_near(dyn, p, name, "hopf" if typ == "hopf" else typ, delta)
            detail = f"Around {name} = {p[name]:g} ± {delta:.2g}: {why}."
            if ok and typ == "hopf" and f["detail"].get("criticality"):
                crit = _criticality(dyn, p, name, delta)
                if crit and crit != f["detail"]["criticality"]:
                    return {"status": "disagrees", "detail": detail + f" But the Hopf is {crit}critical."}
                if crit:
                    detail += f" It is {crit}critical."
            return {"status": "agrees" if ok else "disagrees", "detail": detail}
        if kind == "cycle":
            x = _x(dyn, f)
            if x is None:
                return {"status": "unchecked", "detail": "Give a point on the cycle (a value for every state)."}
            ok, why = _periodic_from(dyn, x, p, f["detail"].get("period"))
            return {"status": "agrees" if ok else "disagrees", "detail": why}
        if kind == "conserved":
            expr = f["detail"].get("expression")
            if not expr:
                return {"status": "unchecked", "detail": "Give the conserved expression."}
            return _check_conserved(dyn, expr, p, symbolic)
    except Exception as exc:  # noqa: BLE001 - a check must never break the page
        return {"status": "unchecked", "detail": f"Could not check: {type(exc).__name__}: {exc}"}
    return {"status": "unchecked", "detail": ""}


def _fmtx(dyn, x) -> str:
    return "(" + ", ".join(f"{s} = {v:.4g}" for s, v in zip(dyn.states, x)) + ")"


def _fmtev(ev) -> str:
    return ", ".join(f"{e.real:.3g}{'' if abs(e.imag) < 1e-9 else f'{e.imag:+.3g}i'}" for e in ev)


def _criticality(dyn, p, name, delta) -> str | None:
    from .analysis.equilibria import find_equilibria, newton
    from .analysis.lyapunov import first_lyapunov_coefficient
    from scipy.optimize import brentq
    for e in find_equilibria(dyn, p, n_starts=40, region_scale=1.5):
        def tr(v, x0=e.x):
            q = dict(p)
            q[name] = v
            x, ok = newton(dyn, x0, q)
            if not ok:
                return np.nan
            ev = np.linalg.eigvals(dyn.jac(x, q))
            c = [z for z in ev if abs(z.imag) > 1e-9]
            return max(z.real for z in c) if c else np.nan
        a, b = tr(p[name] - delta), tr(p[name] + delta)
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            v = brentq(tr, p[name] - delta, p[name] + delta, xtol=1e-10)
            q = dict(p)
            q[name] = v
            x, _ = newton(dyn, e.x, q)
            l1 = first_lyapunov_coefficient(dyn, x, q)[0]
            return "sub" if l1 > 0 else "super"
    return None


def _check_bautin(dyn, p, names, delta) -> dict:
    if len(names) < 2:
        return {"status": "unchecked", "detail": "A Bautin point needs two parameter values."}
    a, b = names[0], names[1]
    crit = []
    for s in (-1, 1):
        q = dict(p)
        q[b] = p[b] + s * 3 * delta
        crit.append(_criticality(dyn, q, a, 3 * delta))
    if None in crit:
        return {"status": "disagrees", "detail": f"No Hopf point near {a} = {p[a]:g} on both sides of {b} = {p[b]:g}."}
    ok = crit[0] != crit[1]
    return {"status": "agrees" if ok else "disagrees",
            "detail": f"Hopf is {crit[0]}critical for {b} below and {crit[1]}critical above {p[b]:g}."}


def _rk4(dyn, x, p, h, n):
    out = [x]
    for _ in range(n):
        k1 = dyn.f(x, p)
        k2 = dyn.f(x + 0.5 * h * k1, p)
        k3 = dyn.f(x + 0.5 * h * k2, p)
        k4 = dyn.f(x + h * k3, p)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e6:
            break
        out.append(x)
    return np.array(out)


def _periodic_from(dyn, x0, p, period=None) -> tuple[bool, str]:
    T = 4 * period if period else 60.0
    h = min(0.01, T / 4000)
    X = _rk4(dyn, np.asarray(x0, float), p, h, int(T / h))
    if len(X) < 100:
        return False, "The trajectory from that point escapes."
    half = X[len(X) // 2:]
    d = np.linalg.norm(half - half[-1], axis=1)
    span = float(np.ptp(half, axis=0).max())
    if span < 1e-6:
        return False, "The trajectory settles to an equilibrium, not a cycle."
    # returns close to its last point = periodic
    k = np.where(d[:-10] < 0.02 * span)[0]
    if not len(k):
        return False, "No periodic return found (the trajectory does not repeat)."
    gaps = np.diff(k)
    jumps = k[1:][gaps > 5]
    est = None
    if len(jumps):
        est = (len(half) - 1 - jumps[-1]) * h
    if period and est and abs(est - period) > 0.15 * period:
        return False, f"Periodic, but with period about {est:.3g} (not {period:g})."
    return True, "Periodic orbit through that point" + (f", period about {est:.3g}." if est else ".")


def _check_conserved(dyn, expr, p, symbolic) -> dict:
    import sympy as sp
    syms = {s: sp.Symbol(s) for s in list(dyn.states) + list(getattr(dyn, "params", {}))}
    from .systems.parser import parse_expression
    H = parse_expression(expr, syms)
    if symbolic and hasattr(dyn, "f_expr"):
        xs = [sp.Symbol(s) for s in dyn.states]
        dH = sum(sp.diff(H, xi) * fi.subs({a: sp.Symbol(a.name) for a in fi.free_symbols})
                 for xi, fi in zip(xs, dyn.f_expr))
        dH = sp.simplify(dH)
        if dH == 0:
            return {"status": "agrees", "detail": "dH/dt = 0 identically."}
        return {"status": "disagrees", "detail": f"dH/dt = {sp.sstr(dH)}, not 0."}
    # numerically, for a trained model: H along trajectories
    fn = sp.lambdify([sp.Symbol(s) for s in dyn.states] + [sp.Symbol(k) for k in p], H, "numpy")
    rng = np.random.default_rng(0)
    lo, hi = (dyn.region_box() if hasattr(dyn, "region_box") else (-np.ones(dyn.n), np.ones(dyn.n)))
    drift = []
    for _ in range(5):
        x0 = lo + (hi - lo) * rng.random(len(lo)) * 0.5 + (hi - lo) * 0.25
        X = _rk4(dyn, x0, p, 0.01, 1000)
        vals = np.array([fn(*x, *p.values()) for x in X])
        drift.append(float(np.ptp(vals) / (np.abs(vals).mean() + 1e-9)))
    d = float(np.median(drift))
    return {"status": "agrees" if d < 0.02 else "disagrees", "detail": f"H drifts by {100 * d:.2g}% along trajectories."}


# ------------------------------------------------------------------ training: extra targets
def training_points(system, findings: list[dict], vary: list[str], fixed: dict) -> dict:
    """Equilibria (x, varied p) from the user's findings, for BifNet's equilibrium and Jacobian targets, and
    starting points on the user's cycles, for extra trajectory chunks."""
    from .analysis.equilibria import find_equilibria
    eq_x, eq_p, cyc_x, cyc_p = [], [], [], []
    for f in findings:
        if not f.get("use_train") or f["check"].get("status") == "disagrees":
            continue
        pv = [f["params"].get(k, system.params.get(k, 0.0)) for k in vary]
        full = {**system.params, **fixed, **{k: v for k, v in zip(vary, pv)}}
        x = _x(system, f)
        if f["kind"] in ("equilibrium", "stability") and x is not None:
            e = _nearest_eq(system, x, full)
            if e is not None:
                eq_x.append(e.x)
                eq_p.append(pv)
        elif f["kind"] == "bifurcation":
            for e in find_equilibria(system, full, n_starts=30):
                eq_x.append(e.x)
                eq_p.append(pv)
        elif f["kind"] == "cycle" and x is not None:
            cyc_x.append(x)
            cyc_p.append(pv)
    return {"eq_x": np.array(eq_x), "eq_p": np.array(eq_p), "cyc_x": np.array(cyc_x), "cyc_p": np.array(cyc_p)}


# ------------------------------------------------------------------ testing: scorecard columns
def score_models(true_sys, learned: dict, findings: list[dict], vary: list[str]) -> dict:
    """{model: {finding id: {'pass': bool|None, 'detail': str}}} for findings marked 'use in testing'."""
    out = {}
    tests = [f for f in findings if f.get("use_test") and f["kind"] != "note"]
    ranges = dict(true_sys.param_ranges)
    for name, ls in learned.items():
        row = {}
        for f in tests:
            g = dict(f)
            g["params"] = {k: v for k, v in f["params"].items() if k in vary}
            if f["kind"] == "bifurcation" and not g["params"]:
                row[f["id"]] = {"pass": None, "detail": "its parameters are not varied in this model"}
                continue
            r = check(ls, g, base=None, ranges=ranges, symbolic=False)
            row[f["id"]] = {"pass": None if r["status"] == "unchecked" else r["status"] == "agrees",
                            "detail": r["detail"]}
        out[name] = row
    return out
