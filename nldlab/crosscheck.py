"""A second opinion on the ground truth from BifurcationKit.jl (Veltz, https://github.com/bifurcationkit).

NLD-Lab's own engine computes the bifurcations of a system. This module asks
an independent, established continuation package the same questions and
compares the answers:

* one-parameter continuation of every equilibrium branch in each varied
  parameter, with fold, branch and Hopf points (and the Hopf type from the
  normal form);
* for two varied parameters, the fold and Hopf curves, with Bogdanov-Takens,
  Bautin (generalised Hopf), cusp and zero-Hopf points;
* for two-dimensional systems, the branch of periodic orbits born at each Hopf
  point (orthogonal collocation), with its stability and period.

BifurcationKit runs in Julia through juliacall. The first run downloads Julia
and the packages (about 1 GB, 10-20 minutes); later runs start in about a
minute. Nothing here is required by the rest of NLD-Lab.
"""
from __future__ import annotations

import math
import re

import numpy as np
import sympy as sp

BK_UUID = "0f109fa4-8a5d-4b75-95aa-f515264e7665"

KIND = {"fold": "fold", "bp": "branch point", "hopf": "Hopf", "bt": "Bogdanov-Takens", "gh": "Bautin",
        "cusp": "cusp", "zh": "zero-Hopf", "hh": "Hopf-Hopf", "nd": "unclassified"}


# ---------------------------------------------------------------------- Julia source
def julia_rhs(system) -> str:
    """The vector field as Julia code: nld_F(u, p) with states u[i] and parameters p.<name>."""
    from sympy.printing.julia import julia_code

    sub = {s: sp.Symbol(f"u[{i + 1}]") for i, s in enumerate(system.x_sym)}
    sub.update({s: sp.Symbol(f"p.{s.name}") for s in system.p_sym})
    rows = []
    for e in system.f_expr:
        code = julia_code(sp.sympify(e).xreplace(sub))
        rows.append(code)
    body = ",\n        ".join(rows)
    # promote to the element type of u, so automatic differentiation works with constant rows
    return ("function nld_F(u, p)\n    T = promote_type(eltype(u), map(typeof, values(p))...)\n"
            f"    return T[\n        {body}\n    ]\nend\n")


JULIA_DRIVER = r'''
using BifurcationKit
using LinearAlgebra
const BK = BifurcationKit

_fmt(v) = isfinite(v) ? string(Float64(v)) : "nan"
_vec(x) = join((_fmt(v) for v in x), ",")

function nld_branch(par0, lens, pmin, pmax, u0, nev)
    prob = BifurcationProblem(nld_F, u0, par0, lens)
    w = pmax - pmin
    opts = ContinuationPar(p_min = pmin, p_max = pmax, ds = 0.002 * w, dsmin = 1e-7 * w, dsmax = 0.02 * w,
                           detect_bifurcation = 3, n_inversion = 8, max_steps = 3000, nev = nev,
                           max_bisection_steps = 30,
                           newton_options = NewtonPar(tol = 1e-10, max_iterations = 20))
    return continuation(prob, PALC(), opts; bothside = Val(true), normC = norminf)
end

function nld_points(br, name, out)
    for (i, sp) in enumerate(br.specialpoint)
        sp.type in (:endpoint, :user) && continue
        x = sp.x isa AbstractVector ? sp.x : sp.x.u
        extra = ""
        if sp.type == :hopf
            try
                nf = get_normal_form(br, i; verbose = false)
                extra = string(nf.type, ";", _fmt(real(nf.nf.b)))
            catch err
                extra = "unknown;nan"
            end
        end
        push!(out, string("1D|", name, "|", sp.type, "|", _fmt(sp.param), "|", _vec(x), "|", extra))
    end
end

function nld_po(br, name, out, pmin, pmax)
    for (i, sp) in enumerate(br.specialpoint)
        sp.type == :hopf || continue
        try
            w = pmax - pmin
            opts = ContinuationPar(p_min = pmin, p_max = pmax, ds = 0.002 * w, dsmax = 0.02 * w, dsmin = 1e-7 * w,
                                   max_steps = 400, detect_bifurcation = 3, n_inversion = 6, nev = 4,
                                   tol_stability = 1e-6, newton_options = NewtonPar(tol = 1e-9, max_iterations = 25))
            rec = (x, p; k...) -> begin
                xtt = get_periodic_orbit(p.prob, x, p.p)
                (max = maximum(xtt[1, :]), min = minimum(xtt[1, :]), period = getperiod(p.prob, x, p.p))
            end
            brpo = continuation(br, i, opts, Collocation(30, 4); record_from_solution = rec, normC = norminf)
            for j in 1:length(brpo.branch)
                b = brpo.branch[j]
                push!(out, string("PO|", name, "|", _fmt(b.param), "|", _fmt(b.max), "|", _fmt(b.min), "|",
                                  _fmt(b.period), "|", brpo.stable[j]))
            end
            for sp2 in brpo.specialpoint
                sp2.type in (:endpoint, :user) && continue
                push!(out, string("POPT|", name, "|", sp2.type, "|", _fmt(sp2.param)))
            end
        catch err
            push!(out, string("ERR|periodic orbits from Hopf at ", name, " = ", _fmt(sp.param), ": ",
                              replace(sprint(showerror, err), "\n" => " ")[1:min(end, 300)]))
        end
    end
end

function nld_codim2(br, name1, lens2, name2, p2min, p2max, out)
    for kind in (:fold, :hopf)
        idx = findfirst(sp -> sp.type == kind, br.specialpoint)
        idx === nothing && continue
        try
            w = p2max - p2min
            opts = ContinuationPar(br.contparams, p_min = p2min, p_max = p2max, ds = 0.002 * w, dsmax = 0.02 * w,
                                   dsmin = 1e-7 * w, max_steps = 3000, detect_bifurcation = 1)
            c2 = continuation(br, idx, lens2, opts; detect_codim2_bifurcation = 2, update_minaug_every_step = 1,
                              start_with_eigen = true, bothside = Val(true), normC = norminf)
            s1 = Symbol(name1)
            for (j, pt) in enumerate(c2.branch)
                hasproperty(pt, s1) || continue
                push!(out, string("CURVE|", kind, "|", _fmt(getproperty(pt, s1)), "|", _fmt(pt.param)))
            end
            for sp in c2.specialpoint
                sp.type in (:endpoint, :user) && continue
                p1 = (sp.printsol isa NamedTuple && hasproperty(sp.printsol, s1)) ? getproperty(sp.printsol, s1) :
                     (sp.x.p isa Number ? sp.x.p : sp.x.p[1])
                push!(out, string("2D|", sp.type, "|", _fmt(p1), "|", _fmt(sp.param), "|", kind))
            end
        catch err
            push!(out, string("ERR|", kind, " curve in ", name2, ": ", replace(sprint(showerror, err), "\n" => " ")[1:min(end, 300)]))
        end
    end
end
'''


def julia_job(system, vary: list[str], ranges: dict, starts: dict, periodic: bool) -> str:
    """The Julia program for one system: returns its findings as lines of text."""
    par = ", ".join(f"{k} = {float(v)!r}" for k, v in system.params.items())
    lines = [julia_rhs(system), JULIA_DRIVER, f"par_base = ({par},)", "nld_out = String[]"]
    n = system.n
    for i, p in enumerate(vary):
        lo, hi = map(float, ranges[p])
        for j, (pv, u0) in enumerate(starts.get(p, [])):
            u = ", ".join(repr(float(v)) for v in u0)
            lines.append(f"""try
    local br = nld_branch(merge(par_base, ({p} = {float(pv)!r},)), PropertyLens{{:{p}}}(), {lo!r}, {hi!r}, [{u}], {n})
    nld_points(br, "{p}", nld_out)""")
            if periodic and n == 2:
                lines.append(f'    nld_po(br, "{p}", nld_out, {lo!r}, {hi!r})')
            if i == 0 and len(vary) >= 2:
                q = vary[1]
                qlo, qhi = map(float, ranges[q])
                lines.append(f'    nld_codim2(br, "{p}", PropertyLens{{:{q}}}(), "{q}", {qlo!r}, {qhi!r}, nld_out)')
            lines.append(f"""catch err
    push!(nld_out, string("ERR|branch {j + 1} in {p}: ", replace(sprint(showerror, err), "\\n" => " ")[1:min(end, 300)]))
end""")
    lines.append('join(nld_out, "\\n")')
    return "\n".join(lines)


# ---------------------------------------------------------------------- running it
def ensure_julia(log=print):
    """Import juliacall with BifurcationKit available (installs both on first use)."""
    try:
        import juliapkg
    except ImportError as exc:
        raise RuntimeError("The cross-check needs the juliacall package: pip install juliacall") from exc
    try:
        deps = juliapkg.deps.load_cur_deps() or {}
    except Exception:  # noqa: BLE001 - an unreadable file just means we add the package again
        deps = {}
    if "BifurcationKit" not in (deps.get("packages") or {}):
        log("Adding BifurcationKit to the Julia environment (first use only)")
        juliapkg.add("BifurcationKit", BK_UUID)
    log("Starting Julia (the first time this downloads Julia and BifurcationKit: 10-20 minutes)")
    from juliacall import Main as jl   # noqa: E402 - must come before torch is imported
    jl.seval("using BifurcationKit")
    return jl


def start_points(system, vary, ranges, find_equilibria) -> dict:
    """Equilibria to start each continuation from: at the two ends and the middle of each range."""
    out = {}
    for p in vary:
        lo, hi = map(float, ranges[p])
        found = []
        for v in (lo + 0.01 * (hi - lo), 0.5 * (lo + hi), hi - 0.01 * (hi - lo)):
            try:
                eqs = find_equilibria(system, system.param_dict(**{p: v}))
            except Exception:  # noqa: BLE001
                continue
            for e in eqs:
                found.append((v, [float(x) for x in e.x]))
        # one start per distinct equilibrium branch is enough: BifurcationKit follows it both ways
        keep = []
        for v, x in found:
            if not any(abs(v - v2) < 1e-12 and np.allclose(x, x2, atol=1e-6) for v2, x2 in keep):
                keep.append((v, x))
        out[p] = keep[:8]
    return out


def parse(text: str) -> dict:
    res = {"one_param": {}, "two_param": [], "curves": {}, "cycles": {}, "cycle_points": {}, "errors": []}
    seen = set()
    for line in (text or "").splitlines():
        f = line.split("|")
        try:
            if f[0] == "1D":
                p, kind, val = f[1], f[2], float(f[3])
                x = [float(v) for v in f[4].split(",") if v]
                key = (p, kind, round(val, 6), tuple(round(v, 4) for v in x))
                if key in seen:
                    continue
                seen.add(key)
                item = {"kind": kind, "p": val, "x": x}
                if kind == "hopf" and f[5]:
                    t, b = f[5].split(";")
                    item["type"] = {"SuperCritical": "supercritical", "SubCritical": "subcritical"}.get(t, t)
                    item["l1_sign"] = b
                res["one_param"].setdefault(p, []).append(item)
            elif f[0] == "2D":
                key = ("2D", f[1], round(float(f[2]), 5), round(float(f[3]), 5))
                if key not in seen:
                    seen.add(key)
                    res["two_param"].append({"kind": f[1], "p1": float(f[2]), "p2": float(f[3]), "on": f[4]})
            elif f[0] == "CURVE":
                c = res["curves"].setdefault(f[1], {"p1": [], "p2": []})
                c["p1"].append(float(f[2]))
                c["p2"].append(float(f[3]))
            elif f[0] == "PO":
                res["cycles"].setdefault(f[1], []).append({"p": float(f[2]), "max": float(f[3]), "min": float(f[4]),
                                                           "period": float(f[5]), "stable": f[6] == "true"})
            elif f[0] == "POPT":
                res["cycle_points"].setdefault(f[1], []).append({"kind": f[2], "p": float(f[3])})
            elif f[0] == "ERR":
                res["errors"].append("|".join(f[1:]))
        except (ValueError, IndexError):
            continue
    return res


# ---------------------------------------------------------------------- comparing
OURS = {"LP": "fold", "H": "hopf", "BP": "bp", "BT": "bt", "GH": "gh", "CP": "cusp", "ZH": "zh",
        "Bogdanov-Takens": "bt", "Bautin": "gh", "cusp": "cusp", "zero-Hopf": "zh"}


def _ours_kind(k: str) -> str:
    return OURS.get(k, k.lower())


def clean_points(pts: list[dict], lo: float, hi: float) -> list[dict]:
    """Remove two kinds of artefact from a tool's one-parameter points (kinds as in its own output, any case):
    a branch point exactly at the end of the range (where the continuation starts or stops, not a bifurcation),
    and a fold at the same place and state as a branch point (a pitchfork, seen from its side branch, where it is
    a turning point in the parameter)."""
    w = abs(hi - lo) or 1.0
    bp = lambda s: str(s.get("kind", "")).lower() in ("bp", "branch point")  # noqa: E731
    fold = lambda s: str(s.get("kind", "")).lower() in ("fold", "lp")  # noqa: E731
    out = [s for s in pts if not (bp(s) and min(abs(s["p"] - lo), abs(s["p"] - hi)) < 1e-6 * w)]

    def same(a, b):
        if abs(a["p"] - b["p"]) / w >= 1e-3:
            return False
        if not a.get("x") or not b.get("x"):
            return True
        return float(np.max(np.abs(np.subtract(a["x"], b["x"])))) < 1e-2 * (1 + float(np.max(np.abs(a["x"]))))
    return [s for s in out if not (fold(s) and any(bp(b) and same(s, b) for b in out))]


def _compare_lpc(mine, theirs, p1, p2, ranges, tool, ends=None):
    """One row for the fold-of-cycles curve: each of NLD-Lab's points against the other tool's curve,
    read at the same value of the second parameter. The row shows the point with the largest gap.

    ``ends``: NLD-Lab's points where a stable cycle ends without a visible partner. Next to the other tool's
    fold-of-cycles curve such a point is that fold (glued to a homoclinic loop) and is compared; elsewhere it is
    a homoclinic loop, which is not a fold of cycles, and is left out."""
    has = lambda c: isinstance(c, dict) and len(c.get("p1") or []) > 0  # noqa: E731
    if p1 not in ranges or p2 not in ranges:
        return None
    w1 = abs(ranges[p1][1] - ranges[p1][0]) or 1.0
    row = {"where": f"{p1}, {p2}", "kind": "fold of cycles (curve)"}
    if not has(theirs) or len(theirs.get("p1") or []) < 2:
        if not has(mine):
            return None
        return {**row, "ours": [mine["p1"][0], mine["p2"][0]], "bk": None, "agree": False, "note": f"{tool} found no fold-of-cycles curve"}
    t1, t2 = np.asarray(theirs["p1"], float), np.asarray(theirs["p2"], float)

    def theirs_at(a, b):
        # the other curve's p1 at this p2, from its nearest segment that spans b
        cands = []
        for i in range(len(t2) - 1):
            lo, hi = sorted((t2[i], t2[i + 1]))
            if lo <= b <= hi and hi > lo:
                cands.append(t1[i] + (b - t2[i]) / (t2[i + 1] - t2[i]) * (t1[i + 1] - t1[i]))
        return min(cands, key=lambda c: abs(c - a)) if cands else None

    pts = list(zip(mine["p1"], mine["p2"])) if has(mine) else []
    if has(ends):
        for a, b in zip(ends["p1"], ends["p2"]):
            v = theirs_at(a, b)
            if v is not None and abs(v - a) / w1 < 0.05:
                pts.append((a, b))
    if not pts:
        k = len(theirs["p1"]) // 2
        return {**row, "ours": None, "bk": [theirs["p1"][k], theirs["p2"][k]], "agree": False, "note": f"only {tool} found this curve"}
    worst, n = None, 0
    for a, b in pts:
        v = theirs_at(a, b)
        if v is None:
            continue
        n += 1
        if worst is None or abs(v - a) > worst[0]:
            worst = (abs(v - a), a, b, v)
    if worst is None:
        return {**row, "ours": [pts[0][0], pts[0][1]], "bk": None, "agree": False,
                "note": f"the two curves cover different {p2} ranges"}
    d, a, b, v = worst
    return {**row, "ours": [float(a), float(b)], "bk": [float(v), float(b)], "diff": float(d), "agree": bool(d / w1 < 0.02),
            "note": f"largest gap over {n} points shown"}


def compare(ours: dict, bk: dict, ranges: dict, tool: str = "BifurcationKit") -> dict:
    """Rows: each bifurcation point found by either side, matched within 2% of the parameter range.

    ``bk`` is the other tool's result (BifurcationKit or AUTO-07p, same layout); ``tool`` names it in the notes."""
    rows = []
    for p, theirs in bk["one_param"].items():
        w = abs(ranges[p][1] - ranges[p][0]) or 1.0
        theirs = clean_points(theirs, *ranges[p])
        mine = [dict(s, kind=_ours_kind(s["kind"])) for s in
                clean_points((ours.get("one_param", {}).get(p, {}) or {}).get("special", []), *ranges[p])]
        used = set()
        # the same point reached from several start points comes back several times, a little apart: keep one
        kept = []
        for t in theirs:
            if not any(k["kind"] == t["kind"] and abs(k["p"] - t["p"]) / w < 1e-3
                       and np.max(np.abs(np.subtract(k["x"], t["x"]))) < 1e-2 * (1 + np.max(np.abs(k["x"]))) for k in kept):
                kept.append(t)
        for t in kept:
            # a fold of equilibria is reported as a "branch point" by BifurcationKit; name it as NLD-Lab does
            tk = "fold" if t["kind"] == "bp" and not any(m["kind"] == "bp" for m in mine) else t["kind"]
            best, bd = None, None
            for k, m in enumerate(mine):
                if k in used or m["kind"] not in (tk, t["kind"]):
                    continue
                d = abs(m["p"] - t["p"]) / w + (0 if not m.get("x") else min(1.0, float(np.max(np.abs(np.subtract(m["x"], t["x"]))))) / 10)
                if bd is None or d < bd:
                    best, bd = k, d
            row = {"where": p, "kind": KIND.get(tk, tk), "bk": t["p"], "bk_x": t["x"], "bk_type": t.get("type")}
            if best is not None and abs(mine[best]["p"] - t["p"]) / w < 0.02:
                used.add(best)
                m = mine[best]
                row.update(ours=m["p"], ours_type=m.get("type"), diff=abs(m["p"] - t["p"]))
                row["agree"] = (not t.get("type") or not m.get("type") or t["type"] == m["type"])
            else:
                row.update(ours=None, agree=False, note=f"only {tool} found this")
            rows.append(row)
        for k, m in enumerate(mine):
            if k not in used:
                rows.append({"where": p, "kind": KIND.get(m["kind"], m["kind"]), "ours": m["p"], "ours_type": m.get("type"),
                             "bk": None, "agree": False, "note": "only NLD-Lab found this"})
    two = (ours.get("two_param") or {})
    mine2 = [dict(c, kind=_ours_kind(c["kind"])) for c in two.get("codim2", [])]
    if bk["two_param"] or mine2:
        p1, p2 = two.get("p1"), two.get("p2")
        w1 = abs(ranges[p1][1] - ranges[p1][0]) if p1 in ranges else 1.0
        w2 = abs(ranges[p2][1] - ranges[p2][0]) if p2 in ranges else 1.0
        used = set()
        for t in bk["two_param"]:
            if t["kind"] not in ("bt", "gh", "cusp", "zh", "hh"):
                continue
            row = {"where": f"{p1}, {p2}", "kind": KIND.get(t["kind"], t["kind"]), "bk": [t["p1"], t["p2"]]}
            hit = None
            for k, m in enumerate(mine2):
                if k not in used and m["kind"] == t["kind"] and abs(m["p1"] - t["p1"]) / w1 < 0.03 and abs(m["p2"] - t["p2"]) / w2 < 0.03:
                    hit = k
                    break
            if hit is not None:
                used.add(hit)
                row.update(ours=[mine2[hit]["p1"], mine2[hit]["p2"]], agree=True,
                           diff=math.hypot(mine2[hit]["p1"] - t["p1"], mine2[hit]["p2"] - t["p2"]))
            else:
                row.update(ours=None, agree=False, note=f"only {tool} found this")
            if not any(r.get("kind") == row["kind"] and r.get("bk") and np.allclose(r["bk"], row["bk"], atol=1e-4) for r in rows):
                rows.append(row)
        for k, m in enumerate(mine2):
            if k not in used:
                rows.append({"where": f"{p1}, {p2}", "kind": KIND.get(m["kind"], m["kind"]), "ours": [m["p1"], m["p2"]],
                             "bk": None, "agree": False, "note": "only NLD-Lab found this"})
    # our BifurcationKit script does not follow the fold-of-cycles curve, so it has no vote on it
    lpc_tried = bk.get("lpc_computed", tool != "BifurcationKit")
    lpc_row = _compare_lpc(two.get("lpc"), (bk.get("curves") or {}).get("lpc"), two.get("p1"), two.get("p2"), ranges, tool,
                           ends=two.get("cyc_end")) if lpc_tried else None
    if lpc_row:
        rows.append(lpc_row)
    cyc = []
    for p, pts in bk["cycles"].items():
        ours_c = (ours.get("one_param", {}).get(p, {}) or {}).get("cycles", [])
        for c in ours_c:
            near = [b for b in pts if abs(b["p"] - c["p"]) <= 0.02 * (abs(ranges[p][1] - ranges[p][0]) or 1)]
            if not near:
                cyc.append({"where": p, "p": c["p"], "ours_stable": c["stable"], "bk_stable": None, "agree": None,
                            "note": f"{tool}'s cycle branch does not reach this value"})
                continue
            b = min(near, key=lambda b: abs(b["max"] - (c["xmax"][0] if c.get("xmax") else 0)))
            same_size = c.get("xmax") and abs(b["max"] - c["xmax"][0]) < 0.05 * max(1.0, abs(b["max"]))
            cyc.append({"where": p, "p": c["p"], "ours_stable": c["stable"], "bk_stable": b["stable"],
                        "ours_max": c["xmax"][0] if c.get("xmax") else None, "bk_max": b["max"],
                        "ours_period": c.get("period"), "bk_period": b["period"],
                        "agree": bool(same_size) and b["stable"] == c["stable"],
                        "note": "" if same_size else f"no {tool} cycle of this size here"})
    n_ok = sum(1 for r in rows if r.get("agree"))
    return {"rows": rows, "cycles": cyc, "agree": n_ok, "total": len(rows),
            "cycles_agree": sum(1 for c in cyc if c.get("agree")), "cycles_total": len(cyc)}


def run(system, vary, ranges, ours: dict, periodic: bool = True, log=print) -> dict:
    """Run BifurcationKit on the system and compare with NLD-Lab's saved analysis (figdata JSON)."""
    jl = ensure_julia(log)
    from .analysis import find_equilibria
    starts = start_points(system, vary, ranges, find_equilibria)
    if not any(starts.values()):
        raise RuntimeError("No equilibrium found in the ranges to start the continuation from.")
    log(f"Continuing {sum(len(v) for v in starts.values())} equilibrium branch(es) with BifurcationKit")
    code = julia_job(system, vary, ranges, starts, periodic)
    text = str(jl.seval("begin\n" + code + "\nend"))
    bk = parse(text)
    try:
        version = str(jl.seval('string(pkgversion(BifurcationKit))'))
    except Exception:  # noqa: BLE001
        version = "?"
    out = {"bifurcationkit": version, "bk": bk, "comparison": compare(ours, bk, ranges)}
    return out


def clean_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)
