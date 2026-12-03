"""The ground truth of a system: AUTO-07p's bifurcations, checked against the other two tools.

AUTO-07p is the reference. Every point it finds is compared with NLD-Lab's own engine and, when it was run,
BifurcationKit.jl:

* ``agree``      every tool that was run agrees with AUTO-07p;
* ``auto``       one tool disagrees: AUTO-07p's value stands;
* ``recheck``    two tools disagree with AUTO-07p (or both find a point AUTO-07p did not): AUTO-07p is run again
                 around that point with 5x smaller steps, a finer mesh and tighter tolerances. The point then is
                 ``confirmed`` (the fine run gives AUTO's first answer), ``corrected`` (it gives a different one,
                 which replaces it), ``found`` (a point AUTO had missed) or ``unresolved`` (left for the user).

The result is saved as ``projects/<name>/truth.json`` and used by the Analyse page and the Compare scorecard.
Without AUTO-07p there is no truth file and NLD-Lab's engine is used as before.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .crosscheck import KIND, _compare_lpc, clean_points, compare

# NLD-Lab's names for AUTO's kinds (so AUTO's result can stand in the place of "ours" in ``compare``)
_AS_OURS = {"fold": "LP", "hopf": "H", "bp": "BP", "bt": "BT", "gh": "GH", "cusp": "CP", "zh": "ZH"}
TOOL = "AUTO-07p"


def auto_as_figdata(auto: dict, p1: str | None, p2: str | None) -> dict:
    """AUTO-07p's result in NLD-Lab's figure-data layout."""
    one = {p: {"special": [dict(kind=_AS_OURS.get(s["kind"], s["kind"]), p=s["p"], x=s.get("x"), type=s.get("type"))
                           for s in pts], "cycles": []}
           for p, pts in auto.get("one_param", {}).items()}
    two = {"p1": p1, "p2": p2, "curves": {}, "lpc": (auto.get("curves") or {}).get("lpc"),
           "codim2": [dict(kind=_AS_OURS.get(t["kind"], t["kind"]), p1=t["p1"], p2=t["p2"])
                      for t in auto.get("two_param", []) if t["kind"] in ("bt", "gh", "cusp", "zh", "hh")]}
    return {"one_param": one, "two_param": two}


def _points(auto: dict, p1, p2, ranges: dict | None = None) -> list[dict]:
    """AUTO-07p's points as rows {where, kind, ours, ours_type} (repeats from several start points merged;
    with ``ranges``, range-end branch points and pitchforks also reported as folds left out)."""
    rows = []
    for p, pts in auto.get("one_param", {}).items():
        if ranges and p in ranges:
            pts = clean_points(pts, *ranges[p])
        for s in pts:
            kind = KIND.get(s["kind"], s["kind"])
            if any(r["where"] == p and r["kind"] == kind and abs(r["ours"] - s["p"]) <= 1e-6 * (1 + abs(s["p"])) for r in rows):
                continue
            rows.append({"where": p, "kind": kind, "ours": s["p"], "ours_type": s.get("type")})
    for c in auto.get("two_param", []):
        if c["kind"] not in ("bt", "gh", "cusp", "zh", "hh"):
            continue
        kind, v = KIND.get(c["kind"], c["kind"]), [c["p1"], c["p2"]]
        if any(r["kind"] == kind and np.allclose(r["ours"], v, atol=1e-4) for r in rows):
            continue
        rows.append({"where": f"{p1}, {p2}", "kind": kind, "ours": v, "ours_type": None})
    return rows


def _close(a, b, widths, tol=0.02) -> bool:
    if a is None or b is None:
        return False
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return a.shape == b.shape and all(abs(x - y) / w < tol for x, y, w in zip(a, b, widths))


def _widths(where: str, ranges: dict) -> list[float]:
    return [abs(ranges[p][1] - ranges[p][0]) or 1.0 for p in where.split(", ") if p in ranges] or [1.0]


def consensus(ours: dict, auto: dict, bk: dict | None, ranges: dict) -> list[dict]:
    """One record per point found by any tool, with AUTO-07p's value as the truth and a status."""
    two = ours.get("two_param") or {}
    p1, p2 = two.get("p1"), two.get("p2")
    if p1 is None and len(ranges) >= 2:
        p1, p2 = list(ranges)[:2]
    nld_vs_auto = compare(ours, auto, ranges, tool=TOOL)["rows"]
    auto_fig = auto_as_figdata(auto, p1, p2)
    auto_vs_bk = compare(auto_fig, bk, ranges, tool="BifurcationKit")["rows"] if bk else []
    bk_has_lpc = bool(bk and (bk.get("curves") or {}).get("lpc"))
    out = []

    def nld_for(where, kind, v):
        for r in nld_vs_auto:
            if r["where"] == where and r["kind"] == kind and r.get("bk") is not None and _close(r["bk"], v, _widths(where, ranges), 1e-6):
                return r
        return None

    # every point AUTO-07p found
    auto_rows = _points(auto, p1, p2, ranges)
    for a in auto_rows:
        where, kind, v = a["where"], a["kind"], a["ours"]
        rn = nld_for(where, kind, v)
        rec = {"where": where, "kind": kind, "value": v, "type": a.get("ours_type"),
               "tools": {"nldlab": {"v": rn.get("ours") if rn else None, "type": rn.get("ours_type") if rn else None,
                                    "agree": bool(rn and rn.get("agree"))}}}
        if bk:
            rb = next((r for r in auto_vs_bk if r["where"] == where and r["kind"] == kind and r.get("ours") is not None
                       and _close(r["ours"], v, _widths(where, ranges), 1e-6)), None)
            rec["tools"]["bk"] = {"v": rb.get("bk") if rb else None, "type": rb.get("bk_type") if rb else None,
                                  "agree": bool(rb and rb.get("agree"))}
        out.append(rec)

    # points AUTO-07p did not find: only a dispute when both other tools have them
    for r in nld_vs_auto:
        if r.get("bk") is not None or r.get("ours") is None or "curve" in r["kind"]:
            continue
        rb = next((b for b in auto_vs_bk if b.get("ours") is None and b["where"] == r["where"] and b["kind"] == r["kind"]
                   and _close(b.get("bk"), r["ours"], _widths(r["where"], ranges))), None)
        if rb is not None:
            out.append({"where": r["where"], "kind": r["kind"], "value": None, "type": None, "missing_in_auto": True,
                        "candidate": r["ours"],
                        "tools": {"nldlab": {"v": r["ours"], "type": r.get("ours_type"), "agree": False},
                                  "bk": {"v": rb["bk"], "type": rb.get("bk_type"), "agree": False}}})

    # the fold-of-cycles curve (BifurcationKit votes only if it computed one)
    lpc_auto = (auto.get("curves") or {}).get("lpc")
    if lpc_auto and len(lpc_auto.get("p1") or []) > 1 and p1 in ranges and p2 in ranges:
        rn = _compare_lpc(two.get("lpc"), lpc_auto, p1, p2, ranges, TOOL, ends=two.get("cyc_end"))
        rec = {"where": f"{p1}, {p2}", "kind": "fold of cycles (curve)", "value": None, "curve": lpc_auto,
               "tools": {"nldlab": {"v": rn.get("ours") if rn else None, "agree": bool(rn and rn.get("agree"))}}}
        if bk_has_lpc:
            rb = _compare_lpc(lpc_auto, bk["curves"]["lpc"], p1, p2, ranges, "BifurcationKit")
            rec["tools"]["bk"] = {"v": rb.get("bk") if rb else None, "agree": bool(rb and rb.get("agree"))}
        out.append(rec)

    for rec in out:
        against = sum(1 for t in rec["tools"].values() if not t["agree"])
        rec["status"] = "agree" if against == 0 else ("auto" if against == 1 else "recheck")
    return out


def _merge_after_recheck(points: list[dict], ranges: dict) -> list[dict]:
    """A point AUTO-07p first misplaced shows up twice (its wrong value, and the others' value as "missing in
    AUTO"); once the recheck has moved it, keep one record."""
    out = []
    for r in points:
        if r.get("missing_in_auto") and any(
                o is not r and not o.get("missing_in_auto") and o["where"] == r["where"] and o["kind"] == r["kind"]
                and _close(o.get("value"), r.get("value") if r.get("value") is not None else r.get("candidate"),
                           _widths(r["where"], ranges), 0.005) for o in points):
            continue
        out.append(r)
    return out


def _window(v, rng, share=0.05):
    lo, hi = map(float, rng)
    w = (hi - lo) * share
    return [max(lo, v - w), min(hi, v + w)]


def recheck(system, rec: dict, ranges: dict, log=print) -> dict:
    """Run AUTO-07p again, finely, in a small window around a disputed point."""
    from . import auto07p
    from .analysis import find_equilibria
    from .crosscheck import start_points

    where = rec["where"].split(", ")
    target = rec["value"] if rec["value"] is not None else rec.get("candidate")
    if rec["kind"] == "fold of cycles (curve)":
        win = {p: list(map(float, ranges[p])) for p in where}
        periodic = True
    elif len(where) == 1:
        win = {where[0]: _window(float(target), ranges[where[0]])}
        periodic = False
    else:
        win = {p: _window(float(v), ranges[p]) for p, v in zip(where, target)}
        periodic = False
    vary = list(win)
    starts = start_points(system, vary, win, find_equilibria)
    if not any(starts.values()):
        return {"status": "unresolved", "note": "no equilibrium to start from in the window"}
    fine = auto07p.analyse(system, vary, win, starts, periodic, log=log, fine=True)
    widths = _widths(rec["where"], ranges)
    if rec["kind"] == "fold of cycles (curve)":
        lpc = (fine.get("curves") or {}).get("lpc")
        if not lpc or len(lpc.get("p1") or []) < 2:
            return {"status": "unresolved", "note": "the fine run found no fold-of-cycles curve"}
        row = _compare_lpc(lpc, rec["curve"], where[0], where[1], ranges, TOOL)
        same = bool(row and row.get("agree"))
        return {"status": "confirmed" if same else "corrected", "curve": lpc,
                "note": "fine run " + ("reproduces" if same else "differs from") + " AUTO-07p's first curve"}
    rows = [r for r in _points(fine, vary[0], vary[1] if len(vary) > 1 else None)
            if r["where"] == rec["where"] and r["kind"] == rec["kind"]]
    if not rows:
        if rec["value"] is None:
            return {"status": "unresolved", "note": "the fine run does not find the other tools' point either"}
        return {"status": "unresolved", "note": "the fine run does not find the point again"}
    best = min(rows, key=lambda r: float(np.max(np.abs(np.subtract(r["ours"], target)))))
    v = best["ours"]
    if rec["value"] is None:
        status = "found" if _close(v, target, widths) else "unresolved"
    else:
        status = "confirmed" if _close(v, rec["value"], widths, 0.005) else "corrected"
    return {"status": status, "value": v, "type": best.get("ours_type") or rec.get("type"),
            "note": f"fine run gives {v}"}


def build(system, root="runs", log=print, do_recheck: bool = True) -> dict | None:
    """Make (and save) the ground truth of a system from the saved analysis and tool results."""
    from .figdata import analysis as figs
    from .project import Project, now

    proj_dir = Path(root) / "projects" / system.name
    res = Project(root, system.name).load_analysis()
    fa, fb = proj_dir / "auto_check.json", proj_dir / "crosscheck.json"
    if not res or res.get("partial") or not fa.exists():
        return None
    auto_saved = json.loads(fa.read_text())
    if auto_saved.get("fingerprint") != res.get("fingerprint"):
        return None                           # AUTO-07p's run belongs to an older analysis
    bk_saved = json.loads(fb.read_text()) if fb.exists() else None
    if bk_saved and bk_saved.get("fingerprint") != res.get("fingerprint"):
        bk_saved = None                       # BifurcationKit's run belongs to an older analysis: no vote
    vary = auto_saved.get("vary") or [p for p in system.params if p in system.param_ranges][:2]
    ranges = {p: list(map(float, system.param_ranges[p])) for p in vary}
    points = consensus(figs(res), auto_saved["bk"], bk_saved["bk"] if bk_saved else None, ranges)
    if do_recheck:
        for rec in points:
            if rec["status"] != "recheck":
                continue
            log(f"rechecking {rec['kind']} ({rec['where']}) with finer AUTO-07p settings")
            t0 = time.time()
            try:
                rc = recheck(system, rec, ranges, log=lambda m: None)
            except Exception as exc:  # noqa: BLE001 - a failed recheck leaves the point unresolved
                rc = {"status": "unresolved", "note": f"recheck failed: {exc}"}
            rc["seconds"] = round(time.time() - t0, 1)
            rec["recheck"] = rc
            rec["status"] = rc["status"]
            if rc["status"] in ("corrected", "found"):
                rec["value"], rec["type"] = rc.get("value", rec["value"]), rc.get("type", rec.get("type"))
                if "curve" in rc:
                    rec["curve"] = rc["curve"]
            if rc["status"] == "corrected" and "curve" in rc:
                rec["curve"] = rc["curve"]
    points = _merge_after_recheck(points, ranges)
    truth = {"tool": f"AUTO-07p {auto_saved.get('auto', '')}".strip(), "computed": now(),
             "fingerprint": res.get("fingerprint"), "vary": vary, "with_bk": bool(bk_saved),
             "points": points, "curves": auto_saved["bk"].get("curves", {})}
    for rec in points:                     # the curve used for scoring is the final one
        if rec["kind"] == "fold of cycles (curve)" and rec.get("curve"):
            truth["curves"] = {**truth["curves"], "lpc": rec["curve"]}
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "truth.json").write_text(json.dumps(truth, indent=1, default=float))
    return truth


def load(root, name: str, fingerprint=None) -> dict | None:
    f = Path(root) / "projects" / name / "truth.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text())
    if fingerprint is not None and t.get("fingerprint") != fingerprint:
        return None
    return t


def usable(rec: dict) -> bool:
    """Points that count as ground truth: everything with a value except what stayed unresolved after a dispute
    about a point AUTO-07p had not found."""
    return rec.get("value") is not None and not (rec.get("missing_in_auto") and rec["status"] == "unresolved")


def _crossings(curve: dict, v: float, jump: float | None = None) -> list[float]:
    """p1 values where a sampled (p1, p2) curve crosses p2 = v. Segments longer than ``jump`` in p1 join two
    separate branches and are skipped."""
    a, b = np.asarray(curve.get("p1") or [], float), np.asarray(curve.get("p2") or [], float)
    out = []
    for i in range(len(b) - 1):
        lo, hi = sorted((b[i], b[i + 1]))
        if hi > lo and lo <= v <= hi and (jump is None or abs(a[i + 1] - a[i]) < jump):
            out.append(float(a[i] + (v - b[i]) / (b[i + 1] - b[i]) * (a[i + 1] - a[i])))
    out = sorted(out)
    tol = 1e-3 * (float(np.ptp(a)) or 1.0)          # a curve traced twice gives the same crossing twice
    keep = []
    for x in out:
        if not keep or abs(x - keep[-1]) > tol:
            keep.append(x)
    return keep


def apply_to_curves(curves, truth: dict, p1_range, lpc_p2_values=None) -> list[str]:
    """Replace the scorecard's computed truth (a ``Curves``) by AUTO-07p's ground truth where it has it.

    Hopf points keep NLD-Lab's l1 (AUTO-07p gives the type only at single points) but move to AUTO-07p's Hopf
    curve; the fold-of-cycles curve, Bautin and Bogdanov-Takens points are AUTO-07p's. Returns notes."""
    notes = []
    w1 = float(p1_range[1] - p1_range[0])
    hopf = (truth.get("curves") or {}).get("hopf")
    if hopf and len(hopf.get("p1") or []) > 1:
        moved = []
        for v, p, l1 in curves.hopf:
            xs = _crossings(hopf, v, 0.15 * w1)
            near = [x for x in xs if abs(x - p) < 0.05 * w1]
            moved.append((v, min(near, key=lambda x: abs(x - p)) if near else p, l1))
        curves.hopf = moved
        notes.append("Hopf points placed on AUTO-07p's Hopf curve")
    pts = [r for r in truth.get("points", []) if usable(r) and ", " in r["where"]]
    gh = [tuple(r["value"]) for r in pts if r["kind"] == "Bautin"]
    bt = [tuple(r["value"]) for r in pts if r["kind"] == "Bogdanov-Takens"]
    if gh or curves.gh:
        curves.gh = gh
    if bt or curves.bt:
        curves.bt = bt
    lpc = (truth.get("curves") or {}).get("lpc")
    if lpc_p2_values is not None and lpc and len(lpc.get("p1") or []) > 1:
        lo, hi = map(float, p1_range)
        curves.lpc = [(float(v), x) for v in lpc_p2_values for x in _crossings(lpc, float(v), 0.15 * w1) if lo <= x <= hi]
        notes.append("fold of cycles from AUTO-07p")
        # a cycle end next to AUTO-07p's fold of cycles on the same slice was that fold (glued to a homoclinic loop)
        ends = getattr(curves, "cyc_end", None) or []
        curves.cyc_end = [e for e in ends if not any(abs(e[0] - v) < 1e-9 and abs(e[1] - x) < 0.05 * w1
                                                         for v, x in curves.lpc)]
    return notes


__all__ = ["KIND", "apply_to_curves", "auto_as_figdata", "build", "consensus", "load", "recheck", "usable"]
