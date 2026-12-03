"""Analysis results as plain JSON for interactive plots in the browser (no pickles leave the server)."""
from __future__ import annotations

import numpy as np


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _list(a):
    return [_f(v) for v in np.asarray(a, dtype=float).ravel()]


def diagram(d, cycles=None) -> dict:
    out = {"param": d.param, "branches": [], "special": [], "cycles": []}
    for b in d.branches:
        ev = np.asarray(b.eigenvalues)
        out["branches"].append({
            "p": _list(b.p), "x": [[_f(v) for v in row] for row in np.asarray(b.x)],
            "stable": [bool(s) for s in b.stable],
            "max_re": [_f(np.max(e.real)) for e in ev] if ev.ndim == 2 else []})
    for sp_ in d.special:
        item = {"kind": sp_.kind, "p": _f(sp_.p), "x": _list(sp_.x)}
        for k, v in sp_.data.items():
            if isinstance(v, (int, float, np.floating)):
                item[k] = _f(v)
            elif isinstance(v, str):
                item[k] = v
        out["special"].append(item)
    out["cycles"] = cycle_list(cycles)
    return out


def cycle_list(cycles) -> list[dict]:
    """[(parameter value, Cycle), ...] as JSON rows sorted by the parameter."""
    out = [{"p": _f(v), "xmax": _list(c.x_max), "xmin": _list(c.x_min), "stable": bool(c.stable), "period": _f(c.period)}
           for v, c in cycles or []]
    return sorted(out, key=lambda c: c["p"] if c["p"] is not None else 0)


def two_param(res, lpc=None) -> dict:
    out = {"p1": res.p1, "p2": res.p2, "curves": {}, "codim2": [], "lpc": None, "cyc_end": None}
    for kind, name in (("H", "hopf"), ("LP", "fold"), ("BP", "branch")):
        c = res.curve(kind)
        if len(c["p1"]):
            out["curves"][name] = {"p1": _list(c["p1"]), "p2": _list(c["p2"]),
                                   "l1": _list(c["l1"]) if "l1" in c else None}
    for c in res.codim2:
        out["codim2"].append({"kind": c.kind, "p1": _f(c.p1), "p2": _f(c.p2), "approx": bool(c.approx)})
    if isinstance(lpc, dict) and len(lpc.get("p1", [])):
        # points where the stable cycle ends without a partner (edge) are a homoclinic loop, not a fold of cycles
        edge = list(lpc.get("edge", [False] * len(lpc["p1"])))
        for key, keep in (("lpc", False), ("cyc_end", True)):
            idx = [i for i, e in enumerate(edge) if bool(e) == keep]
            if idx:
                out[key] = {"p1": [_f(lpc["p1"][i]) for i in idx], "p2": [_f(lpc["p2"][i]) for i in idx]}
    return out


def basins(bm, max_side: int = 160) -> dict:
    lab = np.asarray(bm.labels)
    sy = max(1, lab.shape[0] // max_side)
    sx = max(1, lab.shape[1] // max_side)
    lab = lab[::sy, ::sx]
    x0, x1, y0, y1 = bm.extent
    return {"axes": list(bm.axes), "x": _list(np.linspace(x0, x1, lab.shape[1])),
            "y": _list(np.linspace(y0, y1, lab.shape[0])), "labels": lab.astype(int).tolist(),
            "attractors": [{"kind": a.kind, "x": _list(a.x)} for a in bm.attractors],
            "fractions": {str(k): _f(v) for k, v in bm.fractions().items()}}


def analysis(res: dict) -> dict:
    """Everything 'Analyse everything' produced, as JSON."""
    out = {"one_param": {}, "two_param": None, "basins": None, "errors": res.get("errors", {})}
    for p, item in (res.get("one_param") or {}).items():
        try:
            out["one_param"][p] = diagram(item["diagram"], item.get("cycles"))
        except Exception as exc:  # noqa: BLE001
            out["errors"][f"diagram {p}"] = str(exc)
    if res.get("two_param"):
        try:
            out["two_param"] = two_param(res["two_param"]["result"], res["two_param"].get("lpc"))
        except Exception as exc:  # noqa: BLE001
            out["errors"]["two_param"] = str(exc)
    if res.get("basins"):
        try:
            out["basins"] = basins(res["basins"]["map"])
        except Exception as exc:  # noqa: BLE001
            out["errors"]["basins"] = str(exc)
    return out
