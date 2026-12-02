"""A project: one system together with everything computed for it, stored on disk.

    runs/projects/<system>/system.json      the definition
    runs/projects/<system>/analysis.pkl     results of "Analyse everything" (written by this computer only)
    runs/projects/<system>/analysis.json    a readable summary of the same results
    runs/projects/<system>/chat.json        the assistant conversation about this system
    runs/projects/<system>/imported.json    where the project came from, if it was imported

Results remember a fingerprint of the system definition, so results of an older version of a system are
recognised as out of date instead of being shown as current.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .systems import ODESystem


def fingerprint(system: ODESystem) -> str:
    d = system.to_dict()
    d.pop("description", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Project:
    def __init__(self, root, name: str):
        self.dir = Path(root) / "projects" / name
        self.name = name

    # ------------------------------------------------------------ the system
    def save_system(self, system: ODESystem) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "system.json").write_text(json.dumps(system.to_dict(), indent=1))

    # ------------------------------------------------------------ analysis results
    def save_analysis(self, results: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "analysis.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(results, f)
        tmp.replace(self.dir / "analysis.pkl")
        (self.dir / "analysis.json").write_text(json.dumps(summarise(results), indent=1, default=str))

    def load_analysis(self) -> dict | None:
        """Results saved by this computer's own analysis jobs (never load a file received from others)."""
        f = self.dir / "analysis.pkl"
        if not f.exists():
            return None
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:  # noqa: BLE001 - a half-written or outdated file: treat as not analysed
            return None

    def analysis_status(self, system: ODESystem) -> str:
        """'none', 'current' or 'outdated'."""
        res = self.load_analysis()
        if not res:
            return "none"
        return "current" if res.get("fingerprint") == fingerprint(system) else "outdated"


    # ------------------------------------------------------------ assistant conversation
    def load_chat(self) -> list[dict]:
        f = self.dir / "chat.json"
        try:
            chat = json.loads(f.read_text()) if f.exists() else []
        except json.JSONDecodeError:
            return []
        return [m for m in chat if isinstance(m, dict) and m.get("role") in ("user", "assistant")]

    def save_chat(self, chat: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "chat.json.tmp"
        tmp.write_text(json.dumps([{"role": m["role"], "content": m["content"]} for m in chat], indent=1))
        tmp.replace(self.dir / "chat.json")

    # ------------------------------------------------------------ small settings (e.g. confirmed parameter signs)
    def load_json(self, name: str, default=None):
        f = self.dir / f"{name}.json"
        try:
            return json.loads(f.read_text()) if f.exists() else default
        except json.JSONDecodeError:
            return default

    def save_json(self, name: str, obj) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{name}.json").write_text(json.dumps(obj, indent=1))

    # ------------------------------------------------------------ origin
    def mark_imported(self, manifest: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "imported.json").write_text(json.dumps(
            {"original_name": manifest.get("name"), "exported": manifest.get("created"), "imported": now()}, indent=1))

    def imported_from(self) -> dict | None:
        f = self.dir / "imported.json"
        try:
            return json.loads(f.read_text()) if f.exists() else None
        except json.JSONDecodeError:
            return None


def list_projects(root) -> list[str]:
    d = Path(root) / "projects"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def _num(x: float, scale: float = 1.0) -> str:
    """A number for people: numerical noise around zero is shown as 0."""
    return "0" if abs(x) < 1e-9 * max(1.0, abs(scale)) else f"{x:.4g}"


def summarise(res: dict) -> dict:
    """Plain-text facts from analysis results, for people and for the assistant."""
    out = {"system": res.get("system"), "computed": res.get("computed"), "seconds": res.get("seconds"),
           "parts": sorted(k for k in ("exact", "equilibria", "one_param", "two_param", "basins") if res.get(k))}
    eqs = res.get("equilibria") or []
    out["equilibria"] = [f"{np.round(np.asarray(e.x), 4).tolist()}: {e.kind}" for e in eqs]
    one = {}
    for p, item in (res.get("one_param") or {}).items():
        d = item["diagram"]
        pts = []
        for sp_ in d.special:
            t = f"{sp_.kind} at {p} = {_num(sp_.p)}"
            if sp_.kind == "H":
                t += f" ({sp_.data.get('type', '')}, l1 = {sp_.data.get('l1', float('nan')):.3g})"
            pts.append(t)
        cyc = item.get("cycles") or []
        if cyc:
            pts.append(f"limit cycles found at {len({round(v, 6) for v, _ in cyc})} parameter values "
                       f"({sum(c.stable for _, c in cyc)} stable, {sum(not c.stable for _, c in cyc)} unstable)")
        one[p] = pts
    out["one_param"] = one
    two = res.get("two_param")
    if two:
        r = two["result"]
        lines = [f"{k} curve: {len(r.curve(k)['p1'])} points" for k in ("H", "LP", "BP") if len(r.curve(k)["p1"])]
        lines += [f"{c.kind} point at ({r.p1}, {r.p2}) = ({_num(c.p1)}, {_num(c.p2)})" for c in r.codim2]
        lpc = two.get("lpc")
        if lpc is not None and len(lpc.get("p1", [])):
            lines.append(f"fold of cycles: {len(lpc['p1'])} points, from ({lpc['p1'][0]:.3g}, {lpc['p2'][0]:.3g}) "
                         f"to ({lpc['p1'][-1]:.3g}, {lpc['p2'][-1]:.3g})")
        out["two_param"] = {"params": [r.p1, r.p2], "facts": lines}
    crit = (res.get("critical") or {}).get("criticals") or []
    if crit:
        out["critical"] = [f"{c['kind']} at {c['param']} = {(0.0 if abs(c['value']) < 1e-12 else c['value']):.4g} "
                           f"({c['condition']}; {c['source']})" for c in crit]
    b = res.get("basins")
    if b:
        out["basins"] = {k: round(float(v), 3) for k, v in b["map"].fractions().items()}
    out["errors"] = res.get("errors", {})
    return out


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")
