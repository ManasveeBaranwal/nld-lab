"""Proposals the assistant can make, as fenced ```nldlab JSON blocks, and their validation.

Three kinds, all of which the person has to start themselves with a button:
    {"action": "train", "vary": [...], "data": {...}, "models": [...], "seeds": [0], "tag": "..."}
    {"action": "analyse", "run_ids": [...], "quick": true, "lpc": true, "prob": false}
    {"action": "system", "name": "...", "states": [...], "equations": {...}, "params": {...},
     "param_ranges": {...}, "region": {...}}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields

from ..systems import ODESystem

BLOCK = re.compile(r"```(?:nldlab|json)?\s*\n(\{.*?\})\s*\n```", re.S)
MODEL_KINDS = ("mlp_map", "euler_map", "neural_ode", "bifnet", "sindy")
LIMITS = {"n_chunks": (100, 2_000_000), "chunk_len": (2, 200), "dt": (1e-4, 1.0), "epochs": (1, 5000),
          "batch_size": (16, 65536), "seeds": 10, "models": 12}


@dataclass
class Action:
    kind: str
    payload: dict
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_actions(text: str) -> list[dict]:
    """JSON objects with an "action" key found in fenced blocks of the reply."""
    out = []
    for m in BLOCK.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("action") in ("train", "analyse", "system", "finding"):
            out.append(obj)
    return out


def strip_actions(text: str) -> str:
    """The reply without its action blocks (they are shown as cards instead)."""
    def repl(m):
        try:
            obj = json.loads(m.group(1))
            return "" if isinstance(obj, dict) and obj.get("action") else m.group(0)
        except json.JSONDecodeError:
            return m.group(0)
    return BLOCK.sub(repl, text).strip()


def _in(name, v, errors):
    lo, hi = LIMITS[name]
    try:
        v = float(v)
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number")
        return
    if not lo <= v <= hi:
        errors.append(f"{name} = {v:g} is outside [{lo:g}, {hi:g}]")


def validate_train(p: dict, system: ODESystem, reg=None) -> Action:
    from ..models import build_model
    from ..training import TrainConfig

    a = Action("train", p)
    vary = p.get("vary") or []
    if not isinstance(vary, list) or not 1 <= len(vary) <= 2:
        a.errors.append("vary must list one or two parameters")
    for v in vary:
        if v not in system.params:
            a.errors.append(f"unknown parameter '{v}' (parameters: {', '.join(system.params)})")
        elif v not in system.param_ranges and v not in (p.get("data", {}).get("p_ranges") or {}):
            a.errors.append(f"parameter '{v}' has no range; set one on the System page")
    data = dict(p.get("data") or {})
    unknown = set(data) - {"n_chunks", "chunk_len", "dt", "sampling", "exclude", "transient", "p_ranges", "region"}
    if unknown:
        a.errors.append(f"unknown data settings: {sorted(unknown)}")
    for k in ("n_chunks", "chunk_len", "dt"):
        if k in data:
            _in(k, data[k], a.errors)
    if data.get("sampling", "uniform") not in ("uniform", "exclude_box", "boundary"):
        a.errors.append("sampling must be uniform, exclude_box or boundary")
    if data.get("sampling") == "exclude_box" and not data.get("exclude"):
        a.errors.append("exclude_box sampling needs an 'exclude' box")
    models = p.get("models") or []
    if not models:
        a.errors.append("no models listed")
    if len(models) > LIMITS["models"]:
        a.errors.append(f"at most {LIMITS['models']} models per run")
    train_fields = {f.name for f in fields(TrainConfig)} - {"seed", "device"}
    names = set()
    dt = float(data.get("dt", 0.01))
    for i, m in enumerate(models):
        kind = m.get("kind")
        label = m.get("name") or kind or f"model {i + 1}"
        if label in names:
            a.errors.append(f"two models are called '{label}'")
        names.add(label)
        if kind not in MODEL_KINDS:
            a.errors.append(f"{label}: unknown kind '{kind}' (kinds: {', '.join(MODEL_KINDS)})")
            continue
        bad = set(m.get("train") or {}) - train_fields
        if bad:
            a.errors.append(f"{label}: unknown training settings {sorted(bad)}")
        for k in ("epochs", "batch_size"):
            if k in (m.get("train") or {}):
                _in(k, m["train"][k], a.errors)
        try:
            extra = {"state_names": system.states, "param_names": vary} if kind == "sindy" else {}
            build_model(kind, system.n, max(len(vary), 1), dt, **extra, **(m.get("arch") or {}))
        except TypeError as exc:
            a.errors.append(f"{label}: invalid architecture {m.get('arch')}: {exc}")
        except Exception as exc:  # noqa: BLE001
            a.errors.append(f"{label}: {exc}")
    seeds = p.get("seeds", [0])
    if not isinstance(seeds, list) or not all(isinstance(s, int) for s in seeds) or len(seeds) > LIMITS["seeds"]:
        a.errors.append(f"seeds must be a list of at most {LIMITS['seeds']} whole numbers")
    if reg is not None and not a.errors:
        est = estimate_minutes(p, reg)
        if est is not None:
            a.notes.append(f"estimated training time: about {est:.0f} min (from earlier runs on this computer)")
    return a


def estimate_minutes(p: dict, reg) -> float | None:
    """Rough time from earlier runs: seconds per (epoch x chunk) for each model kind."""
    rate = {}
    for r in reg.runs():
        ep = r["metrics"].get("epochs") or r["train_config"].get("epochs")
        try:
            n = reg.dataset_info(r["dataset_id"])["n_chunks"]
        except Exception:  # noqa: BLE001
            continue
        if r["kind"] != "sindy" and ep and n and r["train_seconds"]:
            rate.setdefault(r["kind"], []).append(r["train_seconds"] / (ep * n * 0.8))
    if not rate:
        return None
    n = float((p.get("data") or {}).get("n_chunks", 100_000))
    total = 0.0
    for m in p.get("models", []):
        if m.get("kind") == "sindy":
            total += 30
            continue
        rs = rate.get(m.get("kind")) or [x for v in rate.values() for x in v]
        total += sorted(rs)[len(rs) // 2] * float((m.get("train") or {}).get("epochs", 300)) * n * 0.8
    return total * len(p.get("seeds", [0])) / 60


def validate_analyse(p: dict, reg, system: ODESystem | None = None) -> Action:
    a = Action("analyse", p)
    ids = p.get("run_ids") or []
    if not ids or not all(isinstance(i, int) for i in ids):
        a.errors.append("run_ids must list model ids")
        return a
    known = {r["id"]: r for r in reg.runs()}
    missing = [i for i in ids if i not in known]
    if missing:
        a.errors.append(f"no models with ids {missing}")
        return a
    systems = {known[i]["system"] for i in ids}
    if len(systems) > 1:
        a.errors.append(f"the models come from different systems: {sorted(systems)}")
    try:
        varies = {tuple(reg.dataset_info(known[i]["dataset_id"])["vary"]) for i in ids}
        if len(varies) > 1:
            a.errors.append(f"the models vary different parameters: {sorted(varies)}")
    except Exception:  # noqa: BLE001
        pass
    if system is not None and systems and system.name not in systems:
        a.notes.append(f"these models belong to {sorted(systems)[0]}, not the current system")
    return a


def validate_system(p: dict) -> tuple[Action, ODESystem | None]:
    a = Action("system", p)
    spec = {k: v for k, v in p.items() if k != "action"}
    missing = [k for k in ("states", "equations", "params") if k not in spec]
    if missing:
        a.errors.append(f"missing {', '.join(missing)}")
        return a, None
    spec.setdefault("name", "assistant_system")
    spec["name"] = re.sub(r"[^A-Za-z0-9_\-]", "_", str(spec["name"]))[:40] or "assistant_system"
    try:
        system = ODESystem.from_dict(spec)
    except Exception as exc:  # noqa: BLE001
        a.errors.append(f"not a valid system: {exc}")
        return a, None
    if not system.param_ranges:
        a.notes.append("no parameter ranges given; add them on the System page before training")
    a.payload = {"action": "system", **system.to_dict()}
    return a, system


def validate_finding(p: dict, system: ODESystem) -> Action:
    from ..findings import check, clean
    f = clean({**p, "kind": p.get("kind")})
    errors = []
    unknown = [k for k in f["params"] if k not in system.params]
    if unknown:
        errors.append(f"Unknown parameter(s): {', '.join(unknown)}")
    if f["state"] and any(k not in system.states for k in f["state"]):
        errors.append("Unknown state name(s) in the finding.")
    if not errors:
        f["check"] = check(system, f, ranges=system.param_ranges)
    return Action("finding", f, errors)


def validate(p: dict, system: ODESystem, reg=None):
    """Validate one proposal. Returns (Action, extra) where extra is the new ODESystem for 'system'."""
    if p.get("action") == "finding":
        return validate_finding(p, system), None
    if p.get("action") == "train":
        return validate_train(p, system, reg), None
    if p.get("action") == "analyse":
        return validate_analyse(p, reg, system), None
    return validate_system(p)


def train_config(p: dict, system: ODESystem) -> dict:
    """The job configuration for a validated train proposal."""
    models = []
    for m in p["models"]:
        tr = {"epochs": 300, "batch_size": 1000, **(m.get("train") or {})}
        models.append({"name": m.get("name") or m["kind"], "kind": m["kind"], "arch": m.get("arch") or {},
                       "train": tr})
    data = {"n_chunks": 100_000, "chunk_len": 10, "dt": 0.01, "sampling": "uniform", **(p.get("data") or {})}
    tag = re.sub(r"[^A-Za-z0-9_\-]", "-", p.get("tag") or "") or None
    out = {"system": system.to_dict(), "vary": p["vary"], "data": data, "models": models,
           "seeds": p.get("seeds", [0]), "tag": tag}
    if isinstance(p.get("split"), dict):
        out["split"] = {k: float(v) for k, v in p["split"].items() if k in ("train", "val", "test")}
    return out
