"""Proposals the assistant can make, as fenced ```nldlab JSON blocks, and their validation.

Every kind is only a card: the person starts it with a button.
    {"action": "train", "vary": [...], "data": {...}, "models": [...], "seeds": [0], "tag": "..."}
    {"action": "analyse", "run_ids": [...], "quick": true, "lpc": true, "prob": false}
    {"action": "system", "name": "...", "states": [...], "equations": {...}, "params": {...},
     "param_ranges": {...}, "region": {...}}
    {"action": "finding", ...}
    {"action": "groundtruth"}                                  ground-truth analysis of the current system
    {"action": "crosscheck", "tool": "auto07p" | "bifurcationkit"}
    {"action": "ranges", "params": {...}, "param_ranges": {...}, "region": {...}} or {"action": "ranges", "use_suggested": true}
    {"action": "stop", "job": "<job id>"}
    {"action": "experiment", "setting": "quick" | "full", "seeds": [0, 1, 2], "crosscheck": true}
    {"action": "kuptsov", "setting": "quick" | "full", "samples": ["1", "2"], "seeds": [0, 1, 2]}
Cards that depend on what is running or installed get it from `ctx` (built by the server, see validate()).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields

from ..systems import ODESystem

BLOCK = re.compile(r"```(nldlab|json)?[ \t]*\n(\{.*?\})\s*\n```", re.S)
ACTIONS = ("train", "analyse", "system", "finding", "groundtruth", "crosscheck", "ranges", "stop", "experiment", "kuptsov")
MODEL_KINDS = ("mlp_map", "euler_map", "neural_ode", "bifnet", "sindy")
LIMITS = {"n_chunks": (100, 2_000_000), "chunk_len": (2, 200), "dt": (1e-4, 1.0), "epochs": (1, 5000),
          "batch_size": (16, 65536), "seeds": 10, "models": 12, "slices": (3, 41)}
# the settings a card may carry; settings_reference() lists them for the language model, so both stay in step
DATA_KEYS = ("n_chunks", "chunk_len", "dt", "sampling", "exclude", "transient", "param_sampling", "p_ranges", "region")
SAMPLINGS = ("uniform", "exclude_box", "boundary")
PARAM_SAMPLINGS = ("uniform", "balanced")
ANALYSE_KEYS = ("run_ids", "quick", "lpc", "prob", "slices", "score_against", "use_findings")
SCORE_AGAINST = ("both", "engine", "yours")
# training settings a card may not set: the job sets them (seed per run, device, validation share from "split")
TRAIN_NOT_SETTABLE = ("seed", "device", "val_frac")
TOOLS = {"auto07p": "AUTO-07p", "bifurcationkit": "BifurcationKit"}
RANGES_KEYS = ("params", "param_ranges", "region", "use_suggested")
# jobs that load the CPU/GPU heavily: starting another heavy job beside them can run out of memory
HEAVY_JOBS = ("train", "analyse", "system_analysis", "crosscheck", "autocheck", "explore", "experiment", "kuptsov")
# jobs that train on the GPU: a multi-hour study does not start beside one of them
GPU_JOBS = ("train", "analyse", "experiment", "kuptsov")
STUDY_SETTINGS = ("quick", "full")
EXPERIMENT_KEYS = ("setting", "seeds", "crosscheck")
KUPTSOV_KEYS = ("setting", "samples", "seeds")
KUPTSOV_SAMPLES = ("1", "2", "3a", "3b", "3c")
KUPTSOV_EPOCHS = {"quick": 200, "full": 1000}


@dataclass
class Action:
    kind: str
    payload: dict
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)   # ranges card: what changes, old -> new
    blocked: list[str] = field(default_factory=list)    # errors from the situation (a job runs, a tool is
                                                        # missing): rewriting the card cannot fix them

    @property
    def ok(self) -> bool:
        return not self.errors


def _read_block(m) -> dict | None:
    """The proposal in one fenced block; an "invalid" proposal (with the reason) when a ```nldlab block or a
    block with an "action" cannot be used, so the person sees why no card appeared; None for other JSON."""
    tagged = m.group(1) == "nldlab"
    try:
        obj = json.loads(m.group(2))
    except json.JSONDecodeError as exc:
        return {"action": "invalid", "reason": f"the assistant's card is not valid JSON ({exc.msg}, line {exc.lineno})",
                "text": m.group(2)[:400]} if tagged else None
    if not isinstance(obj, dict) or ("action" not in obj and not tagged):
        return None
    if obj.get("action") not in ACTIONS:
        return {"action": "invalid", "text": m.group(2)[:400],
                "reason": f"unknown action '{obj.get('action')}': the assistant can propose {', '.join(ACTIONS)}"}
    return obj


def parse_actions(text: str) -> list[dict]:
    """Proposals found in fenced blocks of the reply (see _read_block)."""
    return [p for p in (_read_block(m) for m in BLOCK.finditer(text)) if p is not None]


def strip_actions(text: str) -> str:
    """The reply without its action blocks (they are shown as cards instead)."""
    return BLOCK.sub(lambda m: "" if _read_block(m) is not None else m.group(0), text).strip()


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
    d0 = p.get("data")
    if isinstance(d0, dict) and d0.get("sampling") in PARAM_SAMPLINGS[1:] and "param_sampling" not in d0:
        # "balanced" is never a way to choose starting points, so it can only mean the parameter sampling
        d0["param_sampling"], d0["sampling"] = d0["sampling"], "uniform"
        a.notes.append("read 'sampling: balanced' as balanced parameter sampling (starting points uniform)")
    data = dict(p.get("data") or {})
    unknown = set(data) - set(DATA_KEYS)
    if unknown:
        a.errors.append(f"unknown data settings {sorted(unknown)} (allowed: {', '.join(DATA_KEYS)})")
    for k in ("n_chunks", "chunk_len", "dt"):
        if k in data:
            _in(k, data[k], a.errors)
    if data.get("sampling", "uniform") not in SAMPLINGS:
        a.errors.append(f"sampling (where the starting states come from) must be one of {', '.join(SAMPLINGS)}"
                        + ("; balanced sampling of the PARAMETERS is \"param_sampling\": \"balanced\""
                           if "balanc" in str(data.get("sampling")) else ""))
    if data.get("param_sampling", "uniform") not in PARAM_SAMPLINGS:
        a.errors.append(f"param_sampling must be one of {', '.join(PARAM_SAMPLINGS)}")
    if data.get("sampling") == "exclude_box" and not data.get("exclude"):
        a.errors.append("exclude_box sampling needs an 'exclude' box")
    models = p.get("models") or []
    if not models:
        a.errors.append("no models listed")
    if len(models) > LIMITS["models"]:
        a.errors.append(f"at most {LIMITS['models']} models per run")
    train_fields = {f.name for f in fields(TrainConfig)} - set(TRAIN_NOT_SETTABLE)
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
            a.errors.append(f"{label}: unknown training settings {sorted(bad)} (allowed: {', '.join(sorted(train_fields))})")
        if (m.get("train") or {}).get("loss", "mse") not in ("mse", "mae"):
            a.errors.append(f"{label}: loss must be mse or mae")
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
    same = {}
    for m in models:
        if isinstance(m, dict):
            key = json.dumps([m.get("kind"), m.get("arch") or {}, m.get("train") or {}], sort_keys=True)
            same.setdefault(key, []).append(m.get("name") or m.get("kind"))
    for names_ in same.values():
        if len(names_) > 1:
            a.notes.append(f"{', '.join(map(str, names_))} are the same model: with the same seeds they train "
                           f"byte-identical copies. List it once; the seeds already repeat it.")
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
    unknown = set(p) - set(ANALYSE_KEYS) - {"action"}
    if unknown:
        a.errors.append(f"unknown comparison settings {sorted(unknown)} (allowed: {', '.join(ANALYSE_KEYS)})")
    if "slices" in p:
        _in("slices", p["slices"], a.errors)
    if p.get("score_against", "both") not in SCORE_AGAINST:
        a.errors.append(f"score_against must be one of {', '.join(SCORE_AGAINST)}")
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


def _blocked(a: Action, msg: str) -> None:
    """An error that depends on the computer's state, not on how the card is written."""
    a.errors.append(msg)
    a.blocked.append(msg)


def _running(ctx: dict | None) -> list[dict]:
    return [j for j in (ctx or {}).get("jobs", []) if j.get("state") in ("running", "starting")]


def _busy_note(a: Action, ctx: dict | None) -> None:
    heavy = [j for j in _running(ctx) if j.get("kind") in HEAVY_JOBS]
    if heavy:
        a.notes.append("still running: " + ", ".join(f"{j['kind']} {j['id']}" for j in heavy)
                       + ". Two heavy jobs at once can run out of memory; you can still start it.")


def _analysis_running(a: Action, system: ODESystem, ctx: dict | None) -> None:
    """Two analyses of one system write the same files; a cross-check needs the finished analysis."""
    same = [j["id"] for j in _running(ctx) if j.get("kind") == "system_analysis" and j.get("label") == system.name]
    if same:
        _blocked(a, f"a ground-truth analysis of {system.name} is already running ({same[0]}); wait for it to finish")


def _only_keys(a: Action, p: dict, allowed: tuple) -> None:
    unknown = set(p) - set(allowed) - {"action"}
    if unknown:
        a.errors.append(f"unknown settings {sorted(unknown)} for a {a.kind} card"
                        + (f" (allowed: {', '.join(allowed)})" if allowed else " (it takes none)"))


def validate_groundtruth(p: dict, system: ODESystem, ctx: dict | None = None) -> Action:
    a = Action("groundtruth", p)
    _only_keys(a, p, ())
    if not system.param_ranges:
        _blocked(a, "no parameter has a range; give one first (System page or a ranges card)")
    _analysis_running(a, system, ctx)
    _busy_note(a, ctx)
    return a


def validate_crosscheck(p: dict, system: ODESystem, ctx: dict | None = None) -> Action:
    a = Action("crosscheck", p)
    _only_keys(a, p, ("tool",))
    tool = str(p.get("tool", "")).lower().replace("-", "").replace("_", "").replace(" ", "")
    tool = {"auto": "auto07p", "bk": "bifurcationkit", "bifurcationkitjl": "bifurcationkit"}.get(tool, tool)
    if tool not in TOOLS:
        a.errors.append(f"tool must be one of {', '.join(TOOLS)}")
        return a
    p["tool"] = tool
    if not (ctx or {}).get("installed", {}).get(tool, True):
        _blocked(a, f"{TOOLS[tool]} is not installed on this computer (run scripts\\install_"
                        f"{'auto07p' if tool == 'auto07p' else 'bifurcationkit'}.bat once)")
    if not system.param_ranges:
        _blocked(a, "no parameter has a range; give one first")
    status = (ctx or {}).get("analysis", "current")
    if status == "none":
        _blocked(a, "there is no ground-truth analysis yet; the cross-check compares against it, "
                        "so run the ground-truth analysis first")
    elif status == "outdated":
        a.notes.append("the saved analysis is out of date (the system changed); the check will be compared with "
                       "the old analysis. Run the ground-truth analysis first for a fair comparison.")
    _analysis_running(a, system, ctx)
    _busy_note(a, ctx)
    return a


def _pair(v) -> list[float] | None:
    try:
        lo, hi = (float(x) for x in v)
    except (TypeError, ValueError):
        return None
    return [lo, hi] if lo < hi else None


def validate_ranges(p: dict, system: ODESystem, ctx: dict | None = None) -> Action:
    """Changes of values, ranges or region of the current system; a.changes lists old -> new."""
    a = Action("ranges", p)
    _only_keys(a, p, RANGES_KEYS)
    upd = {"params": {}, "param_ranges": {}, "region": {}}
    if p.get("use_suggested"):
        sug = (ctx or {}).get("suggestion") or {}
        if not sug:
            _blocked(a, "there is no range suggestion for this system (it needs an up-to-date analysis "
                            "in which part of a range has no equilibrium)")
        upd["param_ranges"] = {k: list(map(float, v)) for k, v in sug.items()}
    for k, v in (p.get("params") or {}).items():
        if k not in system.params:
            a.errors.append(f"unknown parameter '{k}' (parameters: {', '.join(system.params)})")
            continue
        try:
            upd["params"][k] = float(v)
        except (TypeError, ValueError):
            a.errors.append(f"{k} must be a number")
    for key, names in (("param_ranges", system.params), ("region", system.states)):
        for k, v in (p.get(key) or {}).items():
            if k not in names:
                a.errors.append(f"unknown {'parameter' if key == 'param_ranges' else 'state'} '{k}'")
                continue
            r = _pair(v)
            if r is None:
                a.errors.append(f"{k}: a range is [low, high] with low < high")
            else:
                upd[key][k] = r
    old = {"params": system.params, "param_ranges": system.param_ranges, "region": system.region}
    what = {"params": "value", "param_ranges": "range", "region": "region"}
    for key in upd:
        for k, new in upd[key].items():
            before = old[key].get(k)
            before = None if before is None else (float(before) if key == "params" else list(map(float, before)))
            if before != new:
                a.changes.append({"what": what[key], "name": k, "old": before, "new": new})
    for k, v in upd["params"].items():       # a value outside its range
        r = upd["param_ranges"].get(k) or system.param_ranges.get(k)
        if r is not None and not r[0] <= v <= r[1]:
            a.notes.append(f"{k} = {v:g} is outside its range [{r[0]:g}, {r[1]:g}]")
    if not a.errors and not a.changes:
        _blocked(a, "nothing would change")
    if a.changes and any(c["what"] != "value" for c in a.changes):
        a.notes.append("the saved analysis and ground truth will be out of date; run the ground-truth analysis again")
    p["_update"] = upd
    return a


def validate_stop(p: dict, ctx: dict | None = None) -> Action:
    a = Action("stop", p)
    _only_keys(a, p, ("job",))
    running = _running(ctx)
    job = p.get("job")
    if not job:
        if len(running) == 1:
            p["job"] = job = running[0]["id"]
        elif not running:
            _blocked(a, "no job is running")
            return a
        else:
            _blocked(a, "several jobs are running; say which one: " + ", ".join(j["id"] for j in running))
            return a
    row = next((j for j in running if j["id"] == job), None)
    if row is None:
        a.errors.append(f"'{job}' is not a running job"
                        + (f" (running: {', '.join(j['id'] for j in running)})" if running else " (none is running)"))
        return a
    p["_job"] = {k: row.get(k) for k in ("id", "kind", "label", "step", "progress", "started")}
    others = [j["id"] for j in running if j["id"] != job]
    if others:
        a.notes.append("only this job is stopped; still running: " + ", ".join(others))
    a.notes.append("its unfinished work is lost (a training run keeps only the models it has finished)")
    return a


def _seeds(a: Action, p: dict) -> list[int]:
    seeds = p.get("seeds", [0, 1, 2])
    if (not isinstance(seeds, list) or not seeds or len(seeds) > LIMITS["seeds"]
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in seeds)):
        a.errors.append(f"seeds must be a list of 1 to {LIMITS['seeds']} whole numbers")
        return [0, 1, 2]
    if len(set(seeds)) < len(seeds):
        a.errors.append("a seed is listed twice (the same seed gives the same model)")
    return seeds


def _study_checks(a: Action, p: dict, ctx: dict | None) -> str:
    setting = p.get("setting", "quick")
    if setting not in STUDY_SETTINGS:
        a.errors.append(f"setting must be one of {', '.join(STUDY_SETTINGS)}")
    gpu = [j["id"] for j in _running(ctx) if j.get("kind") in GPU_JOBS]
    if gpu:
        _blocked(a, "a job that uses the GPU is running (" + ", ".join(gpu) + "); start this when it has finished")
    return setting


def _hours(minutes: float) -> str:
    return f"about {minutes:.0f} min" if minutes < 90 else f"about {minutes / 60:.1f} h"


def validate_experiment(p: dict, system: ODESystem, ctx: dict | None = None) -> Action:
    """The publishing checklist (experiments.py) on the current system: ground truth, cross-check, every
    recommended model x seeds (balanced sampling), BifNet and its control again with uniform sampling, comparison."""
    a = Action("experiment", p)
    _only_keys(a, p, EXPERIMENT_KEYS)
    setting = _study_checks(a, p, ctx)
    seeds = _seeds(a, p)
    if not isinstance(p.get("crosscheck", True), bool):
        a.errors.append("crosscheck must be true or false")
    if not [q for q in system.params if q in system.param_ranges]:
        _blocked(a, "no parameter has a range; give one first")
    _analysis_running(a, system, ctx)
    # measured on bogdanov_takens (2-D, 2 parameters, 3 seeds): quick 14 min training + about 15 min comparison;
    # full has 5x the data and 5x the epochs
    per_seed = {"quick": 10, "full": 130}.get(setting, 10)
    a.notes.append(f"estimated time: {_hours(per_seed * len(seeds) + 5)} for a planar system with two varied "
                   f"parameters (measured on bogdanov_takens); a 3-D system or a larger one takes longer")
    a.notes.append("writes runs/experiments/<system>-<date>/report.md; the models also go to the Library")
    if p.get("crosscheck", True) and not (ctx or {}).get("installed", {}).get("bifurcationkit", True):
        a.notes.append("BifurcationKit is not installed: the cross-check step is skipped")
    return a


def validate_kuptsov(p: dict, ctx: dict | None = None) -> Action:
    """Reproduction of Kuptsov, Panyushev & Stankevich (Chaos 2026) on vdp_bautin with their training settings."""
    a = Action("kuptsov", p)
    _only_keys(a, p, KUPTSOV_KEYS)
    setting = _study_checks(a, p, ctx)
    seeds = _seeds(a, p)
    samples = p.get("samples", ["1", "2"])
    if not isinstance(samples, list) or not samples:
        a.errors.append(f"samples must list some of {', '.join(KUPTSOV_SAMPLES)}")
        samples = []
    samples = [str(x) for x in samples]
    p["samples"] = samples
    bad = [x for x in samples if x not in KUPTSOV_SAMPLES]
    if bad:
        a.errors.append(f"unknown samples {bad} (their Table IV: {', '.join(KUPTSOV_SAMPLES)})")
    if len(set(samples)) < len(samples):
        a.errors.append("a sample is listed twice")
    # measured: 1.45 s per map and epoch on the RTX 4060, about 1 min per map for the comparison
    n_maps = len(samples) * len(seeds)
    minutes = n_maps * (KUPTSOV_EPOCHS.get(setting, 200) * 1.45 / 60 + 1)
    a.notes.append(f"{n_maps} Euler maps, {KUPTSOV_EPOCHS.get(setting, 200)} epochs each; estimated time: {_hours(minutes)}")
    if "3a" in samples:
        a.notes.append("sample 3a integrates 1000 time units per chunk before recording: its data takes much longer")
    a.notes.append("always on vdp_bautin (their system), whatever system is open; writes runs/repro_kuptsov/<date>/report.md")
    return a


# ---------------------------------------------------------------- one-time self-correction (Phase 4)
def needs_correction(item: dict) -> list[str]:
    """The errors of a card that a rewrite could fix (not those from the situation, see Action.blocked)."""
    return [e for e in item.get("errors") or [] if e not in (item.get("blocked") or [])]


def correction_request(items: list[dict]) -> str | None:
    """The message that sends the checker's reasons back to the language model, or None when no card needs it."""
    bad = [it for it in items if needs_correction(it)]
    if not bad:
        return None
    lines = ["NLD-Lab's checker could not use the card(s) you just proposed:"]
    for n, it in enumerate(bad, 1):
        if it["kind"] == "invalid":
            shown = (it["payload"].get("text") or "").strip()
        else:
            shown = json.dumps({k: v for k, v in it["payload"].items() if not str(k).startswith("_")})
        lines.append(f"{n}. {shown}\n   problem: {'; '.join(needs_correction(it))}")
    lines.append(f"Write the corrected card{'s' if len(bad) > 1 else ''} only: one ```nldlab block per card, in the "
                 "same order, with only the settings listed in SETTINGS and the actions listed in your instructions. "
                 "No other text. If a card cannot be made valid because NLD-Lab does not support what was asked, "
                 "write no block for it.")
    return "\n".join(lines)


# what a corrected card must keep from the card it replaces: a correction fixes the form, not the request
# (a small model sometimes "corrects" by copying the example card from its instructions)
IDENTITY = {"system": ("name",), "train": ("vary",), "analyse": ("run_ids",), "finding": ("kind",)}


def _same_request(old: dict, new: dict) -> bool:
    if old["kind"] == "invalid":
        return True
    return all(old["payload"].get(k) == new["payload"].get(k) for k in IDENTITY.get(old["kind"], ()))


def dedupe(items: list[dict]) -> list[dict]:
    """Identical cards in one answer are shown once."""
    seen, out = set(), []
    for it in items:
        key = json.dumps([it.get("kind"), {k: v for k, v in (it.get("payload") or {}).items() if not str(k).startswith("_")}],
                         sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def apply_corrections(items: list[dict], fixed: list[dict]) -> list[dict]:
    """Replaces each card that needed correction by the next corrected card of the same kind (any kind for an
    unreadable one) if that one passes the check; otherwise keeps it and says the correction failed too."""
    fixed = list(fixed)
    out = []
    for it in items:
        if not needs_correction(it):
            out.append(it)
            continue
        k = next((i for i, f in enumerate(fixed) if it["kind"] == "invalid" or f["kind"] == it["kind"]), None)
        new = fixed.pop(k) if k is not None else None
        if new is not None and not _same_request(it, new):
            changed = ", ".join(k2 for k2 in IDENTITY[it["kind"]] if it["payload"].get(k2) != new["payload"].get(k2))
            out.append(dict(it, notes=list(it.get("notes") or []) + [
                f"the assistant was asked once to correct this; its correction changed {changed}, so it was not used"]))
            continue
        if new is not None and not needs_correction(new):
            new = dict(new, notes=list(new.get("notes") or [])
                       + [f"corrected by the assistant after NLD-Lab's check ({'; '.join(needs_correction(it))})"])
            out.append(new)
        else:
            why = ("its corrected card still failed: " + "; ".join(needs_correction(new))) if new is not None \
                else "it could not correct it"
            out.append(dict(it, notes=list(it.get("notes") or []) + [f"the assistant was asked once to correct this; {why}"]))
    return out


def analyse_config(p: dict) -> dict:
    """The job configuration for a validated comparison proposal (findings are added by the server)."""
    cfg = {k: p[k] for k in ("run_ids", "quick", "lpc", "prob", "score_against") if k in p}
    if "slices" in p:
        cfg["slices"] = int(p["slices"])
    return cfg


def validate(p: dict, system: ODESystem, reg=None, ctx: dict | None = None):
    """Validate one proposal. Returns (Action, extra) where extra is the new ODESystem for 'system'.
    ctx: {"jobs": job rows, "installed": {"auto07p": bool, "bifurcationkit": bool}, "suggestion": {p: [lo, hi]}}."""
    if p.get("action") == "invalid":
        return Action("invalid", p, [p.get("reason") or "the card cannot be read"]), None
    if p.get("action") == "finding":
        return validate_finding(p, system), None
    if p.get("action") == "train":
        return validate_train(p, system, reg), None
    if p.get("action") == "analyse":
        return validate_analyse(p, reg, system), None
    if p.get("action") == "groundtruth":
        return validate_groundtruth(p, system, ctx), None
    if p.get("action") == "crosscheck":
        return validate_crosscheck(p, system, ctx), None
    if p.get("action") == "ranges":
        return validate_ranges(p, system, ctx), None
    if p.get("action") == "stop":
        return validate_stop(p, ctx), None
    if p.get("action") == "experiment":
        return validate_experiment(p, system, ctx), None
    if p.get("action") == "kuptsov":
        return validate_kuptsov(p, ctx), None
    return validate_system(p)


def train_config(p: dict, system: ODESystem) -> dict:
    """The job configuration for a validated train proposal."""
    models = []
    for m in p["models"]:
        from ..jobs import DEFAULT_TRAIN
        tr = {**DEFAULT_TRAIN, **(m.get("train") or {})}
        models.append({"name": m.get("name") or m["kind"], "kind": m["kind"], "arch": m.get("arch") or {},
                       "train": tr})
    data = {"n_chunks": 100_000, "chunk_len": 10, "dt": 0.01, "sampling": "uniform", **(p.get("data") or {})}
    tag = re.sub(r"[^A-Za-z0-9_\-]", "-", p.get("tag") or "") or None
    out = {"system": system.to_dict(), "vary": p["vary"], "data": data, "models": models,
           "seeds": p.get("seeds", [0]), "tag": tag}
    if isinstance(p.get("split"), dict):
        out["split"] = {k: float(v) for k, v in p["split"].items() if k in ("train", "val", "test")}
    return out
