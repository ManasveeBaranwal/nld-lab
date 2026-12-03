"""The facts the assistant is given: everything NLD-Lab has computed about the current system.

The assistant is told to use only these numbers, so its explanations stay tied to real results.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..compare.scorecard import THRESHOLDS
from ..systems import ODESystem


def _fmt(v, nd=4):
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}g}"
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_fmt(x, nd) for x in v) + "]"
    return str(v)


def system_facts(system: ODESystem, symbolic: bool = True) -> str:
    from ..analysis import find_equilibria, format_summary, symbolic_summary

    lines = [f"Name: {system.name}", f"States: {', '.join(system.states)}"]
    lines += [f"  {e}" for e in system.equations_text()]
    lines.append("Parameters (nominal values): " + ", ".join(f"{k} = {_fmt(v)}" for k, v in system.params.items()))
    if system.param_ranges:
        lines.append("Parameter ranges for training/analysis: "
                     + ", ".join(f"{k} in [{_fmt(a)}, {_fmt(b)}]" for k, (a, b) in system.param_ranges.items()))
    lo, hi = system.region_box()
    lines.append("State region: " + ", ".join(f"{s} in [{_fmt(a)}, {_fmt(b)}]" for s, a, b in zip(system.states, lo, hi)))
    if symbolic:
        try:
            lines.append("Exact (symbolic) analysis:\n" + format_summary(symbolic_summary(system, timeout=5)))
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Exact analysis unavailable: {exc}")
    try:
        eqs = find_equilibria(system)
        lines.append(f"Equilibria at the nominal parameters ({len(eqs)}):")
        for e in eqs[:10]:
            ev = ", ".join(f"{z.real:.4g}{z.imag:+.4g}i" if abs(z.imag) > 1e-12 else f"{z.real:.4g}" for z in e.eigenvalues)
            lines.append(f"  x = {_fmt(e.x)}: {e.kind}, {'stable' if e.stable else 'unstable'}, eigenvalues {ev}")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"Equilibrium search failed: {exc}")
    return "\n".join(lines)


def recommendation_facts(system: ODESystem, vary: list[str], dt: float = 0.01) -> str:
    from .recommend import recommend

    F, recs = recommend(system, vary, dt)
    lines = [f"Features (varied {vary}, dt {dt}): polynomial={F.polynomial}, degree={F.degree}, "
             f"odd_symmetric={F.odd_symmetric}, n_states={F.n_states}, oscillatory={F.oscillatory}, "
             f"stiff={F.stiff} (max rate {_fmt(F.max_rate)}), equilibria count range={F.n_equilibria}"]
    lines += [f"  note: {n}" for n in F.notes]
    for r in recs:
        lines.append(f"  {r.name} (kind {r.kind}, score {r.score:.2f}) arch={json.dumps(r.arch)} "
                     f"train={json.dumps(r.train)}: {' '.join(r.reasons)}"
                     + (f" Cautions: {' '.join(r.cautions)}" if r.cautions else ""))
    return "\n".join(lines)


def model_facts(reg, system_name: str, limit: int = 30) -> str:
    runs = [r for r in reg.runs() if r["system"] == system_name][-limit:]
    if not runs:
        return "No trained models for this system yet."
    lines = ["id | experiment | model | kind | weights | varied | dt | epochs | val 1-step | val 10-step | train s | "
             "analysed: replicates, hopf_err, hopf_found, type_agree, gh_err, lpc_err_rel, lpc_window_err, lpc_found, cyc_end_err_rel, cyc_end_found, stability_agree, extra_fixed"]
    for r in runs:
        m = r["metrics"]
        try:
            info = reg.dataset_info(r["dataset_id"])
            vary, dt = ",".join(info.get("vary") or []), info.get("dt")
        except Exception:  # noqa: BLE001
            vary, dt = "?", "?"
        ph = "not analysed"
        if "phase3_replicates" in m:
            ph = ", ".join(_fmt(m.get(f"phase3_{k}", "-")) for k in
                           ("replicates", "hopf_err", "hopf_found", "type_agree", "gh_err", "lpc_err_rel", "lpc_window_err", "lpc_found", "cyc_end_err_rel", "cyc_end_found",
                            "stability_agree", "extra_fixed"))
        exp, name = r["tag"].split(":")[0], r["tag"].split(":")[-1]
        lines.append(f"{r['id']} | {exp} | {name} | {r['kind']} | {r['n_params']} | {vary} | {dt} | "
                     f"{m.get('epochs', '-')} | {_fmt(m.get('val_1step', m.get('best_val', '-')))} | "
                     f"{_fmt(m.get('val_10step', '-'))} | {_fmt(r['train_seconds'] or 0, 3)} | {ph}")
    return "\n".join(lines)


def _analysis_system(job: Path, reg) -> str | None:
    for f in ("scorecard.json", "config.json", "request.json"):
        p = job / f
        if p.exists():
            try:
                ids = json.loads(p.read_text()).get("run_ids")
                if ids:
                    return reg.run(int(ids[0]))["system"]
            except Exception:  # noqa: BLE001
                continue
    return None


def scorecard_facts(reg, jobs_dir: Path, system_name: str, limit: int = 2) -> str:
    jobs_dir = Path(jobs_dir)
    if not jobs_dir.exists():
        return "No analyses yet."
    out = []
    for job in sorted(jobs_dir.glob("analyse_*"), reverse=True):
        if not (job / "scorecard.txt").exists() or _analysis_system(job, reg) != system_name:
            continue
        out.append(f"Analysis {job.name}:\n" + (job / "scorecard.txt").read_text().strip())
        if len(out) >= limit:
            break
    return "\n\n".join(out) if out else "No finished analyses of this system yet."


def job_facts(jobs_dir: Path, limit: int = 5) -> str:
    from ..jobs import read_status
    jobs_dir = Path(jobs_dir)
    if not jobs_dir.exists():
        return "No jobs."
    lines = []
    for job in sorted(jobs_dir.iterdir(), reverse=True)[:limit]:
        stt = read_status(job) or {}
        lines.append(f"{job.name}: {stt.get('state', '?')}, {stt.get('step', '')}"
                     + (f", error: {stt['error']}" if stt.get("error") else ""))
    return "\n".join(lines)


def build_context(system: ODESystem, reg=None, jobs_dir=None, vary=None, dt: float = 0.01,
                  session_facts: dict | None = None, symbolic: bool = True) -> str:
    """All facts, as one text block with headed sections."""
    vary = vary or list(system.param_ranges)[:2]
    parts = [("SYSTEM", system_facts(system, symbolic))]
    if vary:
        parts.append(("MODEL RECOMMENDATIONS (rule-based)", recommendation_facts(system, vary, dt)))
    for k, v in (session_facts or {}).items():
        parts.append((f"COMPUTED IN THIS SESSION: {k}", v))
    if reg is not None:
        parts.append(("TRAINED MODELS OF THIS SYSTEM", model_facts(reg, system.name)))
        if jobs_dir is not None:
            parts.append(("LATEST SCORECARDS (truth vs models)", scorecard_facts(reg, jobs_dir, system.name)))
            parts.append(("RECENT JOBS", job_facts(jobs_dir)))
    parts.append(("PASS THRESHOLDS (a model replicates only if all hold)",
                  ", ".join(f"{k} {'<=' if k.endswith(('err', 'err_rel')) or k == 'extra_fixed' else '>='} {v}"
                            for k, v in THRESHOLDS.items())))
    return "\n\n".join(f"## {h}\n{b}" for h, b in parts)


def diagram_summary(d, states) -> str:
    """Short text of a one-parameter diagram, for the session facts."""
    lines = [f"One-parameter diagram in {d.param} over [{_fmt(d.p_range[0])}, {_fmt(d.p_range[1])}], "
             f"other parameters {json.dumps({k: v for k, v in d.params.items() if k != d.param})}: "
             f"{len(d.branches)} branches"]
    for sp in d.special:
        extra = ""
        if sp.kind == "H":
            extra = f", {sp.data.get('type')}, l1 = {_fmt(sp.data.get('l1'))}, omega = {_fmt(sp.data.get('omega'))}"
        lines.append(f"  {sp.kind} at {d.param} = {_fmt(sp.p)}, state {_fmt(sp.x)}{extra}")
    return "\n".join(lines)


def two_param_summary(res, lpc=None) -> str:
    lines = [res.summary()]
    for kind in ("H", "LP"):
        c = res.curve(kind)
        if len(c["p1"]):
            pts = ", ".join(f"({_fmt(a)}, {_fmt(b)})" for a, b in list(zip(c["p1"], c["p2"]))[:12])
            lines.append(f"  {kind} curve points ({res.p1}, {res.p2}): {pts}")
    if lpc and len(lpc.get("p1", [])):
        edge = list(lpc.get("edge", [False] * len(lpc["p1"])))
        for label, keep in (("fold of cycles", False), ("stable cycle ends (homoclinic loop)", True)):
            pts = [(a, b) for a, b, e in zip(lpc["p1"], lpc["p2"], edge) if bool(e) == keep][:12]
            if pts:
                lines.append(f"  {label}: " + ", ".join(f"({_fmt(a)}, {_fmt(b)})" for a, b in pts))
    return "\n".join(lines)
