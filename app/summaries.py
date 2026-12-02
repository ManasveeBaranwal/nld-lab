"""What the assistant column says on each page without asking a language model: plain facts from saved results."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

from nldlab.project import Project, fingerprint, summarise


@dataclass
class Summary:
    on_page: str
    must: list[str] = field(default_factory=list)
    next_text: str = ""
    next_page: str | None = None
    next_label: str = ""
    facts: str = ""           # extra text for the language model


# ------------------------------------------------------------------ cached data access
def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False, max_entries=32)
def _analysis(root: str, name: str, mtime: float):
    return Project(root, name).load_analysis()


def analysis(root, system):
    """(results or None, 'none' | 'current' | 'outdated')."""
    f = Path(root) / "projects" / system.name / "analysis.pkl"
    res = _analysis(str(root), system.name, _mtime(f))
    if not res:
        return None, "none"
    return res, ("current" if res.get("fingerprint") == fingerprint(system) else "outdated")


def runs_of(reg, system):
    return [r for r in reg.runs() if r["system"] == system.name]


def scorecards_of(reg, jobs_dir: Path, system):
    ids = {r["id"] for r in runs_of(reg, system)}
    out = []
    for job in sorted(Path(jobs_dir).glob("analyse_*"), reverse=True) if Path(jobs_dir).exists() else []:
        f = job / "scorecard.json"
        if not f.exists():
            continue
        try:
            sc = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        rids = sc.get("run_ids") or [int(k.split(":")[0]) for k in sc.get("models", {}) if k.split(":")[0].isdigit()]
        if rids and set(rids) <= ids:
            out.append((job, sc))
    return out


@st.cache_data(show_spinner=False, max_entries=32)
def _features(spec: str, vary: tuple):
    from nldlab.assistant.recommend import system_features
    from common import current_system
    return system_features(current_system(), list(vary))


@st.cache_data(show_spinner=False, max_entries=32)
def _equilibria(spec: str):
    from nldlab.analysis import find_equilibria
    from common import current_system
    return find_equilibria(current_system())


@st.cache_data(show_spinner=False, max_entries=32)
def _recommend(spec: str, vary: tuple):
    from nldlab.assistant import recommend
    from common import current_system
    return recommend(current_system(), list(vary), 0.01)[1]


def _fmt(x) -> str:
    return "(" + ", ".join(f"{v:.3g}" for v in x) + ")"


# ------------------------------------------------------------------ page summaries
def summary(page: str, system, spec: str, root, reg, jobs_dir) -> Summary:
    fn = {"system": _system, "analyse": _analyse, "train": _train, "compare": _compare, "share": _share,
          "library": _library, "projects": _projects}[page]
    try:
        return fn(system, spec, root, reg, jobs_dir)
    except Exception as exc:  # noqa: BLE001 - the panel must never break a page
        return Summary(f"(Could not summarise this page: {exc})")


def _system(s, spec, root, reg, jobs_dir) -> Summary:
    ranged = [p for p in s.params if p in s.param_ranges]
    fixed = [p for p in s.params if p not in s.param_ranges]
    F = _features(spec, tuple(ranged[:2]))
    text = (f"**{s.name}** has {s.n} state{'s' if s.n > 1 else ''} ({', '.join(s.states)}) and "
            f"{len(s.params)} parameter{'s' if len(s.params) != 1 else ''}. ")
    text += (f"{', '.join(ranged)} can vary; " if ranged else "No parameter has a range yet, so nothing can vary; ")
    text += (f"{', '.join(fixed)} stay{'s' if len(fixed) == 1 else ''} fixed. " if fixed else "")
    text += (f"The equations are a polynomial of degree {F.degree}. " if F.polynomial else "The equations are not polynomial. ")
    if F.odd_symmetric:
        text += "They are odd-symmetric, f(−x) = −f(x). "
    eqs = _equilibria(spec)
    if eqs:
        text += f"At the default values there {'is' if len(eqs) == 1 else 'are'} {len(eqs)} equilibri{'um' if len(eqs) == 1 else 'a'}: " \
            + "; ".join(f"{_fmt(e.x)} {e.kind}" for e in eqs[:3]) + "."
    must = []
    if not ranged:
        must.append("Give at least one parameter a range: only ranged parameters can be analysed and learned.")
    if F.stiff:
        must.append(f"The dynamics are fast (rates up to about {F.max_rate:.0f} per time unit): training uses a small step.")
    res, state = analysis(root, s)
    if state == "none":
        return Summary(text, must, "Run the full analysis of this system.", "views/analysis.py", "Analyse everything")
    if state == "outdated":
        return Summary(text, must, "The equations changed since the last analysis: analyse again.", "views/analysis.py", "Analyse again")
    return Summary(text, must, "The analysis is saved. Look at it, or train models.", "views/analysis.py", "See the analysis")


def _analyse(s, spec, root, reg, jobs_dir) -> Summary:
    res, state = analysis(root, s)
    if state == "none":
        return Summary("Not analysed yet. **Analyse everything** computes the exact analysis, the equilibria, the "
                       "one- and two-parameter diagrams with limit cycles, and the basins, in the background, and "
                       "saves them with the system.", [], "Start the analysis with the button above.")
    sm = summarise(res)
    lines = []
    if state == "outdated":
        lines.append("⚠️ These results belong to an earlier version of the equations; analyse again.")
    if res.get("partial"):
        lines.append("The analysis is still running; results appear as each part finishes.")
    if sm.get("equilibria"):
        lines.append("Equilibria at the default values: " + "; ".join(sm["equilibria"]) + ".")
    if sm.get("critical"):
        lines.append("From the exact analysis: " + "; ".join(sm["critical"]) + ".")
    for p, pts in sm.get("one_param", {}).items():
        if pts:
            lines.append(f"Varying **{p}**: " + "; ".join(pts) + ".")
        else:
            lines.append(f"Varying **{p}**: no bifurcation in its range.")
    two = sm.get("two_param")
    if two:
        lines.append(f"In the ({', '.join(two['params'])}) plane: " + "; ".join(two["facts"]) + ".")
    sub = any("subcritical" in t for pts in sm.get("one_param", {}).values() for t in pts)
    has_lpc = bool(two and any(t.startswith("fold of cycles") for t in two["facts"]))
    if sub and has_lpc:
        lines.append("Between the fold of cycles and the Hopf line the system is **bistable**: a stable equilibrium "
                     "and a stable cycle coexist, so where a trajectory ends depends on where it starts.")
    if sm.get("errors"):
        lines.append("Parts that could not be computed: " + ", ".join(sm["errors"]) + ".")
    must = []
    for p, pts in sm.get("one_param", {}).items():
        for t in pts:
            if t[:2] in ("H ", "LP", "BP"):
                must.append(t)
    if two:
        must += [t for t in two["facts"] if " point at " in t or t.startswith("fold of cycles")]
    return Summary("\n\n".join(lines), must[:6], "Train models on this system, then compare them with these results.",
                   "views/train.py", "Train models", facts=json.dumps(sm, default=str))


def _train(s, spec, root, reg, jobs_dir) -> Summary:
    runs = runs_of(reg, s)
    ranged = [p for p in s.params if p in s.param_ranges]
    recs = _recommend(spec, tuple(ranged[:2])) if ranged else []
    text = (f"**{len(runs)}** model{'s' if len(runs) != 1 else ''} of {s.name} trained so far"
            + (f" ({', '.join(sorted({r['kind'] for r in runs}))})." if runs else "."))
    if recs:
        text += " For this system the recommender ranks first: " + "; ".join(
            f"**{r.name}** ({r.reasons[0].rstrip('.')})" for r in recs[:2]) + "."
    epochs = [r["metrics"].get("epochs") or r["train_config"].get("epochs") or 0 for r in runs]
    must = []
    if runs and max(epochs) < 50:
        must.append(f"Your models so far trained for at most {max(epochs)} epochs: a quick run. Train longer before drawing conclusions.")
    if runs and not scorecards_of(reg, jobs_dir, s):
        return Summary(text, must, "Your models have not been compared with the true system yet.", "views/results.py", "Compare models")
    return Summary(text, must, "When training finishes, compare the models with the true system.", "views/results.py", "Go to Compare")


def _compare(s, spec, root, reg, jobs_dir) -> Summary:
    scs = scorecards_of(reg, jobs_dir, s)
    if not scs:
        return Summary("No scorecard for this system yet. Pick trained models and press **Analyse models**: each is "
                       "analysed like the true system and scored.", [], "Train models first if there are none.",
                       "views/train.py", "Train models")
    job, sc = scs[0]
    rows = []
    for name, r in sc.get("models", {}).items():
        m = r.get("metrics", {})
        err = m.get("hopf_err", m.get("special_err"))
        rows.append((name, bool(m.get("replicates")), err, m.get("type_agree")))
    reps = [n for n, ok, _, _ in rows if ok]
    text = f"Latest scorecard ({job.name.split('_', 1)[-1]}): **{len(reps)} of {len(rows)}** models reproduce the system"
    text += (f" ({', '.join(n.split(':')[-1] for n in reps)})." if reps else ".")
    nets = [r for r in rows if r[2] is not None and "sindy" not in r[0]]
    if nets:
        best = min(nets, key=lambda r: r[2])
        text += f" The closest network is **{best[0].split(':')[-1]}** (Hopf/special-point error {best[2]:.3g})."
    bad_type = [r for r in rows if r[3] is not None and r[3] < 0.5]
    if bad_type:
        text += " " + ", ".join(r[0].split(":")[-1] for r in bad_type) + " get the bifurcation type wrong more often than right."
    epochs = [rr["metrics"].get("epochs") or 0 for rr in runs_of(reg, s)]
    must = []
    if epochs and max(epochs) < 50:
        must.append("These models come from a quick run; train fully (ideally with two seeds) before drawing conclusions.")
    return Summary(text, must, "Share the results with the community dataset, or train again.", "views/share.py", "Share (optional)")


def _share(s, spec, root, reg, jobs_dir) -> Summary:
    runs = reg.runs()
    systems = sorted({r["system"] for r in runs})
    contrib = Path(root) / "contributions"
    n_sent = len(list(contrib.glob("*/receipt.json"))) if contrib.exists() else 0
    text = (f"You have **{len(runs)}** trained models of {len(systems)} system(s) ({', '.join(systems)}). "
            "Sharing is optional and nothing is sent automatically: choose experiments, look at every file, and "
            "send the zip yourself.")
    if n_sent:
        text += f" You have prepared {n_sent} contribution(s) before; their withdrawal keys are listed below."
    return Summary(text, ["Keep unpublished systems private: then only their structure and scores are shared."])


def _library(s, spec, root, reg, jobs_dir) -> Summary:
    runs, ds = reg.runs(), reg.datasets()
    return Summary(f"Stored on this computer: **{len(runs)}** trained models and **{len(ds)}** datasets, across "
                   f"{len({r['system'] for r in runs})} system(s). Everything can be downloaded from here.")


def _projects(s, spec, root, reg, jobs_dir) -> Summary:
    from nldlab.project import list_projects
    names = list_projects(root)
    runs = reg.runs()
    res, state = analysis(root, s)
    text = (f"**{len(names)}** project(s) on this computer. The open one is **{s.name}**: analysis "
            f"{ {'none': 'not run', 'current': 'done', 'outdated': 'out of date'}[state] }, "
            f"{sum(r['system'] == s.name for r in runs)} model(s).")
    return Summary(text, ["An exported zip holds plain files only; importing recomputes the analysis and loads "
                          "models as plain tensors.",
                          "Training data can be large: leave it out of the export if only results are needed."])
