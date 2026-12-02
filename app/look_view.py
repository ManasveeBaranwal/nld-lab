"""The first look in the interface: started automatically, shown on the System page, in the writer, on the left
and in the assistant column."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from nldlab.analysis.firstlook import compare_ranges, look_key
from nldlab.jobs import load_look, look_path

SOURCE = {"exact": "exact", "normal form": "normal form", "numerical": "numerical", "numerical scan": "numerical"}
# validated categorical palette (light), used at low opacity for the regions of the plane
REGION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED = "#1F2328", "#57606A"


# ------------------------------------------------------------------ jobs
def _job_for(kind: str, key: str):
    from common import list_jobs
    for job, stt in list_jobs(kind):
        if job.name.endswith("_" + key):
            return job, stt
    return None, None


def signs_of(name: str) -> dict | None:
    """Parameter signs the user confirmed for a saved system (from the AI's reading), or None."""
    from common import RUNS
    from nldlab.project import Project
    return Project(RUNS, name).load_json("signs") or None


def look_for(system, signs: dict | None = None, start: bool = True, saved: bool = True) -> tuple[dict | None, str]:
    """(look or None, 'ready' | 'running' | 'failed: ...' | 'none'). Starts the background job when needed.
    For a saved system the confirmed signs are used unless given."""
    from common import RUNS, start_job
    if signs is None and saved:
        signs = signs_of(system.name)
    key = look_key(system, signs)
    look = load_look(RUNS, key)
    if look is not None and look.get("error") and st.session_state.pop(f"retry_{key}", None):
        look_path(RUNS, key).unlink(missing_ok=True)       # try again: compute it afresh
        look = None
        st.session_state[f"retry_{key}"] = True
    if look is not None:
        return look, "ready"
    job, stt = _job_for("firstlook", key)
    if stt is not None:
        if stt.get("state") in ("running", "starting"):
            return None, "running"
        if stt.get("state") == "failed" and not st.session_state.get(f"retry_{key}"):
            return None, "failed: " + str(stt.get("error", ""))
    if start:
        st.session_state.pop(f"retry_{key}", None)
        start_job("firstlook", {"system": system.to_dict(), "signs": signs}, label=key)
        return None, "running"
    return None, "none"


def ai_path(system):
    from common import RUNS
    from nldlab.analysis.firstlook import equations_key
    return look_path(RUNS, "ai_" + equations_key(system))


def ai_for(system, look: dict, start: bool = True) -> tuple[dict | None, str]:
    """The language model's recognition and summary for these equations (once, in the background; one job at a
    time, so editing a draft does not queue up many requests to a slow local model)."""
    from common import list_jobs, start_job
    import panel
    from nldlab.analysis.firstlook import equations_key
    ek = equations_key(system)
    f = ai_path(system)
    if f.exists() and not st.session_state.get(f"ai_retry_{ek}"):
        try:
            return json.loads(f.read_text()), "ready"
        except json.JSONDecodeError:
            pass
    job, stt = _job_for("ai_look", ek)
    if stt is not None and not st.session_state.get(f"ai_retry_{ek}"):
        if stt.get("state") in ("running", "starting"):
            return None, "running"
        if stt.get("state") == "failed":
            return None, "failed: " + str(stt.get("error", ""))
    if any(stt_.get("state") in ("running", "starting") for _, stt_ in list_jobs("ai_look")):
        return None, "waiting"
    if start and (panel.settings().get("auto_look", True) or st.session_state.get(f"ai_retry_{ek}")):
        st.session_state.pop(f"ai_retry_{ek}", None)
        cfg = {k: v for k, v in panel.settings().items() if k != "api_key"}
        env = {"NLDLAB_API_KEY": st.session_state["assistant_key"]} if st.session_state.get("assistant_key") else None
        start_job("ai_look", {"system": system.to_dict(), "key": look["key"], "out": ek, "settings": cfg},
                  label=ek, env=env)
        return None, "running"
    return None, "none"


def wait_then_rerun(path, what: str = "first look") -> None:
    """While a job runs: a small notice that refreshes the whole page once its result file is there."""
    @st.fragment(run_every="2s")
    def _poll():
        st.caption(f":material/hourglass_top: Working on the {what}… (a few seconds)")
        if path.exists():
            st.rerun(scope="app")
    _poll()


def poll(system, signs=None, saved: bool = True) -> None:
    from common import RUNS
    if signs is None and saved:
        signs = signs_of(system.name)
    wait_then_rerun(look_path(RUNS, look_key(system, signs)))


# ------------------------------------------------------------------ the picture of the parameter plane
def plane_figure(look: dict, ranges: dict | None = None, values: dict | None = None, small: bool = False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    from nldlab.plotting import apply_style
    apply_style()
    pl = look["plane"]
    mp = pl["map"]
    pair = pl["pair"]
    lab = np.array(mp["labels"])
    k = len(mp["legend"])
    cmap = ListedColormap([REGION_COLORS[i % len(REGION_COLORS)] for i in range(k)])
    fig, ax = plt.subplots(figsize=(3.4, 2.8) if small else (6.4, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    if len(pair) == 2:
        u, v = np.array(mp["axes"][0]), np.array(mp["axes"][1])
        ax.pcolormesh(u, v, lab, cmap=cmap, vmin=-0.5, vmax=k - 0.5, alpha=0.28, shading="nearest", linewidth=0)
        for key, vals in mp.get("curves", {}).items():
            arr = np.array([[np.nan if x is None else x for x in row] for row in vals], dtype=float)
            if np.all(~np.isfinite(arr)):
                continue
            which = key.split(":")[0]
            try:
                ax.contour(u, v, arr, levels=[0.0], colors=INK, linewidths=1.6 if which == "fold" else 1.4,
                           linestyles="solid" if which == "fold" else "dashed")
            except (ValueError, TypeError):
                pass
        for o in pl.get("codim2", []):
            ax.plot(o[pair[0]], o[pair[1]], "o", ms=8, mfc=INK, mec="white", mew=1.5, zorder=5)
            if not small:
                ax.annotate({"Bogdanov-Takens": "BT", "Bautin": "GH", "cusp": "CP", "zero-Hopf": "ZH"}.get(o["kind"], o["kind"]),
                            (o[pair[0]], o[pair[1]]), xytext=(6, 6), textcoords="offset points", color=INK, fontsize=9,
                            fontweight="bold")
        if values and all(p in values for p in pair):
            ax.plot(values[pair[0]], values[pair[1]], "o", ms=7, mfc="white", mec=INK, mew=1.8, zorder=6)
            if not small:
                ax.annotate("values", (values[pair[0]], values[pair[1]]), xytext=(6, -12), textcoords="offset points",
                            color=MUTED, fontsize=8)
        if ranges and all(p in ranges for p in pair):
            (a0, a1), (b0, b1) = ranges[pair[0]], ranges[pair[1]]
            ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, fill=False, ec=MUTED, lw=1.2, ls=":"))
        ax.set_xlim(u[0], u[-1])
        ax.set_ylim(v[0], v[-1])
        ax.set_xlabel(pair[0])
        ax.set_ylabel(pair[1])
    else:
        u = np.array(mp["axes"][0])
        fig.set_size_inches((3.4, 1.2) if small else (6.4, 1.9))
        h = (u[1] - u[0]) / 2 if len(u) > 1 else 0.5
        ax.imshow(lab[None, :], extent=[u[0] - h, u[-1] + h, 0, 1], aspect="auto", cmap=cmap, vmin=-0.5,
                  vmax=k - 0.5, alpha=0.35, interpolation="nearest")
        for c in look.get("critical", []):
            if c["param"] == pair[0]:
                ax.axvline(c["value"], color=INK, lw=1.5)
        if values and pair[0] in values:
            ax.axvline(values[pair[0]], color=MUTED, lw=1.2, ls=":")
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.set_xlabel(pair[0])
        ax.set_xlim(u[0], u[-1])
    if not small:
        handles = [Patch(color=REGION_COLORS[i % len(REGION_COLORS)], alpha=0.45, label=f"{lbl} ({100 * f:.0f}%)")
                   for i, (lbl, f) in enumerate(zip(mp["legend"], mp["fractions"]))]
        from matplotlib.lines import Line2D
        handles += [Line2D([], [], color=INK, lw=1.6, label="fold / branch point"),
                    Line2D([], [], color=INK, lw=1.4, ls="--", label="Hopf")] if len(pair) == 2 else []
        ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.grid(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ suggestions
def suggestion(look: dict, system) -> dict:
    """What the first look proposes: values (pair), ranges (pair), region, dt, and why."""
    pl = look.get("plane") or {}
    return {"pair": pl.get("pair", []), "box": {p: tuple(v) for p, v in (pl.get("box") or {}).items()},
            "reason": pl.get("reason", {}), "values": (pl.get("suggested") or {}).get("values", {}),
            "values_reason": (pl.get("suggested") or {}).get("reason", ""),
            "region": {k: tuple(v) for k, v in (look.get("region") or {}).items()}, "dt": look.get("dt")}


def _src(s: str) -> str:
    return {"exact": ":green-badge[exact]", "normal form": ":blue-badge[normal form]",
            "numerical": ":orange-badge[numerical]"}.get(SOURCE.get(s, s), f":gray-badge[{s}]")


def facts_block(items: list[dict]) -> None:
    for f in items:
        st.markdown(f"**{f['label']}** {_src(f['source'])} — {f['text']}")


def render_look(look: dict, system, where: str, on_apply_box=None, on_apply_values=None) -> None:
    """The first look, in full. `where` is used for widget keys."""
    if look.get("error"):
        st.warning(look["error"])
        if look.get("details"):
            with st.expander("Details (please send these if it keeps failing)"):
                st.code("\n\n".join(look["details"]), language=None)
        if st.button("Try again", key=f"look_again_{where}"):
            st.session_state[f"retry_{look['key']}"] = True
            st.rerun()
        return
    sug = suggestion(look, system)
    pl = look.get("plane") or {}
    for n in look.get("notes", []):
        st.info(n, icon=":material/info:")
    if look.get("details"):
        with st.expander("Details of the parts that failed"):
            st.code("\n\n".join(look["details"]), language=None)
    st.caption(f"Computed in {look.get('seconds', '?')} s from the equations and the parameter values · "
               "badges say where each fact comes from: exact (closed form), normal form, numerical.")

    # ---- suggested set-up
    with st.container(border=True):
        st.markdown("**Suggested set-up**")
        rows = []
        for p in system.params:
            in_pair = p in sug["pair"]
            rows.append({"parameter": p, "value now": system.params[p],
                         "suggested value": sug["values"].get(p, system.params[p]) if in_pair else system.params[p],
                         "suggested range": (f"[{sug['box'][p][0]:g}, {sug['box'][p][1]:g}]" if in_pair else "fixed"),
                         "why": sug["reason"].get(p, "not one of the two parameters chosen") if in_pair else
                         "kept fixed: the plane above uses the two parameters with the organising points"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if sug["region"]:
            st.caption("Region of states: " + ", ".join(f"{k} ∈ [{a:g}, {b:g}]" for k, (a, b) in sug["region"].items())
                       + (f" · time step dt ≈ {sug['dt']:g}" if sug["dt"] else "")
                       + " (where trajectories go over the suggested box, numerical)")
        if sug["values_reason"]:
            st.caption("Suggested values: " + sug["values_reason"] + ".")
        b1, b2 = st.columns(2)
        if on_apply_box and sug["box"] and b1.button("Use the suggested ranges and region", type="primary",
                                                     key=f"look_box_{where}", width="stretch"):
            on_apply_box(sug)
        if on_apply_values and sug["values"] and b2.button("Use the suggested values", key=f"look_vals_{where}",
                                                           width="stretch"):
            on_apply_values(sug)
        warn = compare_ranges(look, system)
        warn += [f"Thin region: {t} covers less than 3% of the box, so few training samples land there "
                 "(balanced sampling on the Train page fixes that)." for t in pl.get("thin", [])]
        warn += [f["text"] for f in look.get("defaults", [])]
        for w in warn:
            st.warning(w, icon=":material/warning:")

    # ---- the plane
    if pl.get("map"):
        c1, c2 = st.columns([3, 2])
        with c1:
            import matplotlib.pyplot as plt
            fig = plane_figure(look, ranges=system.param_ranges, values=system.params)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with c2:
            st.markdown(f"**The plane of {' and '.join(pl['pair'])}**")
            st.caption("Coloured areas: regions with a different number or stability of equilibria. Solid lines: "
                       "folds or branch points; dashed: Hopf. Dots: organising (codimension-2) points. Open circle: "
                       "the current values; dotted box: the current ranges. Limit cycles are not in this map; the "
                       "Analyse page computes them.")
            for o in pl.get("codim2", []):
                st.markdown(f"- **{o['kind']}** at " + ", ".join(f"{p} = {_z(o[p]):.4g}" for p in pl["pair"])
                            + f" {_src(o['source'])} — {o['why']}")
            if not pl.get("codim2"):
                st.caption("No organising point found in this plane: the box is set by the critical values.")

    # ---- the facts
    t1, t2, t3, t4 = st.tabs(["Equilibria and stability", "Bifurcation conditions", "Structure and scaling",
                              "Bounded? Timescales"])
    with t1:
        facts_block(look.get("equilibria", []))
        facts_block(look.get("stability", []))
        if look.get("at_values"):
            st.markdown("**At the current values**")
            st.dataframe(pd.DataFrame([{**{s: round(v, 6) for s, v in zip(system.states, e["x"])}, "type": e["kind"]}
                                       for e in look["at_values"]]), hide_index=True, width="stretch")
    with t2:
        facts_block(look.get("conditions", []) or [{"label": "Conditions", "text": "No closed form.",
                                                     "source": "exact"}])
        if look.get("critical"):
            st.markdown("**Critical values of each parameter** (the others at their values)")
            st.dataframe(pd.DataFrame([{"parameter": c["param"], "value": 0.0 if abs(c["value"]) < 1e-12 else c["value"],
                                        "bifurcation": c["kind"], "condition": c["condition"], "from": c["source"]}
                                       for c in look["critical"]]), hide_index=True, width="stretch")
    with t3:
        facts_block(look.get("reading", {}).get("facts", []))
        facts_block(look.get("structure", []))
        facts_block((look.get("scaling") or {}).get("facts", []))
    with t4:
        facts_block(look.get("boundedness", []))
        facts_block(look.get("timescales", []))


def short_llm_error(errors: list[str]) -> str:
    text = " ".join(errors)
    if "llama-server" in text:
        return ("Ollama is installed but broken on this computer (its llama-server program is missing), so the AI "
                "reading is skipped. Reinstall Ollama from ollama.com, then press Try again.")
    if "Cannot reach" in text or "Connection refused" in text:
        return "The language model is not running (Ollama not started?). Start it, then press Try again."
    return "No AI reading: " + (errors[0][:200] if errors else "no answer")


def render_ai(look: dict, system, where: str, on_signs=None, on_typical=None) -> None:
    """The language model's recognition, marked for confirmation."""
    ai, state = ai_for(system, look)
    with st.container(border=True):
        st.markdown("**From the AI** · please confirm")
        if state in ("running", "waiting"):
            wait_then_rerun(ai_path(system), "AI's reading")
            return
        if ai is None:
            st.caption("The language model is not available (" + state + "). Everything above is computed without it."
                       if state.startswith("failed") else "Automatic AI reading is off in the assistant settings.")
            if state.startswith("failed") and st.button("Try again", key=f"ai_retry_{where}"):
                from nldlab.analysis.firstlook import equations_key
                st.session_state[f"ai_retry_{equations_key(system)}"] = True
                st.rerun()
            return
        rec = ai.get("recognition")
        if not rec:
            st.caption(short_llm_error(ai.get("errors", [])))
            if st.button("Try again", key=f"ai_retry2_{where}"):
                from nldlab.analysis.firstlook import equations_key
                st.session_state[f"ai_retry_{equations_key(system)}"] = True
                st.rerun()
            return
        st.markdown(f"Looks like **{rec['model']}**" + (f" ({rec['field']})" if rec.get("field") else "")
                    + f" · confidence {rec['confidence']} · {ai.get('model', '')}")
        rows = [{"name": s, "meaning": m, "sign": "", "typical value": None} for s, m in rec["states"].items()]
        rows += [{"name": p, "meaning": d["meaning"], "sign": d["sign"], "typical value": d["typical"]}
                 for p, d in rec["parameters"].items()]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("These are the model's suggestions, not computed. Signs restrict the ranges; typical values "
                   "replace the parameter values. Nothing changes until you press a button.")
        c1, c2 = st.columns(2)
        signs = {p: d["sign"] for p, d in rec["parameters"].items() if d["sign"] != "any"}
        if on_signs and signs and c1.button("Use these signs", key=f"ai_signs_{where}", width="stretch"):
            on_signs(signs)
        typ = {p: d["typical"] for p, d in rec["parameters"].items() if d["typical"] is not None}
        if on_typical and typ and c2.button("Use the typical values", key=f"ai_typ_{where}", width="stretch"):
            on_typical(typ)


# ------------------------------------------------------------------ compact versions
def _z(v: float) -> float:
    return 0.0 if abs(v) < 1e-9 else v


def compact_facts(look: dict) -> list[str]:
    """A few lines for the left panel and the assistant's facts card."""
    out = []
    eqs = [f for f in look.get("equilibria", []) if f["label"].startswith("Equilibrium")]
    if eqs:
        out.append(f"{len(eqs)} equilibri{'um' if len(eqs) == 1 else 'a'} in closed form")
    elif look.get("equilibria"):
        out.append("equilibria: numerical only")
    sc = look.get("scaling") or {}
    if sc.get("removable"):
        out.append(f"{sc['essential']} essential parameter{'s' if sc['essential'] != 1 else ''} "
                   f"({', '.join(sc['removable'])} only by sign)")
    for f in look.get("structure", []):
        if f["label"] == "Symmetry":
            out.append("symmetric under " + ", ".join(f.get("sym", [])) + " → "
                       + ", ".join("−" + v for v in f.get("sym", [])))
    pl = look.get("plane") or {}
    if pl:
        out.append("plane: " + " × ".join(f"{p} ∈ [{pl['box'][p][0]:g}, {pl['box'][p][1]:g}]" for p in pl["pair"]))
        for o in pl.get("codim2", [])[:3]:
            out.append(f"{o['kind']} at " + ", ".join(f"{p} = {_z(o[p]):.3g}" for p in pl["pair"]))
        if pl.get("map"):
            out.append(f"{len(pl['map']['legend'])} regions of equilibria")
    for c in look.get("critical", [])[:4]:
        v = 0.0 if abs(c["value"]) < 1e-12 else c["value"]
        out.append(f"{c['kind']} at {c['param']} = {v:.4g}")
    return out


def summary_for_assistant(look: dict) -> str:
    from nldlab.assistant.ailook import facts_text
    return facts_text("", look)


def training_facts(look: dict, system) -> list[str]:
    """For the assistant column: what a trained model must get right, and what to fix in the set-up."""
    out = []
    pl = look.get("plane") or {}
    for o in pl.get("codim2", [])[:3]:
        out.append(f"A model must place the **{o['kind']}** point at "
                   + ", ".join(f"{p} = {_z(o[p]):.3g}" for p in pl["pair"]) + ".")
    for c in look.get("critical", [])[:3]:
        out.append(f"{c['kind']} at {c['param']} = {_z(c['value']):.4g} ({c['source']}).")
    out += compare_ranges(look, system)
    out += [f"Thin region: {t}; consider balanced sampling." for t in pl.get("thin", [])]
    for f in look.get("timescales", []):
        if f["label"] == "Stiffness":
            out.append(f["text"])
    return out
