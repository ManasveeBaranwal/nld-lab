"""'Write a new system': one equation box, optional description in words, suggested ranges and region."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from nldlab.systems import ODESystem
from nldlab.systems.freeform import read_equations
from nldlab.systems.parser import SystemParseError

EXAMPLE = "x' = y\ny' = mu (1 - x^2) y - x"
HELP = ("One equation per line, written as on paper. All of these work: x' = ..., dx/dt = ..., ẋ = ..., xdot = ..., "
        "LaTeX (\\dot{x}, \\frac{dx}{dt}, \\lambda), Greek letters (λ μ ω), powers ^ ** ², and 2x or mu x for products. "
        "A second-order equation x'' = ... is turned into two first-order ones. Every name that is not a state "
        "is a parameter.")


def _st():
    return st.session_state.setdefault("writer", {"text": EXAMPLE, "values": {}, "ranges": {}, "vary": {}, "why": {},
                                                  "region": {}, "name": "my_system", "ver": 0})


def _bump(w):
    w["ver"] += 1


def _describe(w) -> None:
    """Ask the language model to write the system from a description."""
    import panel
    from nldlab.assistant import LLMError, make_backend, parse_actions
    from nldlab.assistant.actions import validate_system
    from nldlab.assistant.prompts import SYSTEM_PROMPT
    desc = st.session_state.get("writer_desc", "").strip()
    if not desc:
        return
    cfg = panel.settings()
    backend = make_backend({**cfg, "api_key": st.session_state.get("assistant_key")})
    ask = (f"Write this dynamical system for NLD-Lab: {desc}\n\nReply with a single nldlab system block only, with "
           "typical parameter values, ranges for the parameters worth varying, and a region of states.")
    try:
        with st.spinner(f"{backend.label} is writing the equations..."):
            reply = backend.complete([{"role": "user", "content": ask}], system=SYSTEM_PROMPT)
    except LLMError as exc:
        st.session_state["writer_error"] = f"The assistant is not available: {exc}"
        return
    props = [p for p in parse_actions(reply) if p.get("action") == "system"]
    if not props:
        st.session_state["writer_error"] = "The assistant did not return a system. Try describing it differently."
        return
    a, sysm = validate_system(props[0])
    if sysm is None:
        st.session_state["writer_error"] = "The assistant's system was not valid: " + "; ".join(a.errors)
        return
    eqs = sysm.to_dict()["equations"]
    eqs = eqs if isinstance(eqs, dict) else dict(zip(sysm.states, eqs))
    w["text"] = "\n".join(f"{x}' = {eqs[x]}" for x in sysm.states)
    w["name"] = sysm.name
    w["values"] = dict(sysm.params)
    w["ranges"] = {p: tuple(r) for p, r in sysm.param_ranges.items()}
    w["vary"] = {p: True for p in sysm.param_ranges}
    w["why"] = {p: "proposed by the assistant" for p in sysm.param_ranges}
    w["region"] = {k: tuple(v) for k, v in sysm.region.items()}
    _bump(w)


def write_new_system() -> None:
    w = _st()
    st.markdown("Write the equations as you would on paper. NLD-Lab finds the states and the parameters.")
    with st.expander("Or describe the system in words: the assistant writes the equations"):
        st.text_input("Description", key="writer_desc",
                      placeholder="for example: a Duffing oscillator with damping and a cubic stiffness")
        if st.button("Write the equations", key="writer_go"):
            _describe(w)
            st.rerun()
        if st.session_state.get("writer_error"):
            st.error(st.session_state.pop("writer_error"))

    text = st.text_area("Equations", value=w["text"], height=130, help=HELP, key=f"writer_text_{w['ver']}")
    w["text"] = text
    try:
        r = read_equations(text)
        ODESystem("check", r.states, {p: 1.0 for p in r.params}, r.equations)     # the strict parser's check
    except SystemParseError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Not a valid system: {exc}")
        return
    st.success(f"**{len(r.states)} state{'s' if len(r.states) > 1 else ''}:** {', '.join(r.states)}  ·  "
               f"**{len(r.params)} parameter{'s' if len(r.params) != 1 else ''}:** {', '.join(r.params) or 'none'}")
    with st.expander("How NLD-Lab read it"):
        st.code("\n".join(f"d{x}/dt = {e}" for x, e in r.equations.items()), language=None)
        for n in r.notes:
            st.caption(n)

    # ------------------------------------------------------------------ parameters
    st.markdown("**Parameters**")
    st.caption("**Value**: used whenever the parameter is not being varied (equilibria, basins, and as the fixed "
               "value in diagrams of the others). **Vary** with **min–max**: the parameter becomes an input of the "
               "models and is swept in the diagrams over that range; models are only trustworthy inside it.")
    rows = [{"parameter": p, "value": float(w["values"].get(p, 1.0)), "vary": bool(w["vary"].get(p, False)),
             "min": w["ranges"].get(p, (None, None))[0], "max": w["ranges"].get(p, (None, None))[1],
             "why this range": w["why"].get(p, "")} for p in r.params]
    df = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", key=f"writer_params_{w['ver']}",
                        disabled=["parameter", "why this range"],
                        column_config={"value": st.column_config.NumberColumn(format="%.4g"),
                                       "min": st.column_config.NumberColumn(format="%.4g"),
                                       "max": st.column_config.NumberColumn(format="%.4g")})
    for row in df.itertuples():
        w["values"][row.parameter] = float(row.value)
        w["vary"][row.parameter] = bool(row.vary)
        if pd.notna(row.min) and pd.notna(row.max):
            w["ranges"][row.parameter] = (float(row.min), float(row.max))
    name = st.text_input("Name", value=w["name"], key=f"writer_name_{w['ver']}")
    w["name"] = name

    def build(region=None, ranges=None):
        prm = {p: float(w["values"].get(p, 1.0)) for p in r.params}
        rg = ranges if ranges is not None else {p: w["ranges"][p] for p in r.params
                                                 if w["vary"].get(p) and p in w["ranges"] and w["ranges"][p][1] > w["ranges"][p][0]}
        return ODESystem(name=name.strip() or "my_system", states=r.states, params=prm, equations=r.equations,
                         param_ranges=rg, region=region if region is not None else dict(w["region"]),
                         description="Written in NLD-Lab")

    # ------------------------------------------------------------------ first look at the draft
    with st.container(border=True):
        st.markdown("**First look** · worked out from the equations as you write them")
        draft = build(region={}, ranges={})
        signs = w.get("signs") or None
        import look_view
        look, state = look_view.look_for(draft, signs=signs, saved=False)

        def apply_box(sug):
            for p, (lo, hi) in sug["box"].items():
                w["ranges"][p] = (lo, hi)
                w["vary"][p] = True
                w["why"][p] = "first look: " + sug["reason"].get(p, "")
            for p in r.params:
                if p not in sug["box"]:
                    w["vary"][p] = False
            if sug["region"]:
                w["region"] = dict(sug["region"])
            _bump(w)
            st.rerun()

        def apply_values(sug):
            w["values"].update(sug["values"])
            _bump(w)
            st.rerun()

        def apply_signs(sg):
            w["signs"] = sg
            st.rerun()

        def apply_typical(typ):
            w["values"].update(typ)
            _bump(w)
            st.rerun()

        if look is None:
            if state == "running":
                look_view.poll(draft, signs=signs, saved=False)
            else:
                st.caption(f"Not available: {state}")
        else:
            look_view.render_look(look, draft, "writer", apply_box, apply_values)
            look_view.render_ai(look, draft, "writer", apply_signs, apply_typical)

    if r.params and st.button("Suggest ranges for every parameter", key="writer_ranges",
                              help="Solves the bifurcation conditions of the exact analysis for each parameter (det J = 0, "
                                   "trace J = 0, Routh-Hurwitz, and the first Lyapunov coefficient for Bautin points) and "
                                   "keeps every critical value inside the range. Parameters without a closed form are "
                                   "scanned numerically. Set the values first."):
        from nldlab.systems.suggest import suggest_ranges
        with st.spinner("Solving the bifurcation conditions for each parameter..."):
            sug = suggest_ranges(build(region={}, ranges={}))
        def closeness(p):        # how close the nearest change is to the parameter's value
            v = w["values"][p]
            return min(abs(c - v) for c in sug[p]["changes"]) / max(1.0, abs(v))
        rank = {"exact": 0, "exact and normal form": 0, "numerical scan": 1}
        with_change = sorted([p for p in sug if sug[p]["changes"]],
                             key=lambda p: (rank.get(sug[p]["source"], 2), closeness(p)))
        for p, d in sug.items():
            w["ranges"][p] = d["range"]
            w["why"][p] = ("exact: " if d["source"].startswith("exact") else "") + d["reason"]
            w["vary"][p] = p in with_change[:2]
        _bump(w)
        st.rerun()

    # ------------------------------------------------------------------ region
    st.markdown("**Region of states**")
    st.caption("The box of states NLD-Lab works in: equilibria are searched here, training trajectories start here, "
               "and basin maps and plots cover it. Too small misses behaviour (a large oscillation); too large wastes "
               "training data on far-away states.")
    reg_rows = [{"state": x, "min": w["region"].get(x, (None, None))[0], "max": w["region"].get(x, (None, None))[1]}
                for x in r.states]
    rdf = st.data_editor(pd.DataFrame(reg_rows), hide_index=True, width="stretch", key=f"writer_region_{w['ver']}",
                         disabled=["state"], column_config={"min": st.column_config.NumberColumn(format="%.4g"),
                                                            "max": st.column_config.NumberColumn(format="%.4g")})
    for row in rdf.itertuples():
        if pd.notna(row.min) and pd.notna(row.max) and row.max > row.min:
            w["region"][row.state] = (float(row.min), float(row.max))
    if st.button("Suggest region", key="writer_region_go",
                 help="Simulates the system from many starting points, with parameters drawn from the ranges you "
                      "vary, and takes the box where the equilibria and the trajectories lie."):
        from nldlab.systems.suggest import suggest_region
        with st.spinner("Simulating trajectories..."):
            sysm = build(region={})
            w["region"] = suggest_region(sysm, sysm.param_ranges)
        _bump(w)
        st.rerun()

    # ------------------------------------------------------------------ use it
    st.divider()
    missing = [x for x in r.states if x not in w["region"]]
    if missing:
        st.caption("No region yet: it will be suggested automatically when you use the system.")
    if not any(w["vary"].get(p) for p in r.params):
        st.caption("No parameter is set to vary yet: the system can be analysed, but models need at least one "
                   "varied parameter. Tick 'vary' or use Suggest ranges.")
    if st.button("Use this system", type="primary", key="writer_use"):
        from common import save_system, set_system
        try:
            sysm = build()
            if missing:
                from nldlab.systems.suggest import suggest_region
                with st.spinner("Suggesting the region of states..."):
                    w["region"] = suggest_region(build(region={}), sysm.param_ranges)
                sysm = build()
            save_system(sysm)
            if w.get("signs"):
                from common import RUNS
                from nldlab.project import Project
                Project(RUNS, sysm.name).save_json("signs", w["signs"])
            set_system(sysm.to_dict())
            st.toast(f"{sysm.name} saved and selected")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Not accepted: {exc}")
