"""Page 1: choose or write a system; see its exact analysis and equilibria."""
import streamlit as st
import sympy as sp

import look_view

from common import (
    RUNS,
    frame,
    current_spec,
    current_system,
    get_system,
    known_systems,
    list_systems,
    save_system,
    set_system,
)
from nldlab import ODESystem
from nldlab.project import Project
from writer import write_new_system

main, s = frame('system', 'Define the system: {name}',
                'Write the equations, give every parameter a value and, for each one you want to vary, a range. Every other step works on this definition.',
                'Equations dx/dt = f(x, p) in your own symbols, and a value for every parameter.',
                'A saved system: equations, parameter values and ranges, and the region of states to study.',
                '**Analyse**: compute its bifurcations.')
with main:

    if st.session_state.get("system_source") == "Write a new one":
        st.session_state["system_source"] = "Write a new system"
    source = st.radio("Source", ["Benchmark library", "My saved systems", "Write a new system"], horizontal=True,
                      key="system_source")

    if source == "Benchmark library":
        names = list_systems()
        cur = current_spec() if isinstance(current_spec(), str) else "vdp_bautin"
        name = st.selectbox("System", names, index=names.index(cur) if cur in names else 0)
        s = get_system(name)
        st.caption(s.description)
        if st.button("Use this system", type="primary"):
            set_system(name)
            st.rerun()

    elif source == "My saved systems":
        saved = known_systems()
        if not saved:
            st.info("No saved systems yet. Write one under 'Write a new system', or import a project.")
        else:
            name = st.selectbox("Saved system", list(saved))
            if st.button("Use this system", type="primary"):
                set_system(saved[name])
                st.rerun()
        st.page_link("views/projects.py", label="All projects: what each holds, export and import",
                     icon=":material/inventory_2:")

    else:
        write_new_system()

    st.divider()
    try:
        s = current_system()
    except Exception as exc:  # noqa: BLE001
        st.error(f"The current system could not be loaded: {exc}")
        st.stop()

    st.subheader(f"Current system: {s.name}")
    for x, e in zip(s.x_sym, s.f_expr):
        st.latex(rf"\dot{{{sp.latex(x)}}} = {sp.latex(e)}")

    st.subheader("First look", anchor=False)
    st.caption("Worked out from the equations as soon as the system is placed: closed-form equilibria and their "
               "stability, the bifurcation conditions, the organising points, the plane of the two parameters that "
               "matter most, and suggested ranges, values and region. Nothing changes until you press a button.")

    def _save(d):
        new = ODESystem.from_dict(d)
        save_system(new)
        set_system(new.to_dict())
        st.rerun()

    def apply_box(sug):
        d = s.to_dict()
        d["param_ranges"] = {**d["param_ranges"], **{p: list(v) for p, v in sug["box"].items()}}
        if sug["region"]:
            d["region"] = {k: list(v) for k, v in sug["region"].items()}
        _save(d)

    def apply_values(sug):
        d = s.to_dict()
        d["params"] = {**d["params"], **sug["values"]}
        _save(d)

    def apply_signs(signs):
        Project(RUNS, s.name).save_json("signs", signs)
        st.rerun()

    def apply_typical(typ):
        d = s.to_dict()
        d["params"] = {**d["params"], **typ}
        _save(d)

    look, state = look_view.look_for(s)
    if look is None:
        if state == "running":
            look_view.poll(s)
        else:
            st.warning(f"The first look could not be computed: {state}")
            if st.button("Try again", key="look_retry"):
                st.session_state[f"retry_{look_view.look_key(s, look_view.signs_of(s.name))}"] = True
                st.rerun()
    else:
        look_view.render_look(look, s, "system", apply_box, apply_values)
        look_view.render_ai(look, s, "system", apply_signs, apply_typical)
        if look_view.signs_of(s.name):
            st.caption("Signs confirmed for this system: " + ", ".join(f"{p} {v}" for p, v in
                                                                         look_view.signs_of(s.name).items()))
