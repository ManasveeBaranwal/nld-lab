"""Page 2: bifurcation analysis of the current system."""
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st

from common import frame, current_system, show_and_download, spec_json
from nldlab.analysis import (
    basin_map,
    bifurcation_diagram_1d,
    cycle_fold_curve,
    find_planar_cycles,
    two_parameter_scan,
)
from nldlab.assistant.context import diagram_summary, two_param_summary
from nldlab.export import basins_tables, cycles_table, diagram_tables, two_param_tables
from nldlab.plotting import plot_basins, plot_diagram_1d, plot_two_param

main, s = frame('analyse', 'The true bifurcation structure of {name}',
                'Where the equilibria change stability and which oscillations appear as the parameters vary. Trained models are scored against exactly these results in step 4.',
                'A saved system with ranges for the parameters to vary.',
                'Equilibria, one- and two-parameter diagrams, cycles and basins, saved with the system.',
                '**Train** models; **Compare** scores them against these results.')
with main:
    params = list(s.params)


    def fixed_inputs(exclude, key):
        vals = {}
        others = [p for p in params if p not in exclude]
        if others:
            cols = st.columns(min(len(others), 4))
            for i, p in enumerate(others):
                vals[p] = cols[i % len(cols)].number_input(f"{p} =", value=float(s.params[p]), key=f"{key}_{p}", format="%.4g")
        return vals


    def range_inputs(p, key):
        lo, hi = s.param_ranges.get(p, (s.params[p] - 1.0, s.params[p] + 1.0))
        c1, c2 = st.columns(2)
        a = c1.number_input(f"{p} from", value=float(lo), key=f"{key}_lo", format="%.4g")
        b = c2.number_input(f"{p} to", value=float(hi), key=f"{key}_hi", format="%.4g")
        return (min(a, b), max(a, b))


    @st.cache_data(show_spinner=False)
    def _diagram(spec, p, rng, fixed_json):
        return bifurcation_diagram_1d(current_system(), p, rng, json.loads(fixed_json) or None)


    @st.cache_data(show_spinner=False)
    def _cycles(spec, p, rng, fixed_json, n):
        fixed = json.loads(fixed_json)
        out = []
        for v in np.linspace(*rng, n):
            for c in find_planar_cycles(current_system(), dict(fixed, **{p: float(v)})):
                out.append((float(v), c))
        return out


    @st.cache_data(show_spinner=False)
    def _scan(spec, p1, p2, r1, r2, n2, fixed_json):
        return two_parameter_scan(current_system(), p1, p2, r1, np.linspace(r2[0] + 0.0117 * (r2[1] - r2[0]),
                                  r2[1] - 0.0167 * (r2[1] - r2[0]), n2), params=json.loads(fixed_json) or None)


    @st.cache_data(show_spinner=False)
    def _lpc(spec, p1, p2, r1, r2, n, fixed_json):
        return cycle_fold_curve(current_system(), p1, p2, np.linspace(r2[1], r2[0], n), json.loads(fixed_json) or None, r1)


    @st.cache_data(show_spinner=False)
    def _basins(spec, fixed_json, res, t_end):
        return basin_map(current_system(), json.loads(fixed_json), resolution=res, t_end=t_end)


    tab0, tab1, tab2, tab3 = st.tabs(["Saved results", "Explore: one parameter", "Explore: two parameters",
                                      "Explore: basins"])

    with tab0:
        import summaries
        from common import RUNS, current_spec, list_jobs, start_job
        res, state = summaries.analysis(RUNS, s)
        jobs = [(j, stt) for j, stt in list_jobs("system_analysis") if j.name.endswith("_" + s.name)]
        running = [j for j, stt in jobs if stt.get("state") in ("running", "starting")]
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        with c1:
            if state == "none":
                st.markdown("Not analysed yet. One click computes everything below and saves it with the system.")
            else:
                parts = {"exact": "Exact analysis", "equilibria": "Equilibria", "one_param": "One parameter",
                         "two_param": "Two parameters", "basins": "Basins"}
                st.markdown(" ".join(f":green-badge[:material/check: {v}]" if res.get(k) else f":gray-badge[{v}]"
                                     for k, v in parts.items()))
                if res.get("partial"):
                    st.caption("Analysis in progress: finished parts are shown as they arrive.")
                else:
                    st.caption(f"Computed {res.get('computed', '?')} in {res.get('seconds', '?')} s"
                               + (" · out of date: the equations changed" if state == "outdated" else ""))
        label = "Analyse everything" if state == "none" else "Analyse everything again"
        if c2.button(label, type="primary", disabled=bool(running), width="stretch", key="analyse_all"):
            start_job("system_analysis", {"system": current_spec()}, label=s.name)
            st.rerun()

        if running:
            @st.fragment(run_every="3s")
            def _progress():
                from common import read_status
                stt = read_status(running[0]) or {}
                st.progress(float(stt.get("progress", 0.0)), text=f"Analysing: {stt.get('step', 'starting')}")
                if stt.get("state") in ("done", "failed"):
                    st.rerun()
            _progress()

        if res:
            if res.get("errors"):
                st.warning("Some parts could not be computed: " + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()))
            one = res.get("one_param") or {}
            if one:
                pick = st.segmented_control("One-parameter diagram in", list(one), default=list(one)[0], key="saved_p")
                item = one.get(pick or list(one)[0])
                coord = st.selectbox("Plot state", s.states, key="saved_coord") if s.n > 1 else s.states[0]
                with st.container(border=True):
                    ax = plot_diagram_1d(item["diagram"], coord=s.states.index(coord), cycles=item.get("cycles"))
                    tabs_ = diagram_tables(item["diagram"], s.states)
                    if item.get("cycles"):
                        tabs_["limit_cycles"] = cycles_table(item["cycles"], pick, s.states)
                    show_and_download(f"{s.name}_diagram_{pick}", ax.figure, tabs_, {"parameter": pick, "saved": True}, key="saved")
            two = res.get("two_param")
            if two:
                with st.container(border=True):
                    r = two["result"]
                    ax = plot_two_param(r, lpc=two.get("lpc"))
                    show_and_download(f"{s.name}_two_param_{r.p1}_{r.p2}", ax.figure, two_param_tables(r, two.get("lpc")),
                                      {"horizontal": r.p1, "vertical": r.p2, "saved": True}, key="saved")
            ca, cb = st.columns(2)
            with ca.container(border=True):
                st.markdown("**Equilibria** at the default values")
                eqs = res.get("equilibria") or []
                if eqs:
                    st.dataframe(pd.DataFrame([{**{v: float(x) for v, x in zip(s.states, e.x)}, "type": e.kind,
                                                "eigenvalues": ", ".join(f"{z.real:.4g}{z.imag:+.4g}i" if abs(z.imag) > 1e-12
                                                                         else f"{z.real:.4g}" for z in e.eigenvalues)}
                                               for e in eqs]), hide_index=True, width="stretch")
                else:
                    st.caption("None in the region of interest.")
            with cb.container(border=True):
                st.markdown("**Exact analysis**")
                st.code(res.get("exact") or "not available", language=None)
            crit = (res.get("critical") or {}).get("criticals") or []
            with st.container(border=True):
                st.markdown("**Critical parameter values** · where the bifurcations are, and the condition that gives each")
                if crit:
                    st.dataframe(pd.DataFrame([{"parameter": c["param"], "value": 0.0 if abs(c["value"]) < 1e-12 else c["value"],
                                                "bifurcation": c["kind"], "condition": c["condition"], "from": c["source"],
                                                "at equilibrium": c["equilibrium"]} for c in crit]),
                                 hide_index=True, width="stretch")
                else:
                    st.caption((res.get("critical") or {}).get("note") or "None found in closed form; see the diagrams.")
            b = res.get("basins")
            if b:
                with st.container(border=True):
                    st.markdown("**Basins of attraction** at the default values")
                    show_and_download(f"{s.name}_basins", plot_basins(b["map"]).figure, basins_tables(b["map"]),
                                      {"params": b["params"], "saved": True}, key="saved")

    with tab1:
        p = st.selectbox("Parameter", params, key="d1_p")
        rng = range_inputs(p, "d1")
        fixed = fixed_inputs([p], "d1")
        want_cycles = s.n == 2 and st.checkbox("Also find limit cycles (2D systems; slower)", key="d1_cyc")
        n_cyc = st.slider("Parameter values for cycles", 5, 40, 15, key="d1_ncyc") if want_cycles else 0
        if st.button("Compute diagram", type="primary", key="d1_go"):
            st.session_state["d1_done"] = (p, rng, json.dumps(fixed, sort_keys=True), n_cyc)
        if st.session_state.get("d1_done"):
            p_, rng_, fj, nc = st.session_state["d1_done"]
            with st.spinner("Continuing equilibrium branches..."):
                d = _diagram(spec_json(), p_, tuple(rng_), fj)
                cyc = _cycles(spec_json(), p_, tuple(rng_), fj, nc) if nc else None
            coord = st.selectbox("Plot state", s.states, key="d1_coord")
            ax = plot_diagram_1d(d, coord=s.states.index(coord), cycles=cyc)
            st.session_state.setdefault("facts", {})[f"{s.name}:one-parameter diagram in {p_}"] = diagram_summary(d, s.states)
            tabs_ = diagram_tables(d, s.states)
            if cyc:
                tabs_["limit_cycles"] = cycles_table(cyc, p_, s.states)
            show_and_download(f"{s.name}_diagram_{p_}", ax.figure, tabs_,
                              {"parameter": p_, "range": rng_, "fixed": json.loads(fj), "cycle_values": nc,
                               "plotted_state": coord})
            if d.special:
                st.dataframe(pd.DataFrame([{
                    "type": sp_.kind, p_: sp_.p, **{st_: float(v) for st_, v in zip(s.states, sp_.x)},
                    "detail": (f"{sp_.data['type']}, l1 = {sp_.data['l1']:.4g}, omega = {sp_.data['omega']:.4g}"
                               if sp_.kind == "H" else ""),
                } for sp_ in d.special]), hide_index=True, width="stretch")
            else:
                st.info("No folds, branch points or Hopf points in this range.")
            st.caption("LP: fold (limit point). BP: branch point. H: Hopf; l1 < 0 supercritical, l1 > 0 subcritical.")

    with tab2:
        if len(params) < 2:
            st.info("The system has only one parameter.")
        else:
            c1, c2 = st.columns(2)
            p1 = c1.selectbox("Horizontal parameter", params, key="d2_p1")
            p2 = c2.selectbox("Vertical parameter", [q for q in params if q != p1], key="d2_p2")
            r1 = range_inputs(p1, "d2a")
            r2 = range_inputs(p2, "d2b")
            fixed2 = fixed_inputs([p1, p2], "d2")
            n2 = st.slider("Slices in the vertical parameter", 5, 41, 13, key="d2_n")
            want_lpc = s.n == 2 and st.checkbox("Also trace the fold-of-cycles curve (2D systems; slower)", key="d2_lpc")
            if st.button("Compute two-parameter diagram", type="primary", key="d2_go"):
                st.session_state["d2_done"] = (p1, p2, r1, r2, n2, json.dumps(fixed2, sort_keys=True), want_lpc)
            if st.session_state.get("d2_done"):
                p1_, p2_, r1_, r2_, n2_, fj2, wl = st.session_state["d2_done"]
                with st.spinner("Scanning slices and locating codimension-2 points..."):
                    res = _scan(spec_json(), p1_, p2_, tuple(r1_), tuple(r2_), n2_, fj2)
                    lpc = _lpc(spec_json(), p1_, p2_, tuple(r1_), tuple(r2_), max(6, n2_ // 2), fj2) if wl else None
                st.session_state.setdefault("facts", {})[f"{s.name}:two-parameter diagram in ({p1_}, {p2_})"] = \
                    two_param_summary(res, lpc)
                ax = plot_two_param(res, lpc=lpc)
                ax.set_ylim(*r2_)
                show_and_download(f"{s.name}_two_param_{p1_}_{p2_}", ax.figure, two_param_tables(res, lpc),
                                  {"horizontal": p1_, "vertical": p2_, "ranges": [r1_, r2_], "slices": n2_,
                                   "fixed": json.loads(fj2), "fold_of_cycles": wl})
                if res.codim2:
                    st.dataframe(pd.DataFrame([{"type": c.kind, p1_: c.p1, p2_: c.p2, "approximate": c.approx}
                                               for c in res.codim2]), hide_index=True)
                st.caption("GH: Bautin (generalised Hopf). BT: Bogdanov-Takens. CP: cusp.")

    with tab3:
        fixed3 = {p: st.number_input(f"{p} =", value=float(s.params[p]), key=f"b_{p}", format="%.4g") for p in params}
        c1, c2 = st.columns(2)
        res_ = c1.slider("Grid resolution", 30, 300, 120, key="b_res")
        t_end = c2.slider("Integration time", 5.0, 200.0, 40.0, key="b_t")
        if st.button("Compute basins", type="primary", key="b_go"):
            st.session_state["b_done"] = (json.dumps(fixed3, sort_keys=True), res_, t_end)
        if st.session_state.get("b_done"):
            fj3, rr, te = st.session_state["b_done"]
            with st.spinner("Integrating trajectories from every grid point..."):
                bm = _basins(spec_json(), fj3, rr, te)
            st.dataframe(pd.DataFrame([bm.fractions()]), hide_index=True)
            show_and_download(f"{s.name}_basins", plot_basins(bm).figure, basins_tables(bm),
                              {"params": json.loads(fj3), "resolution": rr, "t_end": te})
