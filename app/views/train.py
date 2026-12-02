"""Page 3: choose models (with recommendations), set up data and training, run on the GPU."""
import json
import time

import streamlit as st

from common import frame, current_spec, current_system, jobs_panel, spec_json, start_job
from nldlab.assistant import explain, recommend

main, s = frame('train', 'Teach neural networks the dynamics of {name}',
                'NLD-Lab simulates many short trajectories and trains each chosen model to predict them. The varied parameters are model inputs, so one model covers the whole parameter range.',
                "A saved system. BifNet's knowledge losses also use its analysis (equilibria and Jacobians).",
                'Trained models with their learning curves, stored in the library.',
                '**Compare**: analyse each model like the true system and score it.')
with main:
    params = list(s.params)
    ranged = [p for p in params if p in s.param_ranges]

    st.subheader("1 · Parameters the models learn")
    st.write("Varied parameters become model inputs, so one model covers the whole parameter range. "
             "Two varied parameters allow two-parameter scorecards.")
    vary = st.multiselect("Varied parameters (1 or 2)", ranged, default=ranged[:2], max_selections=2)
    if not vary:
        st.warning("Choose at least one parameter with a range (set ranges on the System page).")
        st.stop()
    fixed = {p: s.params[p] for p in params if p not in vary}
    if fixed:
        st.caption("Fixed: " + ", ".join(f"{k} = {v:g}" for k, v in fixed.items()))

    st.subheader("2 · Data")
    c1, c2, c3, c4 = st.columns(4)
    n_chunks = c1.number_input("Trajectory chunks", 1000, 1_000_000, 100_000, step=10_000)
    chunk_len = c2.number_input("Steps per chunk", 2, 200, 10)
    dt = c3.number_input("Time step dt", 1e-4, 1.0, 0.01, format="%.4f")
    sampling = c4.selectbox("Starting points", ["uniform", "exclude_box", "boundary"],
                            help="uniform: anywhere in the region. exclude_box: leave out a box. "
                                 "boundary: start on the region's edge (use with a transient).")
    data = {"n_chunks": int(n_chunks), "chunk_len": int(chunk_len), "dt": float(dt), "sampling": sampling}
    import look_view
    look, _ = look_view.look_for(s, start=False)
    thin = (look or {}).get("plane", {}).get("thin") or []
    psamp = st.radio("Parameter values", ["uniform", "balanced"], horizontal=True, key="param_sampling",
                     index=1 if thin else 0,
                     format_func={"uniform": "uniform over the ranges",
                                  "balanced": "balanced across regions"}.get,
                     help="Balanced: the ranges are split into regions by the number and stability of equilibria "
                          "(as in the first look), and every region gets a fair share of the data: half shared "
                          "equally, half by area. Small regions near bifurcations are then not starved of data.")
    if thin and psamp == "uniform":
        st.caption("The first look found thin regions (" + ", ".join(thin) + "): uniform sampling puts few "
                   "trajectories there.")
    data["param_sampling"] = psamp
    if sampling == "exclude_box":
        st.caption("Box to leave out (no starting points inside it):")
        lo, hi = s.region_box()
        ex = {}
        cols = st.columns(len(s.states))
        for i, st_ in enumerate(s.states):
            a = cols[i].number_input(f"{st_} from", value=float(lo[i] / 2), key=f"ex_lo_{st_}")
            b = cols[i].number_input(f"{st_} to", value=float(hi[i] / 2), key=f"ex_hi_{st_}")
            ex[st_] = (a, b)
        data["exclude"] = ex
    if sampling == "boundary":
        data["transient"] = float(st.number_input("Transient time before recording", 0.0, 2000.0, 10.0))


    @st.cache_data(show_spinner=False)
    def _recommend(spec, vary_json, dt_):
        F, recs = recommend(current_system(), json.loads(vary_json), dt_)
        return F, recs


    st.subheader("3 · Models")
    with st.spinner("Looking at the system..."):
        F, recs = _recommend(spec_json(), json.dumps(vary), float(dt))
    with st.expander("Why these recommendations", expanded=False):
        st.markdown(explain(F, recs))

    c1, c2, c3 = st.columns(3)
    epochs = c1.number_input("Epochs", 1, 5000, 300)
    batch = c2.number_input("Batch size", 32, 65536, 1000)
    seeds_txt = c3.text_input("Seeds (comma separated)", "0")
    chosen = []
    for r in recs:
        with st.container(border=True):
            cols = st.columns([0.08, 0.92])
            on = cols[0].checkbox("use", value=r.score >= 0.55, key=f"use_{r.name}", label_visibility="collapsed")
            cols[1].markdown(f"**{r.name}** · `{r.kind}` · recommendation score {r.score:.2f}")
            cols[1].caption(" ".join(r.reasons))
            for c in r.cautions:
                cols[1].caption(f"⚠️ {c}")
            with cols[1].expander("settings"):
                arch_txt = st.text_input("Architecture", json.dumps(r.arch), key=f"arch_{r.name}")
                train_txt = st.text_input("Training", json.dumps({k: v for k, v in r.train.items() if k != 'epochs'}),
                                          key=f"train_{r.name}")
            if on:
                try:
                    tr = {**json.loads(train_txt), "epochs": int(epochs), "batch_size": int(batch)}
                    chosen.append({"name": r.name, "kind": r.kind, "arch": json.loads(arch_txt), "train": tr})
                except json.JSONDecodeError as exc:
                    st.error(f"Settings for {r.name} are not valid JSON: {exc}")

    st.subheader("4 · Run")
    tag = st.text_input("Name for this experiment", f"{s.name}-{time.strftime('%Y%m%d-%H%M')}")
    try:
        seeds = [int(x) for x in seeds_txt.replace(" ", "").split(",") if x != ""]
    except ValueError:
        seeds = [0]
        st.error("Seeds must be whole numbers separated by commas.")
    st.caption(f"{len(chosen)} model(s) × {len(seeds)} seed(s). Training runs in the background on the GPU if one is "
               "available; you can leave this page.")
    if st.button("Start training", type="primary", disabled=not chosen):
        spec = current_spec()
        cfg = {"system": spec if isinstance(spec, str) else s.to_dict(), "vary": vary, "data": data,
               "models": chosen, "seeds": seeds, "tag": tag.strip().replace(":", "-") or None}
        job = start_job("train", cfg, label=s.name)
        st.success(f"Started: {job.name}")

    st.subheader("Training jobs")
    jobs_panel("train")
