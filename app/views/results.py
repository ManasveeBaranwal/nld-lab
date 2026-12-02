"""Page 4: trained models, their scorecards and comparison figures."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from common import frame, JOBS_DIR, jobs_panel, list_jobs, registry, start_job
from nldlab.compare.scorecard import THRESHOLDS
from nldlab.export import models_bundle, zip_folder

main, s = frame('compare', 'Do the models reproduce the bifurcations?',
                'Each trained model is analysed exactly like the true system; its bifurcation points, their types, the fold of cycles and stability are scored against the truth. A small training error is not enough.',
                'Trained models and the analysis of the true system.',
                'A scorecard and comparison figures.',
                '**Share** (optional), or **train** again with what you learned.')
with main:
    reg = registry()
    runs = reg.runs()
    if not runs:
        st.info("No trained models yet. Train some on the **3 · Train** page "
                "(or run scripts\\train_paper1_full.bat).")
        st.stop()

    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append({
            "id": r["id"], "experiment": r["tag"].split(":")[0], "model": r["tag"].split(":")[-1], "kind": r["kind"],
            "system": r["system"], "weights": r["n_params"], "seed": r["seed"],
            "val 1-step": m.get("val_1step", m.get("best_val")), "val 10-step": m.get("val_10step"),
            "train s": round(r["train_seconds"], 1), "device": r["device"],
            "replicates": {True: "yes", False: "no"}.get(m.get("phase3_replicates"), "not analysed"),
            "Hopf err": m.get("phase3_hopf_err"), "GH err": m.get("phase3_gh_err"),
        })
    df = pd.DataFrame(rows)
    # newest experiment first (by its latest run), so the models just trained are preselected
    order = df.groupby("experiment")["id"].max().sort_values(ascending=False).index.tolist()
    exps = order + ["(all)"]
    exp = st.selectbox("Experiment", exps, index=0)
    view = df if exp == "(all)" else df[df["experiment"] == exp]
    st.dataframe(view, hide_index=True, width="stretch")

    st.subheader("Learning curves")
    ids = st.multiselect("Runs", view["id"].tolist(), default=view["id"].tolist()[:6])
    if ids:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for rid in ids:
            h = reg.history(rid)
            if len(h.get("val", [])) > 1:
                ax.semilogy(h["epoch"], h["val"], label=f"{rid}: {view.set_index('id').loc[rid, 'model']}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation MSE (normalised)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Analyse models against the true system")
    st.write("Runs the full bifurcation analysis on each selected model and scores it against the truth. "
             "Choose models trained on the same system and parameters.")
    to_analyse = st.multiselect("Models to analyse", view["id"].tolist(), default=view["id"].tolist(), key="an_ids")
    c1, c2, c3 = st.columns(3)
    quick = c1.checkbox("Quick (fewer slices)", value=True)
    lpc = c2.checkbox("Fold-of-cycles curves (2D systems)", value=True)
    prob = c3.checkbox("Probability charts", value=False, help="Iterates every model from many starting points; "
                                                                "fast on a GPU.")
    if st.button("Start analysis", type="primary", disabled=not to_analyse):
        systems = {reg.system_for_run(i).name for i in to_analyse}
        if len(systems) > 1:
            st.error(f"The selected models come from different systems: {sorted(systems)}")
        else:
            job = start_job("analyse", {"run_ids": [int(i) for i in to_analyse], "quick": quick, "lpc": lpc,
                                        "prob": prob})
            st.success(f"Started: {job.name}")
    jobs_panel("analyse", limit=2)

    st.subheader("Scorecards")
    done = [(j, stt) for j, stt in list_jobs("analyse") if stt.get("state") == "done"]
    if not done:
        st.caption("Finished analyses appear here.")
    else:
        pick = st.selectbox("Analysis", [j.name for j, _ in done])
        job = JOBS_DIR / pick
        txt = (job / "scorecard.txt").read_text() if (job / "scorecard.txt").exists() else ""
        data = json.loads((job / "scorecard.json").read_text()) if (job / "scorecard.json").exists() else {}
        if data.get("models"):
            mrows = []
            for name, r in data["models"].items():
                m = r["metrics"]
                mrows.append({"model": name, **{k: v for k, v in m.items() if isinstance(v, (int, float)) and k != "replicates"},
                              "replicates": "yes" if m.get("replicates") else "no",
                              "fails": "; ".join(m.get("fails", []))})
            st.dataframe(pd.DataFrame(mrows), hide_index=True, width="stretch")
        elif txt:
            st.code(txt, language=None)
        if (job / "comparison.png").exists():
            st.image(str(job / "comparison.png"), width="stretch")
        with st.expander("What the metrics mean"):
            st.markdown(
                "- **hopf_err**: mean error of the Hopf (or, for maps, Neimark-Sacker) curve along the horizontal parameter\n"
                "- **hopf_found / hopf_extra**: true Hopf points reproduced / extra ones\n"
                "- **type_agree**: Hopf points with the right criticality (super/subcritical)\n"
                "- **gh_err**: distance between Bautin points, in units of the parameter ranges (inf: model has none)\n"
                "- **lpc_err / lpc_found**: fold-of-cycles curve error and coverage\n"
                "- **stability_agree**: grid points where the equilibrium's stability matches\n"
                "- **extra_fixed**: fixed points the model has beyond the true ones (spurious)\n"
                "- **prob_mae**: difference of convergence-probability charts\n\n"
                "Pass thresholds: " + ", ".join(f"`{k}` {'≤' if k.endswith(('err', 'err_rel')) or k == 'extra_fixed' else '≥'} {v}"
                                                for k, v in THRESHOLDS.items()))
        c1, c2, c3 = st.columns(3)
        c1.download_button("Everything (zip)", lambda: zip_folder(job), f"{pick}.zip", "application/zip",
                           on_click="ignore", type="primary", key="an_zip",
                           help="Comparison figure (PNG and PDF), scorecard (JSON, CSV, text), settings and log")
        if (job / "comparison.pdf").exists():
            c2.download_button("Comparison figure PDF", (job / "comparison.pdf").read_bytes(), f"{pick}_comparison.pdf",
                               "application/pdf", on_click="ignore", key="an_pdf")
        elif (job / "comparison.png").exists():
            c2.download_button("Comparison figure PNG", (job / "comparison.png").read_bytes(), f"{pick}_comparison.png",
                               "image/png", on_click="ignore", key="an_png")
        c3.download_button("Scorecard (JSON)", json.dumps(data, indent=1), f"{pick}.json", on_click="ignore",
                           key="an_json")
        model_ids = data.get("run_ids") or [int(k.split(":")[0]) for k in data.get("models", {}) if k.split(":")[0].isdigit()]
        known = {r["id"] for r in runs}
        model_ids = [i for i in model_ids if i in known]
        if model_ids:
            st.download_button(f"Download the {len(model_ids)} analysed models (zip)",
                               lambda: models_bundle(reg, model_ids), f"{pick}_models.zip", "application/zip",
                               on_click="ignore", key="an_models")
