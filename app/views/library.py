"""Page 5: datasets and models stored on this computer, with downloads."""
import pandas as pd
import streamlit as st

from common import frame, RUNS, registry
from nldlab.export import dataset_bundle, dataset_csv, model_bundle, models_bundle

main, s = frame('library', 'Everything stored on this computer',
                'Systems, datasets, trained models and analyses, with downloads. Nothing here leaves the computer unless you share it.',
                'Nothing: it fills up as you work.',
                'Downloads: figures, tables, datasets and models with their settings.',
                'Open any item in its step.')
with main:
    st.caption(f"Everything is stored locally in {RUNS}")
    reg = registry()


    def sindy_equations(run):
        if run["kind"] != "sindy":
            return None
        model = reg.load_model(run["id"])
        return [f"d{n}/dt = {e}" for n, e in zip(model.state_names, model.equations())]


    # ------------------------------------------------------------------ datasets
    st.subheader("Datasets")
    datasets = reg.datasets()
    if not datasets:
        st.caption("No datasets yet.")
    else:
        rows = [{"id": d["id"], "created": d["created"], "system": d["system"], "chunks": d["n_chunks"],
                 "steps per chunk": d["chunk_len"], "dt": d["dt"],
                 "sampling": (d["sampling"] or {}).get("kind") if isinstance(d["sampling"], dict) else d["sampling"],
                 "varied": ", ".join(d["vary"] or []) if isinstance(d["vary"], list) else d["vary"]} for d in datasets]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        dpick = st.selectbox("Dataset to download", [f"{d['id']} · {d['system']} · {d['n_chunks']:,} chunks, dt {d['dt']}"
                                                      for d in datasets])
        d = datasets[[f"{x['id']} · {x['system']} · {x['n_chunks']:,} chunks, dt {x['dt']}"
                      for x in datasets].index(dpick)]
        path = reg.resolve(d["path"])
        rows_csv = d["n_chunks"] * (d["chunk_len"] + 1)
        c1, c2 = st.columns(2)
        c1.download_button("Dataset (.npz + metadata, zip)", lambda: dataset_bundle(path, reg.load_dataset(d["id"])),
                           f"dataset{d['id']:05d}_{d['system']}.zip", "application/zip", on_click="ignore",
                           type="primary", key="ds_zip")
        if rows_csv <= 3_000_000:
            c2.download_button(f"Dataset as CSV ({rows_csv:,} rows)", lambda: dataset_csv(reg.load_dataset(d["id"])),
                               f"dataset{d['id']:05d}_{d['system']}.csv", "text/csv", on_click="ignore", key="ds_csv")
        else:
            c2.caption(f"{rows_csv:,} rows is too large for CSV; use the .npz bundle (numpy.load reads it).")
        st.caption("Columns of the CSV: chunk, step, t, varied parameters, states. Each chunk is one short trajectory.")

    # ------------------------------------------------------------------ models
    st.subheader("Models")
    runs = reg.runs()
    if not runs:
        st.caption("No models yet.")
        st.stop()
    labels = {f"{r['id']} · {r['tag']} · {r['kind']}": r for r in reversed(runs)}
    pick = st.selectbox("Model", list(labels))
    r = labels[pick]
    c1, c2 = st.columns(2)
    c1.markdown("**Architecture**")
    c1.json(r["hparams"])
    c2.markdown("**Training settings**")
    c2.json(r["train_config"])
    st.markdown("**Metrics**")
    st.json(r["metrics"], expanded=False)
    eqs = sindy_equations(r)
    if eqs:
        st.markdown("**Discovered equations**")
        st.code("\n".join(eqs), language=None)
    st.download_button("Download this model (model, learning curves, settings, README; zip)",
                       lambda: model_bundle(reg, r["id"], eqs), f"run{r['id']:05d}_{r['kind']}.zip", "application/zip",
                       on_click="ignore", type="primary", key="model_zip")
    st.caption(f"Model file: {reg.resolve(r['model_path'])}")

    st.markdown("**Download several models**")
    many = st.multiselect("Models", list(labels), key="many_models")
    if many:
        ids = [labels[m]["id"] for m in many]
        st.download_button(f"Download {len(ids)} models (zip)",
                           lambda: models_bundle(reg, ids, {i: sindy_equations(reg.run(i)) for i in ids}),
                           "nldlab_models.zip", "application/zip", on_click="ignore", key="models_zip")
