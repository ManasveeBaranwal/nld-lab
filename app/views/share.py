"""Page 7: optionally share results with the NLD-Lab maintainer, by email, for the community dataset."""
import json

import pandas as pd
import streamlit as st

from common import frame, JOBS_DIR, RUNS, registry
from nldlab.share import (CONSENT_ITEMS, LICENSES, Contributor, Selection, config, list_receipts,
                          new_contribution_id, plan_contribution, policy_text, show_in_file_manager, valid_orcid,
                          write_contribution)
from nldlab.systems.library import LIBRARY

OUT = RUNS / "contributions"
cfg = config()
reg = registry()

main, s = frame('share', 'Contribute your results to the community dataset',
                'Nothing is sent automatically. Choose experiments, look at every file, then send the zip from your own email to the maintainer.',
                'Trained models, ideally with their scorecards.',
                'A zip file, an email draft and a private withdrawal key.',
                'Attach the zip and send it. Papers cite the community dataset.')
with main:
    if not cfg["maintainer_email"]:
        st.warning("The maintainer's email address is not set (nldlab/share_config.json), so the email draft has no "
                   "recipient. You can still prepare a contribution.")
    with st.expander("Data sharing policy: what is shared, how it is used, credit, license, withdrawal"):
        st.markdown(policy_text(cfg))

    runs = reg.runs()
    if not runs:
        st.info("Nothing to share yet: train some models first.")
        st.stop()

    # ------------------------------------------------------------------ 1. what
    st.subheader("1 · What to share")
    exps = {}
    for r in runs:
        exp = r["tag"].rpartition(":")[0] or r["tag"]
        e = exps.setdefault(exp, {"experiment": exp, "system": r["system"], "models": [], "analysed": 0,
                                  "created": r["created"], "ids": []})
        e["models"].append(r["kind"])
        e["ids"].append(r["id"])
        e["analysed"] += "phase3_replicates" in r["metrics"]
    order = sorted(exps.values(), key=lambda e: e["created"], reverse=True)
    st.dataframe(pd.DataFrame([{**{k: v for k, v in e.items() if k != "ids"}, "models": ", ".join(e["models"])}
                               for e in order]), hide_index=True, width="stretch",
                 column_config={"analysed": st.column_config.NumberColumn("models analysed")})
    chosen = st.multiselect("Experiments to share", [e["experiment"] for e in order], key="share_exps",
                            placeholder="Choose one or more experiments")
    run_ids = [i for e in chosen for i in exps[e]["ids"]]
    if chosen:
        labels = {r["id"]: f"{r['id']} · {r['tag']}" for r in runs if r["id"] in run_ids}
        with st.expander(f"{len(run_ids)} models selected; leave some out"):
            run_ids = st.multiselect("Models", list(labels), default=list(labels), format_func=labels.get,
                                     key="share_models")

    systems = sorted({r["system"] for r in runs if r["id"] in run_ids})
    private = set()
    if systems:
        st.markdown("**Systems**")
        for s in systems:
            bench = s in LIBRARY
            if st.checkbox(f"Keep **{s}** private" + (" (a published benchmark)" if bench else ""), value=False,
                           key=f"private_{s}",
                           help="Shares only its structure (dimension, degree, symmetry...) and the models' scores: "
                                "no equations, names, model files, figures, true bifurcations or data."):
                private.add(s)
    c = st.columns(5)
    sel = Selection(run_ids=run_ids, private_systems=private,
                    include_models=c[0].checkbox("Model files", True), include_curves=c[1].checkbox("Learning curves", True),
                    include_figures=c[2].checkbox("Figures", True), include_datasets=c[3].checkbox("Training data", False,
                    help="Usually not needed: it can be regenerated from the settings and seed that are always included."),
                    include_environment=c[4].checkbox("Software and GPU versions", True))

    # ------------------------------------------------------------------ 2. credit
    st.subheader("2 · Credit and license")
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Your name (leave empty to stay anonymous)")
    aff = c2.text_input("Affiliation (optional)", disabled=not name.strip())
    orcid = c3.text_input("ORCID (optional)", placeholder="0000-0000-0000-0000", disabled=not name.strip())
    note = st.text_area("Anything useful about these experiments (optional)", height=70,
                        placeholder="for example: where the system comes from, what you were testing")
    lic = st.radio("License", list(LICENSES), format_func=lambda k: f"{k}: {LICENSES[k]}", horizontal=False)
    st.caption(f"Credit is given through the dataset: papers cite the {cfg['dataset_name']}, and named contributors "
               "are listed in its contributor list. Because you send the email yourself, your email address is known "
               "to the maintainer; it is not published.")
    if not valid_orcid(orcid):
        st.error("An ORCID looks like 0000-0002-1825-0097.")

    # ------------------------------------------------------------------ 3. preview
    st.subheader("3 · Preview: exactly what will be in the file")
    plan = None
    if not run_ids:
        st.caption("Tick the experiments to share in step 1.")
    else:
        draft = st.session_state.setdefault("share_draft_id", new_contribution_id())
        with st.spinner("Assembling the files..."):
            plan = plan_contribution(reg, JOBS_DIR, sel, Contributor(name, aff, orcid, note), contribution_id=draft)
        s = plan.summary
        m = st.columns(5)
        m[0].metric("Trained models", s["runs"])
        m[1].metric("Systems", s["systems"], f"{s['private_systems']} private" if s["private_systems"] else None,
                    delta_color="off")
        m[2].metric("Analyses", s["analyses"])
        m[3].metric("Files", len(plan.files))
        m[4].metric("Size", f"{plan.total_bytes / 1e6:.2f} MB")
        for w in plan.warnings:
            st.warning(w)
        st.dataframe(pd.DataFrame([{"file": f.path, "kB": round(f.size / 1e3, 1), "what": f.description}
                                   for f in plan.files]), hide_index=True, width="stretch")
        look = st.selectbox("Look inside a file", [f.path for f in plan.files if f.path.endswith((".json", ".png"))])
        if look:
            f = plan.file(look)
            if look.endswith(".png"):
                st.image(f.content(), width=500)
            else:
                st.json(json.loads(f.content()), expanded=1)
        st.caption("The file also contains manifest.json (your consent, license, credit and a checksum of every file) "
                   "and a short README.")

    # ------------------------------------------------------------------ 4. consent
    st.subheader("4 · Consent")
    agreed = [item for i, item in enumerate(CONSENT_ITEMS) if st.checkbox(item, key=f"consent_{i}")]
    ready = plan is not None and len(agreed) == len(CONSENT_ITEMS) and valid_orcid(orcid)
    if st.button("Prepare contribution", type="primary", disabled=not ready):
        rec = write_contribution(plan, OUT, lic, agreed)
        st.session_state["share_last"] = rec.contribution_id
        st.session_state.pop("share_draft_id", None)
        st.rerun()


    def instructions(rec, fresh: bool) -> None:
        if fresh:
            st.success(f"Contribution **{rec.contribution_id}** is ready ({rec.zip_path.stat().st_size / 1e6:.2f} MB). "
                       "Nothing has been sent. To send it:")
        c = st.columns(3)
        if rec.email_to:
            c[0].link_button("1 · Open the email draft", rec.mailto(), type="primary", width="stretch")
        if c[1].button("2 · Show the file to attach", key=f"show_{rec.contribution_id}", width="stretch"):
            show_in_file_manager(rec.zip_path)
        c[2].download_button("Download the file", rec.zip_path.read_bytes(), rec.zip_path.name, "application/zip",
                             on_click="ignore", key=f"dl_{rec.contribution_id}", width="stretch")
        st.caption(f"3 · Attach {rec.zip_path.name} to the email and send it. The file is also in {rec.folder}.")
        with st.expander("Email text (for web mail)"):
            st.code(f"To: {rec.email_to or '(maintainer email not set)'}\nSubject: {rec.subject}\n\n{rec.body}",
                    language=None)
        st.info(f"Your withdrawal key: `{rec.withdrawal_key}`. It is saved on this computer (below, under Your "
                "contributions). To withdraw later, send the withdrawal email prepared there.")


    last = st.session_state.get("share_last")
    receipts = list_receipts(OUT)
    if last:
        rec = next((r for r in receipts if r.contribution_id == last), None)
        if rec:
            instructions(rec, fresh=True)

    # ------------------------------------------------------------------ past contributions
    if receipts:
        st.subheader("Your contributions")
        for rec in receipts:
            man = rec.manifest
            who = man["contributor"].get("name", "anonymous")
            s = man["contents"]
            with st.expander(f"{rec.contribution_id} · {man['created'][:10]} · {s['runs']} models, {s['systems']} "
                             f"system(s) · {man['license']} · {who}"):
                if rec.contribution_id != last:
                    instructions(rec, fresh=False)
                if rec.email_to:
                    st.link_button("Prepare withdrawal email", rec.withdrawal_mailto())
                subj, body = rec.withdrawal_email()
                st.caption("Withdrawal email text:")
                st.code(f"To: {rec.email_to}\nSubject: {subj}\n\n{body}", language=None)
