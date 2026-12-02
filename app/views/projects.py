"""Projects: one place per system with everything computed for it; export and import as a zip."""
import pandas as pd
import streamlit as st

import json

from common import RUNS, STEPS, _system_from_json, frame, known_systems, registry, set_system, start_job
from nldlab.project import Project
from nldlab.project_io import (ProjectImportError, contents, delete_project, export_project, import_project,
                               read_manifest)

main, s = frame('projects', 'Projects',
                'Each system is a project: its definition, the full analysis, the trained models and their datasets, '
                'the scorecards and the assistant conversation, kept together. Export a project as one zip to back it '
                'up, move it to another computer or send it to a colleague, and import such a zip here.',
                'Nothing: every system you define or train on becomes a project automatically.',
                'A project zip with everything about a system (figures, tables, models, data, scorecards, chat).',
                'Open a project to continue where you left off.')

STATUS = {"current": "done", "outdated": "out of date", "none": "not run"}


@st.cache_data(show_spinner=False, ttl=10)
def _rows(names: tuple) -> list[dict]:
    reg = registry()
    out = []
    for n in names:
        c = contents(RUNS, reg, n)
        out.append({"project": n, "analysis": STATUS[c["analysis"]], "models": len(c["runs"]),
                    "datasets": len(c["datasets"]), "scorecards": len(c["scorecards"]), "chat": c["chat"],
                    "updated": c["updated"],
                    "from": f"imported ({c['imported'].get('original_name')})" if c["imported"] else "this computer"})
    return out


with main:
    reg = registry()
    # every known system gets a project folder, so the list is complete
    known = known_systems()
    for name, spec in known.items():
        if not (RUNS / "projects" / name / "system.json").exists():
            try:
                Project(RUNS, name).save_system(_system_from_json(json.dumps(spec, sort_keys=True)))
            except Exception:  # noqa: BLE001
                pass

    st.subheader("Your projects")
    rows = _rows(tuple(sorted(known)))
    if not rows:
        st.info("No projects yet. Define a system on the System page, or import a project below.")
    else:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        names = [r["project"] for r in rows]
        pick = st.selectbox("Project", names, index=names.index(s.name) if s.name in names else 0, key="proj_pick")
        c = contents(RUNS, reg, pick)
        with st.container(border=True):
            sysd = c["system"]
            if sysd is not None:
                st.markdown(f"**{pick}** · " + " · ".join(f"`{e}`" for e in sysd.equations_text()))
                st.caption("Values: " + ", ".join(f"{k} = {v:g}" for k, v in sysd.params.items())
                           + (" · ranges: " + ", ".join(f"{k} ∈ [{a:g}, {b:g}]" for k, (a, b) in sysd.param_ranges.items())
                              if sysd.param_ranges else ""))
            st.markdown(
                f"- **Analysis**: {STATUS[c['analysis']]}"
                + (" (imported projects are analysed again here; nothing computed elsewhere is unpickled)"
                   if c["imported"] and c["analysis"] == "none" else "") + "\n"
                f"- **Models**: {len(c['runs'])}"
                + (" (" + ", ".join(f"{r['id']} {r['kind']}" for r in c["runs"][:8])
                   + (", ..." if len(c["runs"]) > 8 else "") + ")" if c["runs"] else "") + "\n"
                f"- **Datasets**: {len(c['datasets'])} · **Scorecards**: {len(c['scorecards'])} · "
                f"**Assistant messages**: {c['chat']}")
            b1, b2, b3 = st.columns(3)
            if b1.button("Open this project", type="primary", key="proj_open", width="stretch",
                         disabled=sysd is None):
                set_system(known.get(pick, sysd.to_dict()))
                st.switch_page(STEPS["analyse"][0] if c["analysis"] != "none" else STEPS["system"][0])
            if c["analysis"] != "current" and sysd is not None:
                if b2.button("Analyse everything" if c["analysis"] == "none" else "Analyse again", key="proj_analyse",
                             width="stretch"):
                    set_system(known.get(pick, sysd.to_dict()))
                    start_job("system_analysis", {"system": sysd.to_dict()}, label=pick)
                    st.toast(f"Analysis of {pick} started in the background.")

        st.markdown("**Export**")
        e1, e2, e3 = st.columns(3)
        with_data = e1.checkbox("Include training data", value=True, key="proj_data",
                                help="Datasets can be large. Without them the models, scorecards and analysis still go in.")
        with_figs = e2.checkbox("Include figures (PNG + PDF)", value=True, key="proj_figs")
        with_chat = e3.checkbox("Include the assistant conversation", value=True, key="proj_chat")
        size = 0
        for did in c["datasets"] if with_data else []:
            try:
                size += reg.resolve(reg.dataset_info(did)["path"]).with_suffix(".npz").stat().st_size
            except (OSError, KeyError):
                pass
        st.download_button(
            f"Export {pick} (zip{f', about {size / 1e6:.0f} MB of data' if size > 5e6 else ''})",
            lambda: export_project(RUNS, reg, pick, include_data=with_data, figures=with_figs, include_chat=with_chat),
            f"nldlab_project_{pick}.zip", "application/zip", on_click="ignore", type="primary", key="proj_export",
            disabled=sysd is None)
        st.caption("The zip holds plain files only (JSON, CSV, PNG/PDF, model tensors, numpy arrays) with a README. "
                   "Exporting does not send anything anywhere; sharing with the author stays on the Share page.")

        with st.expander("Delete this project"):
            st.warning(f"Deletes the definition, analysis and conversation of **{pick}** from this computer. "
                       "This cannot be undone; export it first if you may need it.")
            also = st.checkbox("Also delete its models and scorecards", key="proj_del_models")
            sure = st.text_input(f"Type {pick} to confirm", key="proj_del_confirm")
            if st.button("Delete", key="proj_delete", disabled=sure != pick):
                delete_project(RUNS, reg, pick, models=also)
                _rows.clear()
                if pick == s.name:
                    set_system("vdp_bautin")
                st.rerun()

    st.subheader("Import a project")
    up = st.file_uploader("Project zip exported from NLD-Lab", type=["zip"], key="proj_upload")
    if up is not None:
        data = up.getvalue()
        try:
            info = read_manifest(data)
        except (ProjectImportError, ValueError, KeyError) as exc:
            st.error(f"This zip cannot be imported: {exc}")
        else:
            man, sysd = info["manifest"], info["system"]
            with st.container(border=True):
                st.markdown(f"**{man.get('name')}** · exported {man.get('created', '?')} · "
                            + " · ".join(f"`{e}`" for e in sysd.equations_text()))
                st.caption(f"{len(man.get('models', []))} model(s), {len(man.get('datasets', []))} dataset(s), "
                           f"{len(man.get('scorecards', []))} scorecard(s), {man.get('chat', 0)} assistant message(s)"
                           + (", analysis summary" if man.get("analysis") else ""))
                summ = info.get("summary") or {}
                if summ.get("critical"):
                    st.caption("From its analysis: " + "; ".join(summ["critical"][:4]))
                st.caption("Models are checked by loading them as plain tensors; anything else in a model file is "
                           "refused. The analysis is recomputed on this computer.")
                analyse_now = st.checkbox("Analyse it here right after importing", value=True, key="proj_imp_an")
                if st.button("Import", type="primary", key="proj_import"):
                    with st.spinner("Importing..."):
                        out = import_project(RUNS, reg, data)
                    _rows.clear()
                    set_system(out["system"].to_dict())
                    if analyse_now:
                        start_job("system_analysis", {"system": out["system"].to_dict()}, label=out["name"])
                    st.success(f"Imported as **{out['name']}**: {len(out['models'])} model(s), "
                               f"{len(out['datasets'])} dataset(s), {len(out['scorecards'])} scorecard(s), "
                               f"{out['chat']} message(s)." + (" The analysis is running." if analyse_now else ""))
                    for msg in out["skipped"]:
                        st.warning(f"Skipped {msg}")
