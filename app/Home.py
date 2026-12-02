"""NLD-Lab interface. Start with:  streamlit run app/Home.py"""
import streamlit as st

st.set_page_config(page_title="NLD-Lab", page_icon=":material/ssid_chart:", layout="wide")

from common import (JOBS_DIR, RUNS, STEPS, current_system, known_systems, registry,  # noqa: E402
                    set_system)
from nldlab.plotting import apply_style  # noqa: E402

apply_style()
st.html("""<style>
.block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1600px}
[data-testid="stCaptionContainer"] p {letter-spacing: 0.02em}
h2 {font-weight: 600 !important}
[data-testid="stSidebarNav"] {display: none}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {font-size: 0.86rem; margin-bottom: 0}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {margin-bottom: 0.1rem}
</style>""")

pages = {key: st.Page(path, title=name, default=(key == "system"), url_path=key)
         for key, (path, name, _) in STEPS.items()}
nav = st.navigation(list(pages.values()), position="top")


def step_status(s) -> dict:
    import summaries
    reg = registry()
    _, state = summaries.analysis(RUNS, s)
    runs = summaries.runs_of(reg, s)
    cards = summaries.scorecards_of(reg, JOBS_DIR, s)
    return {
        "analyse": (state == "current", {"none": "not run", "current": "done", "outdated": "out of date"}[state]),
        "train": (bool(runs), f"{len(runs)} model{'s' if len(runs) != 1 else ''}"),
        "compare": (bool(cards), f"{len(cards)} scorecard{'s' if len(cards) != 1 else ''}"),
    }


# ---------------------------------------------------------------- left: the project and its system (like Colab's files)
with st.sidebar:
    try:
        s = current_system()
    except Exception as exc:  # noqa: BLE001
        st.error(f"The current system is not valid: {exc}")
        s = None

    known = known_systems()
    names = list(known)
    if s is not None and s.name not in names:
        names.insert(0, s.name)
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Project", names, index=names.index(s.name) if s is not None and s.name in names else 0,
                        key=f"project_switch_{s.name if s else ''}")
    if s is not None and pick != s.name and pick in known:
        set_system(known[pick])
        st.rerun()
    if c2.button("", key="new_system", icon=":material/add:", help="Write a new system"):
        st.session_state["system_source"] = "Write a new system"
        st.switch_page(pages["system"])

    if s is not None:
        import look_view
        st.caption("EQUATIONS")
        st.code("\n".join(e.replace("**", "^") for e in s.equations_text()), language=None, wrap_lines=True)
        st.caption("PARAMETERS")
        rows = [{"": p, "value": f"{v:g}", "range": (f"{s.param_ranges[p][0]:g} … {s.param_ranges[p][1]:g}"
                                                     if p in s.param_ranges else "fixed")} for p, v in s.params.items()]
        st.dataframe(rows, hide_index=True, width="stretch")
        if s.region:
            st.caption("STATES · " + " · ".join(f"{k} {a:g} … {b:g}" for k, (a, b) in s.region.items()))
        look, state = look_view.look_for(s, start=True)
        st.caption("FIRST LOOK")
        if look is not None and not look.get("error"):
            st.markdown("\n".join(f"- {t}" for t in look_view.compact_facts(look)[:8]))
            if (look.get("plane") or {}).get("map"):
                import matplotlib.pyplot as plt
                fig = look_view.plane_figure(look, ranges=s.param_ranges, values=s.params, small=True)
                st.pyplot(fig, width="stretch")
                plt.close(fig)
        elif state == "running":
            look_view.poll(s)
        else:
            st.caption(state if look is None else look.get("error"))
        st.caption("PROGRESS")
        for key, (done, text) in step_status(s).items():
            st.markdown(f"{':material/check_circle:' if done else ':material/radio_button_unchecked:'} "
                        f"{STEPS[key][1]} · {text}")
    st.divider()
    st.toggle("Assistant panel", value=st.session_state.get("show_assistant", True), key="show_assistant")
    st.caption("Day or night: menu ⋮ (top right) › Settings › theme.")
    try:
        import torch
        dev = f"GPU · {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU only (no CUDA GPU)"
    except ImportError:
        dev = "PyTorch not installed: training unavailable"
    st.caption(dev)

nav.run()
