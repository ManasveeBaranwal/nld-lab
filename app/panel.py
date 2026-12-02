"""The assistant column shown on the right of every page."""
from __future__ import annotations

import json
import time

import streamlit as st

from nldlab.assistant import (LLMError, build_context, full_system_prompt, make_backend, parse_actions,
                              strip_actions, train_config, validate)
from nldlab.assistant.llm import CLAUDE_MODELS, DEFAULTS, model_fit, ollama_model_info, rank_ollama_models

BACKENDS = {"ollama": "Ollama (local)", "claude": "Claude API", "openai": "OpenAI-compatible server"}


def _settings_file():
    from common import RUNS
    return RUNS / "assistant_settings.json"


def settings() -> dict:
    if "assistant_settings" not in st.session_state:
        try:
            st.session_state["assistant_settings"] = json.loads(_settings_file().read_text())
        except (OSError, json.JSONDecodeError):
            cfg = {"backend": "ollama", **DEFAULTS["ollama"]}
            try:        # no saved choice: the best model installed in Ollama that fits this computer
                best = rank_ollama_models(ollama_model_info(cfg["url"]))
                if best:
                    cfg["model"] = best[0]["name"]
            except LLMError:
                pass
            st.session_state["assistant_settings"] = cfg
    return st.session_state["assistant_settings"]


def settings_editor() -> None:
    cfg = settings()
    kind = st.radio("Language model", list(BACKENDS), format_func=BACKENDS.get, key="as_kind",
                    index=list(BACKENDS).index(cfg.get("backend", "ollama")))
    url = st.text_input("Address", cfg.get("url") if cfg.get("backend") == kind and cfg.get("url")
                        else DEFAULTS[kind]["url"], key="as_url")
    if kind == "ollama":
        try:
            infos = rank_ollama_models(ollama_model_info(url))
        except LLMError as exc:
            infos = []
            st.warning(str(exc))
        by_name = {m["name"]: m for m in infos}
        options = list(by_name) or [DEFAULTS["ollama"]["model"]]
        cur = cfg.get("model") if cfg.get("model") in options else options[0]
        fit = {"gpu": "fits in GPU memory", "ram": "GPU + RAM", "too_big": "too large here"}
        model = st.selectbox("Model", options, index=options.index(cur), key="as_model",
                             format_func=lambda n: f"{n} · {by_name[n]['size'] / 1e9:.0f} GB · {fit[model_fit(by_name[n])]}"
                             if n in by_name else n)
    elif kind == "claude":
        cur = cfg.get("model") if cfg.get("model") in CLAUDE_MODELS else CLAUDE_MODELS[0]
        model = st.selectbox("Model", CLAUDE_MODELS, index=CLAUDE_MODELS.index(cur), key="as_model_c")
    else:
        model = st.text_input("Model name", cfg.get("model") or DEFAULTS["openai"]["model"], key="as_model_o")
    if kind in ("claude", "openai"):
        st.session_state["assistant_key"] = st.text_input(
            "API key (this session only, never saved)", type="password", key="as_key",
            value=st.session_state.get("assistant_key", ""))
    new = {**{k: v for k, v in cfg.items() if k not in ("api_key",)},        # keeps e.g. auto_look
           "backend": kind, "url": url, "model": model, "temperature": float(cfg.get("temperature", 0.2))}
    c1, c2 = st.columns(2)
    if c1.button("Save", key="as_save", width="stretch"):
        _settings_file().parent.mkdir(parents=True, exist_ok=True)
        _settings_file().write_text(json.dumps(new, indent=1))
        st.toast("Assistant settings saved")
    if c2.button("Test", key="as_test", width="stretch"):
        try:
            with st.spinner("Asking the model..."):
                st.success(make_backend({**new, "api_key": st.session_state.get("assistant_key")}).check())
        except LLMError as exc:
            st.error(str(exc))
    st.session_state["assistant_settings"] = new


def _card(label: str, body: str) -> None:
    with st.container(border=True):
        st.caption(label)
        st.markdown(body)


def _action_card(s, reg, key: str, proposal: dict) -> None:
    from common import save_system, set_system, start_job
    a, new_system = validate(proposal, s, reg)
    title = {"train": "Proposed training run", "analyse": "Proposed analysis", "system": "Proposed system"}[a.kind]
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if a.kind == "train":
            d = proposal.get("data") or {}
            st.caption(f"{', '.join(proposal.get('vary', []))} · {d.get('n_chunks', 100000):,} chunks · "
                       + ", ".join(m.get("name") or m.get("kind", "?") for m in proposal.get("models", [])))
        elif a.kind == "analyse":
            st.caption(f"Models {proposal.get('run_ids')}")
        elif new_system is not None:
            st.code("\n".join(new_system.equations_text()), language=None)
        for e in a.errors:
            st.error(e)
        for n in a.notes:
            st.caption(n)
        done = st.session_state.get(f"done_{key}")
        if done:
            st.success(done)
            return
        label = {"train": "Start this training", "analyse": "Start this analysis", "system": "Use this system"}[a.kind]
        if st.button(label, key=f"btn_{key}", type="primary", disabled=not a.ok, width="stretch"):
            if a.kind == "train":
                msg = f"Started {start_job('train', train_config(proposal, s), label=s.name).name}."
            elif a.kind == "analyse":
                msg = f"Started {start_job('analyse', {k: proposal[k] for k in ('run_ids', 'quick', 'lpc', 'prob') if k in proposal}).name}."
            else:
                save_system(new_system)
                set_system(new_system.to_dict())
                msg = f"Now using {new_system.name}."
            st.session_state[f"done_{key}"] = msg
            st.rerun()


@st.cache_data(show_spinner=False, ttl=120, max_entries=16)
def _facts(spec: str, n_runs: int, latest: float, extra: str):
    from common import JOBS_DIR, current_system, registry
    s = current_system()
    ranged = [p for p in s.params if p in s.param_ranges]
    return build_context(s, registry(), JOBS_DIR, ranged[:2]) + extra


def _look_card(s):
    """Computed facts from the first look (instant, no language model), and the model's one-time summary."""
    import look_view
    try:
        look, state = look_view.look_for(s, start=False)
    except Exception:  # noqa: BLE001
        return None
    if look is None or look.get("error"):
        return None
    with st.container(border=True):
        st.caption("FROM THE FIRST LOOK · COMPUTED")
        st.markdown("\n".join(f"- {t}" for t in look_view.training_facts(look, s)[:7]) or "Nothing to flag.")
        ai, ai_state = look_view.ai_for(s, look, start=True)
        if ai and ai.get("summary"):
            same = all(abs(float(ai.get("values", {}).get(p, v)) - v) < 1e-12 for p, v in s.params.items())
            st.caption(f"IN SHORT · {ai.get('model', 'AI')} · from the computed facts"
                       + ("" if same else " (written for earlier values)"))
            st.markdown(ai["summary"])
        elif ai_state == "running":
            st.caption("The assistant is writing a short explanation…")
    return look


def assistant_column(page: str, page_title: str, s, spec: str, summ) -> None:
    from common import JOBS_DIR, registry
    reg = registry()
    cfg = settings()
    st.markdown("**Assistant**")
    st.caption(f"{BACKENDS.get(cfg.get('backend'), '')} · {cfg.get('model', '')}")
    _card("ON THIS PAGE", summ.on_page)
    look = _look_card(s)
    if summ.must:
        _card("A MODEL MUST REPRODUCE" if page == "analyse" else "WORTH KNOWING", "\n".join(f"- {m}" for m in summ.must))
    if summ.next_text:
        with st.container(border=True):
            st.caption("SUGGESTED NEXT")
            st.markdown(summ.next_text)
            if summ.next_page:
                st.page_link(summ.next_page, label=summ.next_label, icon=":material/arrow_forward:")

    from common import RUNS
    from nldlab.project import Project
    proj = Project(RUNS, s.name)
    chat_key = f"chat:{s.name}"
    if chat_key not in st.session_state:                 # the conversation is saved with the project
        st.session_state[chat_key] = proj.load_chat()
    chat = st.session_state[chat_key]
    box = st.container(height=360 if chat else 120, border=True)
    with box:
        if not chat:
            st.caption("Ask about what you see here. The assistant reads this page's results; it can also propose "
                       "training runs, analyses and new systems for you to start.")
        for i, m in enumerate(chat):
            with st.chat_message(m["role"]):
                if m["role"] == "assistant":
                    st.markdown(strip_actions(m["content"]) or "_(proposal below)_")
                    for j, p in enumerate(parse_actions(m["content"])):
                        _action_card(s, reg, f"{chat_key}_{i}_{j}", p)
                else:
                    st.markdown(m["content"])
    b1, b2 = st.columns(2)
    explain = b1.button("Explain this page", key=f"explain_{page}", width="stretch")
    if b2.button("Clear chat", key=f"clear_{page}", width="stretch", disabled=not chat):
        st.session_state[chat_key] = []
        proj.save_chat([])
        st.rerun()
    prompt = st.chat_input("Ask about this page…", key=f"ask_{page}")
    if explain:
        prompt = (f"I am on the {page_title} page. Explain in a few sentences what it shows for this system and what "
                  "matters most, using only the facts.")
    if prompt:
        latest = max((p.stat().st_mtime for p in JOBS_DIR.glob("*/status.json")), default=0) if JOBS_DIR.exists() else 0
        extra = f"\n\n## CURRENT PAGE: {page_title}\n{summ.on_page}\n{summ.facts}"
        if look:
            import look_view
            extra += "\n\n## FIRST LOOK (computed; exact unless marked)\n" + look_view.summary_for_assistant(look)
        facts = _facts(spec, len(reg.runs()), latest, extra)
        chat.append({"role": "user", "content": prompt})
        backend = make_backend({**cfg, "api_key": st.session_state.get("assistant_key")})
        with box:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    t0 = time.time()
                    text = st.write_stream(backend.chat(chat, system=full_system_prompt(facts)))
                    text = text if isinstance(text, str) else "".join(map(str, text))
                    st.caption(f"{time.time() - t0:.0f} s")
                except LLMError as exc:
                    chat.pop()
                    st.error(f"{exc} (settings below)")
                    text = None
        if text is not None:
            chat.append({"role": "assistant", "content": text})
            proj.save_chat(chat)
            st.rerun()
    with st.expander("Assistant settings"):
        settings_editor()
        auto = st.toggle("Explain each new system automatically", value=settings().get("auto_look", True),
                         key="as_auto_look", help="When a first look is ready, the language model recognises the "
                         "model and writes a short explanation once, in the background.")
        if auto != settings().get("auto_look", True):
            settings()["auto_look"] = auto
            try:
                _settings_file().write_text(json.dumps({k: v for k, v in settings().items() if k != "api_key"}, indent=1))
            except OSError:
                pass
