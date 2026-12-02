"""Page 6: a language-model assistant that reads NLD-Lab's results and proposes experiments."""
import json
import time

import streamlit as st

from common import (JOBS_DIR, RUNS, current_system, list_jobs, registry, save_system, set_system, spec_json,
                    start_job, system_header)
from nldlab.assistant import (QUICK_PROMPTS, LLMError, build_context, full_system_prompt, make_backend,
                              parse_actions, strip_actions, train_config, validate)
from nldlab.assistant.llm import CLAUDE_MODELS, DEFAULTS, model_fit, ollama_model_info, rank_ollama_models

SETTINGS = RUNS / "assistant_settings.json"
BACKENDS = {"ollama": "Ollama (local, free)", "claude": "Claude API", "openai": "OpenAI-compatible server (LM Studio...)"}

st.title("Assistant")
s = system_header()
reg = registry()


# ------------------------------------------------------------------ settings
def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, json.JSONDecodeError):
        return {"backend": "ollama", **DEFAULTS["ollama"]}


if "assistant_settings" not in st.session_state:
    st.session_state["assistant_settings"] = load_settings()
cfg = st.session_state["assistant_settings"]

with st.expander("Assistant settings", expanded=not SETTINGS.exists()):
    kind = st.radio("Language model", list(BACKENDS), format_func=BACKENDS.get, horizontal=True,
                    index=list(BACKENDS).index(cfg.get("backend", "ollama")))
    url = st.text_input("Address", cfg.get("url") if cfg.get("backend") == kind and cfg.get("url")
                        else DEFAULTS[kind]["url"])
    if kind == "ollama":
        try:
            infos = rank_ollama_models(ollama_model_info(url))
        except LLMError as exc:
            infos = []
            st.warning(str(exc))
        fit_text = {"gpu": "fits in GPU memory", "ram": "runs on GPU + RAM", "too_big": "too large for this computer"}
        by_name = {m["name"]: m for m in infos}
        options = list(by_name) or [DEFAULTS["ollama"]["model"]]
        cur = cfg.get("model") if cfg.get("model") in options else options[0]
        model = st.selectbox(
            "Model", options, index=options.index(cur),
            format_func=lambda n: (f"{n}  ·  {by_name[n]['size'] / 1e9:.1f} GB  ·  {fit_text[model_fit(by_name[n])]}"
                                   if n in by_name else n))
        if model in by_name and model_fit(by_name[model]) == "too_big":
            st.error(f"{model} needs about {by_name[model]['size'] / 1e9:.0f} GB, more than this computer's memory. "
                     "It would run from disk, extremely slowly. Choose a smaller model.")
        if not infos:
            st.caption("No chat models found. If your models are stored elsewhere (for example E:\\Ollama\\models), "
                       "set that folder in the Ollama app's settings (Model location) or the OLLAMA_MODELS "
                       "environment variable, then restart Ollama.")
        st.caption("Embedding-only models are hidden. Mixture-of-experts models (such as qwen3.5:35b) run well "
                   "from RAM because only a small part is used per word.")
    elif kind == "claude":
        cur = cfg.get("model") if cfg.get("model") in CLAUDE_MODELS else CLAUDE_MODELS[0]
        model = st.selectbox("Model", CLAUDE_MODELS, index=CLAUDE_MODELS.index(cur))
    else:
        model = st.text_input("Model name (as the server lists it)", cfg.get("model") or DEFAULTS["openai"]["model"])
    key = ""
    if kind in ("claude", "openai"):
        key = st.text_input("API key (kept only for this browser session, never saved)", type="password",
                            value=st.session_state.get("assistant_key", ""),
                            help="For Claude you can instead set the ANTHROPIC_API_KEY environment variable "
                                 "before starting the app.")
        st.session_state["assistant_key"] = key
    temperature = st.slider("Temperature (lower = more careful)", 0.0, 1.0, float(cfg.get("temperature", 0.2)), 0.05)
    new = {"backend": kind, "url": url, "model": model, "temperature": temperature}
    c1, c2 = st.columns(2)
    if c1.button("Save settings"):
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(new, indent=1))
        st.session_state["assistant_settings"] = new
        st.success("Saved (without the API key).")
    if c2.button("Test connection"):
        try:
            with st.spinner("Asking the model..."):
                st.success(make_backend({**new, "api_key": key}).check())
        except LLMError as exc:
            st.error(str(exc))
    st.session_state["assistant_settings"] = new
    cfg = new

backend = make_backend({**cfg, "api_key": st.session_state.get("assistant_key")})
running = [j for j, stt in list_jobs() if stt.get("state") == "running"]
if cfg["backend"] == "ollama" and running:
    st.caption(f"⚠️ {len(running)} job(s) running: the local model shares the GPU with training, so answers may "
               "be slower and training a little slower too.")


# ------------------------------------------------------------------ facts
ranged = [p for p in s.params if p in s.param_ranges]
if not all(v in ranged for v in st.session_state.get("assistant_vary", [None])):
    st.session_state["assistant_vary"] = ranged[:2]
vary = st.session_state["assistant_vary"]


@st.cache_data(show_spinner=False, ttl=60)
def _facts(spec, vary_json, n_runs, latest_job, session_json):
    return build_context(current_system(), reg, JOBS_DIR, json.loads(vary_json), session_facts=json.loads(session_json))


latest = max((p.stat().st_mtime for p in JOBS_DIR.glob("*/status.json")), default=0) if JOBS_DIR.exists() else 0
session_facts = {k: v for k, v in st.session_state.get("facts", {}).items() if k.startswith(s.name + ":")}
with st.spinner("Collecting what NLD-Lab knows about this system..."):
    facts = _facts(spec_json(), json.dumps(vary), len(reg.runs()), latest, json.dumps(session_facts, sort_keys=True))
with st.expander(f"What the assistant is told ({len(facts):,} characters of computed facts)"):
    if ranged:
        st.multiselect("Parameters to plan training around", ranged, max_selections=2, key="assistant_vary")
    st.caption("Diagrams you compute on the Analysis page are added here automatically.")
    st.code(facts, language=None)

# ------------------------------------------------------------------ chat
chat_key = f"chat:{s.name}"
chat = st.session_state.setdefault(chat_key, [])


def action_card(i: int, j: int, proposal: dict) -> None:
    a, new_system = validate(proposal, s, reg)
    done_key = f"done_{chat_key}_{i}_{j}"
    title = {"train": "Proposed training run", "analyse": "Proposed analysis", "system": "Proposed system"}[a.kind]
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if a.kind == "train":
            d = proposal.get("data") or {}
            st.write(f"Varied: {', '.join(proposal.get('vary', []))} · {d.get('n_chunks', 100000):,} chunks of "
                     f"{d.get('chunk_len', 10)} steps, dt {d.get('dt', 0.01)}, {d.get('sampling', 'uniform')} sampling · "
                     f"seeds {proposal.get('seeds', [0])}")
            for m in proposal.get("models", []):
                st.caption(f"• {m.get('name') or m.get('kind')} ({m.get('kind')}): arch {json.dumps(m.get('arch') or {})}, "
                           f"train {json.dumps(m.get('train') or {})}")
        elif a.kind == "analyse":
            st.write(f"Models {proposal.get('run_ids')} · quick {proposal.get('quick', True)} · "
                     f"fold of cycles {proposal.get('lpc', True)} · probability charts {proposal.get('prob', False)}")
        elif new_system is not None:
            st.code("\n".join(new_system.equations_text()), language=None)
            st.caption("Parameters: " + ", ".join(f"{k} = {v:g}" for k, v in new_system.params.items())
                       + (" · ranges: " + ", ".join(f"{k} in {list(v)}" for k, v in new_system.param_ranges.items())
                          if new_system.param_ranges else ""))
        for e in a.errors:
            st.error(e)
        for n in a.notes:
            st.caption(f"ℹ️ {n}")
        with st.expander("JSON"):
            st.json(proposal)
        if st.session_state.get(done_key):
            st.success(st.session_state[done_key])
            return
        label = {"train": "Start this training", "analyse": "Start this analysis", "system": "Use this system"}[a.kind]
        if st.button(label, key=f"btn_{chat_key}_{i}_{j}", type="primary", disabled=not a.ok):
            if a.kind == "train":
                job = start_job("train", train_config(proposal, s), label=s.name)
                msg = f"Started {job.name}. Follow it on the Train page."
            elif a.kind == "analyse":
                job = start_job("analyse", {k: proposal[k] for k in ("run_ids", "quick", "lpc", "prob") if k in proposal})
                msg = f"Started {job.name}. The scorecard appears on the Results page."
            else:
                save_system(new_system)
                set_system(new_system.to_dict())
                msg = f"Now using {new_system.name} (saved). See it on the System page."
            st.session_state[done_key] = msg
            st.rerun()


def show(i: int, m: dict) -> None:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            st.markdown(strip_actions(m["content"]) or "_(proposal below)_")
            for j, p in enumerate(parse_actions(m["content"])):
                action_card(i, j, p)
        else:
            st.markdown(m["content"])


if not chat:
    st.info("Ask about this system, its trained models and scorecards, or choose a starting point below. "
            "The assistant can propose training runs, analyses and new systems; you start them.")
cols = st.columns(len(QUICK_PROMPTS))
quick = None
for c, (label, text) in zip(cols, QUICK_PROMPTS.items()):
    if c.button(label, key=f"quick_{label}", width="stretch"):
        quick = text
for i, m in enumerate(chat):
    show(i, m)

prompt = st.chat_input(f"Ask the assistant ({backend.label})") or quick
if prompt:
    chat.append({"role": "user", "content": prompt})
    show(len(chat) - 1, chat[-1])
    with st.chat_message("assistant"):
        try:
            t0 = time.time()
            text = st.write_stream(backend.chat(chat, system=full_system_prompt(facts)))
            if not isinstance(text, str):
                text = "".join(map(str, text))
            st.caption(f"{backend.label} · {time.time() - t0:.0f} s")
        except LLMError as exc:
            chat.pop()
            st.error(f"{exc}\n\nCheck the assistant settings above.")
            st.stop()
    chat.append({"role": "assistant", "content": text})
    st.rerun()

if chat:
    c1, c2 = st.columns(2)
    md = "\n\n".join(f"**{'You' if m['role'] == 'user' else 'Assistant'}:**\n\n{m['content']}" for m in chat)
    c1.download_button("Download this conversation (Markdown)", md, f"nldlab_assistant_{s.name}.md", "text/markdown",
                       on_click="ignore")
    if c2.button("Clear conversation"):
        st.session_state[chat_key] = []
        st.rerun()
