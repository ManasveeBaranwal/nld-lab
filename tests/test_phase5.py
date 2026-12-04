"""Phase 5: the language-model assistant (backends, facts, proposals, page)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from nldlab import get_system
from nldlab.assistant import (LLMError, build_context, make_backend, parse_actions, strip_actions, train_config,
                              validate)
from nldlab.assistant.llm import Backend, _ThinkFilter

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- mock servers for the three protocols
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, json.dumps({"models": [{"name": "qwen3:8b"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path == "/api/chat":
            lines = [{"message": {"content": "<think>hidden</think>Hel"}}, {"message": {"content": "lo"}},
                     {"done": True}]
            self._send(200, b"".join(json.dumps(x).encode() + b"\n" for x in lines))
        elif self.path == "/v1/messages":
            if self.headers.get("x-api-key") != "k":
                return self._send(401, b'{"error": {"message": "invalid x-api-key"}}')
            ev = [{"type": "message_start"}, {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
                  {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}}, {"type": "message_stop"}]
            self._send(200, b"".join(f"event: x\ndata: {json.dumps(e)}\n\n".encode() for e in ev))
        elif self.path == "/v1/chat/completions":
            ev = [{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]}]
            self._send(200, b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in ev) + b"data: [DONE]\n\n")

    def _send(self, code, data):
        self.send_response(code)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    srv.seen = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_ollama_protocol(server):
    srv, url = server
    b = Backend("ollama", "qwen3:8b", url)
    assert b.complete([{"role": "user", "content": "hi"}], system="sys") == "Hello"
    path, _, body = srv.seen[-1]
    assert body["messages"][0] == {"role": "system", "content": "sys"} and body["stream"] is True
    assert "qwen3:8b" in b.check()
    with pytest.raises(LLMError, match="ollama pull"):
        Backend("ollama", "llama9", url).check()


def test_claude_protocol(server, monkeypatch):
    srv, url = server
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert Backend("claude", "claude-sonnet-5-5", url, api_key="k").complete(
        [{"role": "user", "content": "hi"}], system="sys") == "Hello"
    _, headers, body = srv.seen[-1]
    assert body["system"] == "sys" and headers["anthropic-version"] == "2023-06-01"
    with pytest.raises(LLMError, match="401"):
        Backend("claude", "m", url, api_key="wrong").complete([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError, match="API key"):
        Backend("claude", "m", url).complete([{"role": "user", "content": "hi"}])


def test_openai_protocol(server):
    _, url = server
    assert Backend("openai", "m", url + "/v1").complete([{"role": "user", "content": "hi"}]) == "Hello"


def test_unreachable():
    with pytest.raises(LLMError, match="Cannot reach|not running"):
        Backend("ollama", "m", "http://127.0.0.1:9").complete([{"role": "user", "content": "x"}])


def test_think_filter_split_tags():
    f = _ThinkFilter()
    text = "A <think>secret</think>B <thin"
    out = "".join(f.feed(text[i:i + 2]) for i in range(0, len(text), 2)) + f.flush()
    assert out == "A B <thin"


# ---------------------------------------------------------------- facts and proposals
def test_context_has_the_facts():
    s = get_system("vdp_bautin")
    ctx = build_context(s, session_facts={"diagram": "H at lam = 0"})
    assert "dy/dt" in ctx and "Hopf:  lam = 0" in ctx and "sindy" in ctx and "H at lam = 0" in ctx
    assert "stability_agree >= " in ctx


REPLY = """Train BifNet with more data.
```nldlab
{"action": "train", "vary": ["lam"], "data": {"n_chunks": 20000, "chunk_len": 10}, "models": [{"name": "bif", "kind": "bifnet", "arch": {"hidden": 32, "odd": true}, "train": {"epochs": 5, "w_eq": 1.0}}], "tag": "next try"}
```
"""


def test_parse_validate_train():
    s = get_system("vdp_bautin")
    (p,) = parse_actions(REPLY)
    a, _ = validate(p, s)
    assert a.ok, a.errors
    cfg = train_config(p, s)
    assert cfg["tag"] == "next-try" and cfg["models"][0]["train"]["batch_size"] == 1000
    assert strip_actions(REPLY) == "Train BifNet with more data."


@pytest.mark.parametrize("bad, msg", [
    ({"vary": ["nope"]}, "unknown parameter"),
    ({"vary": ["w0"]}, "has no range"),
    ({"models": [{"kind": "transformer"}]}, "unknown kind"),
    ({"models": [{"kind": "mlp_map", "arch": {"width": 3}}]}, "invalid architecture"),
    ({"models": [{"kind": "mlp_map", "train": {"epochs": 10 ** 6}}]}, "epochs"),
    ({"data": {"dt": 5}}, "dt"),
])
def test_validate_rejects(bad, msg):
    s = get_system("vdp_bautin")
    p = {"action": "train", "vary": ["lam"], "models": [{"kind": "mlp_map"}], **bad}
    a, _ = validate(p, s)
    assert not a.ok and any(msg in e for e in a.errors), a.errors


def test_balanced_sampling_and_loss_accepted():
    s = get_system("vdp_bautin")
    p = {"action": "train", "vary": ["lam", "mu"], "data": {"param_sampling": "balanced", "sampling": "exclude_box",
         "exclude": {"x": [-1, 1]}}, "models": [{"kind": "euler_map", "train": {"loss": "mae", "lr_min": 1e-3}}]}
    a, _ = validate(p, s)
    assert a.ok, a.errors
    assert train_config(p, s)["data"]["param_sampling"] == "balanced"
    a, _ = validate({**p, "data": {"param_sampling": "clever"}}, s)
    assert any("param_sampling" in e for e in a.errors)
    a, _ = validate({**p, "models": [{"kind": "mlp_map", "train": {"loss": "huber"}}]}, s)
    assert any("loss must be" in e for e in a.errors)
    a, _ = validate({**p, "models": [{"kind": "mlp_map", "train": {"val_frac": 0.3}}]}, s)
    assert any("unknown training settings" in e and "split" not in e for e in a.errors)


def test_balanced_in_the_wrong_field_and_repeated_models():
    # what qwen3.5:9b actually wrote when asked for balanced sampling and three seeds
    s = get_system("vdp_bautin")
    m = {"kind": "euler_map", "arch": {"n_hidden": 100}, "train": {"epochs": 50, "loss": "mae"}}
    p = {"action": "train", "vary": ["lam", "mu"], "data": {"n_chunks": 20000, "sampling": "balanced"},
         "models": [{"name": f"e{i}", **m} for i in range(3)], "seeds": [0, 1, 2]}
    a, _ = validate(p, s)
    assert a.ok, a.errors
    assert p["data"]["param_sampling"] == "balanced" and p["data"]["sampling"] == "uniform"
    assert any("balanced parameter sampling" in n for n in a.notes)
    assert any("e0, e1, e2 are the same model" in n for n in a.notes)


def test_analyse_options():
    from nldlab.assistant.actions import analyse_config

    class Reg:
        def runs(self):
            return [{"id": 7, "system": "vdp_bautin", "dataset_id": 1}]

        def dataset_info(self, i):
            return {"vary": ["lam", "mu"]}
    s = get_system("vdp_bautin")
    p = {"action": "analyse", "run_ids": [7], "quick": False, "slices": 13, "score_against": "engine"}
    a, _ = validate(p, s, Reg())
    assert a.ok, a.errors
    assert analyse_config(p) == {"run_ids": [7], "quick": False, "slices": 13, "score_against": "engine"}
    for bad, msg in [({"slices": 500}, "slices"), ({"score_against": "x"}, "score_against"), ({"speed": 1}, "unknown")]:
        a, _ = validate({**p, **bad}, s, Reg())
        assert any(msg in e for e in a.errors), a.errors


def test_unusable_cards_are_reported_not_dropped():
    broken = 'Here you go.\n```nldlab\n{"action": "train", "vary": ["lam"],}\n```\n'
    (p,) = parse_actions(broken)
    assert p["action"] == "invalid" and "not valid JSON" in p["reason"]
    a, _ = validate(p, get_system("vdp_bautin"))
    assert not a.ok and a.kind == "invalid"
    assert strip_actions(broken) == "Here you go."
    (p,) = parse_actions('```nldlab\n{"action": "delete_runs"}\n```')
    assert p["action"] == "invalid" and "unknown action 'delete_runs'" in p["reason"]
    # ordinary JSON shown in an answer is left alone
    plain = 'Example:\n```json\n{"mu": 1}\n```'
    assert parse_actions(plain) == [] and strip_actions(plain) == plain


def test_settings_reference_matches_the_code():
    from dataclasses import fields

    from nldlab.assistant import full_system_prompt
    from nldlab.assistant.actions import DATA_KEYS, TRAIN_NOT_SETTABLE
    from nldlab.assistant.prompts import settings_reference
    from nldlab.training import TrainConfig
    ref = settings_reference()
    for fd in fields(TrainConfig):
        assert (f"  {fd.name} [" in ref) == (fd.name not in TRAIN_NOT_SETTABLE), fd.name
    for k in DATA_KEYS:
        assert f"  {k}:" in ref
    assert "film_hidden [32]" in ref and "solver [rk4]" in ref and "balanced" in ref and "epochs [300]" in ref
    assert "SETTINGS" in full_system_prompt("facts here") and "facts here" in full_system_prompt("facts here")


def test_validate_system():
    p = {"action": "system", "name": "duffing oscillator", "states": ["x", "y"],
         "equations": {"x": "y", "y": "-d*y - a*x - x^3"}, "params": {"d": 0.2, "a": -1.0},
         "param_ranges": {"a": [-2, 1]}}
    a, sysm = validate(p, get_system("vdp_bautin"))
    assert a.ok and sysm.name == "duffing_oscillator"
    a, sysm = validate({"action": "system", "states": ["x"], "equations": {"x": "x + undefined_thing"},
                        "params": {}}, get_system("vdp_bautin"))
    assert not a.ok and sysm is None


# ---------------------------------------------------------------- the assistant column, with a scripted model
def test_assistant_column(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([REPLY, "Second answer."]))
    monkeypatch.setenv("NLDLAB_FAKE_LLM", str(replies))
    monkeypatch.setenv("NLDLAB_RUNS", str(tmp_path / "runs"))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=180)
    at.run()
    at.switch_page("views/train.py").run()
    assert not at.exception, [e.value for e in at.exception]
    at.chat_input(key="ask_train").set_value("What next?").run()
    assert not at.exception, [e.value for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "Train BifNet with more data." in md and "Proposed training run" in md
    start = [b for b in at.button if b.label == "Start this training"]
    assert start and not start[0].disabled
    assert make_backend({}).label == "Fake backend"


def test_rank_models_for_this_pc():
    from nldlab.assistant.llm import model_fit, rank_ollama_models
    gb = 1e9
    infos = [{"name": "embeddinggemma:latest", "size": 0.6 * gb, "details": {"family": "gemma-embedding"}},
             {"name": "gemma3:12b", "size": 8.1 * gb, "details": {"family": "gemma3"}},
             {"name": "qwen3.5:122b", "size": 81 * gb, "details": {"family": "qwen35moe"}},
             {"name": "qwen3.5:35b", "size": 23.9 * gb, "details": {"family": "qwen35moe"}},
             {"name": "small:3b", "size": 2 * gb, "details": {"family": "llama"}}]
    ranked = [m["name"] for m in rank_ollama_models(infos, ram=32 * 2 ** 30)]
    assert ranked == ["qwen3.5:35b", "gemma3:12b", "small:3b", "qwen3.5:122b"]
    assert model_fit(infos[4]) == "gpu" and model_fit(infos[2], ram=32 * 2 ** 30) == "too_big"


# ---------------------------------------------------------------- Phase 2 cards (act on the current system)
def _ctx(jobs=(), auto=True, bk=False, sug=None):
    return {"jobs": list(jobs), "installed": {"auto07p": auto, "bifurcationkit": bk}, "suggestion": sug or {}}


def test_groundtruth_and_crosscheck_cards():
    s = get_system("bogdanov_takens")
    a, _ = validate({"action": "groundtruth"}, s, None, _ctx())
    assert a.ok and not a.notes
    busy = [{"id": "train_x", "kind": "train", "state": "running"}]
    a, _ = validate({"action": "groundtruth"}, s, None, _ctx(busy))
    assert a.ok and "can still start" in a.notes[0]              # a warning, not a refusal
    a, _ = validate({"action": "groundtruth", "quick": True}, s, None, _ctx())
    assert not a.ok and "takes none" in a.errors[0]
    p = {"action": "crosscheck", "tool": "AUTO-07p"}
    a, _ = validate(p, s, None, _ctx())
    assert a.ok and p["tool"] == "auto07p"                      # common spellings are accepted
    a, _ = validate({"action": "crosscheck", "tool": "bifurcationkit"}, s, None, _ctx(bk=False))
    assert not a.ok and "not installed" in a.errors[0]
    a, _ = validate({"action": "crosscheck", "tool": "matcont"}, s, None, _ctx())
    assert not a.ok


def test_ranges_card_shows_old_and_new():
    s = get_system("bogdanov_takens")
    p1 = next(iter(s.param_ranges))
    lo, hi = s.param_ranges[p1]
    p = {"action": "ranges", "param_ranges": {p1: [lo / 2, hi / 2]}, "region": {s.states[0]: [-1, 1]}}
    a, _ = validate(p, s, None, _ctx())
    assert a.ok
    ch = {c["name"]: c for c in a.changes}
    assert ch[p1]["old"] == [float(lo), float(hi)] and ch[p1]["new"] == [lo / 2, hi / 2]
    assert ch[s.states[0]]["what"] == "region"
    assert any("out of date" in n for n in a.notes)
    assert p["_update"]["param_ranges"] == {p1: [lo / 2, hi / 2]}
    for bad, msg in (({"param_ranges": {p1: [1, 0]}}, "low < high"), ({"param_ranges": {"zz": [0, 1]}}, "unknown"),
                     ({"params": {p1: "x"}}, "number"), ({"param_ranges": {p1: [float(lo), float(hi)]}}, "nothing"),
                     ({"use_suggested": True}, "no range suggestion"), ({"speed": 2}, "unknown settings")):
        a, _ = validate({"action": "ranges", **bad}, s, None, _ctx())
        assert not a.ok and msg in " ".join(a.errors), (bad, a.errors)
    a, _ = validate({"action": "ranges", "use_suggested": True}, s, None, _ctx(sug={p1: [lo, 0.0]}))
    assert a.ok and a.changes[0]["new"] == [float(lo), 0.0]


def test_stop_card_names_one_running_job():
    s = get_system("bogdanov_takens")
    jobs = [{"id": "train_1", "kind": "train", "state": "running", "progress": 0.4, "step": "epoch 4"},
            {"id": "analyse_2", "kind": "analyse", "state": "done"}]
    p = {"action": "stop"}
    a, _ = validate(p, s, None, _ctx(jobs))
    assert a.ok and p["job"] == "train_1" and p["_job"]["progress"] == 0.4   # the only running job
    a, _ = validate({"action": "stop", "job": "analyse_2"}, s, None, _ctx(jobs))
    assert not a.ok and "not a running job" in a.errors[0]
    two = jobs + [{"id": "crosscheck_3", "kind": "crosscheck", "state": "running"}]
    a, _ = validate({"action": "stop"}, s, None, _ctx(two))
    assert not a.ok and "say which one" in a.errors[0]
    a, _ = validate({"action": "stop"}, s, None, _ctx())
    assert not a.ok and "no job is running" in a.errors[0]


def test_new_cards_are_in_the_instructions():
    from nldlab.assistant.prompts import SYSTEM_PROMPT
    for k in ("groundtruth", "crosscheck", "ranges", "stop", "use_suggested", "ONLY when the person asks"):
        assert k in SYSTEM_PROMPT


def test_crosscheck_needs_an_analysis_and_stop_names_the_others():
    s = get_system("bogdanov_takens")
    a, _ = validate({"action": "crosscheck", "tool": "auto07p"}, s, None, {**_ctx(), "analysis": "none"})
    assert not a.ok and "no ground-truth analysis" in a.errors[0]
    a, _ = validate({"action": "crosscheck", "tool": "auto07p"}, s, None, {**_ctx(), "analysis": "outdated"})
    assert a.ok and "out of date" in a.notes[0]
    two = [{"id": "train_1", "kind": "train", "state": "running"}, {"id": "crosscheck_3", "kind": "crosscheck", "state": "running"}]
    a, _ = validate({"action": "stop", "job": "train_1"}, s, None, _ctx(two))
    assert a.ok and "still running: crosscheck_3" in " ".join(a.notes)


def test_no_second_analysis_of_the_same_system():
    s = get_system("bogdanov_takens")
    run = [{"id": "system_analysis_1", "kind": "system_analysis", "label": s.name, "state": "running"}]
    for p in ({"action": "groundtruth"}, {"action": "crosscheck", "tool": "auto07p"}):
        a, _ = validate(p, s, None, _ctx(run))
        assert not a.ok and "already running" in a.errors[0]
    other = [{"id": "system_analysis_2", "kind": "system_analysis", "label": "lorenz", "state": "running"}]
    a, _ = validate({"action": "groundtruth"}, s, None, _ctx(other))
    assert a.ok and a.notes                                   # another system: only the memory warning


# ---------------------------------------------------------------- Phase 3: long studies as cards
def test_experiment_card():
    s = get_system("bogdanov_takens")
    p = {"action": "experiment", "setting": "quick", "seeds": [0, 1, 2]}
    a, _ = validate(p, s, None, _ctx(bk=True))
    assert a.ok and "estimated time" in a.notes[0] and "min" in a.notes[0]
    a, _ = validate({"action": "experiment", "setting": "full", "seeds": [0]}, s, None, _ctx(bk=False))
    assert a.ok and " h " in a.notes[0] and any("skipped" in n for n in a.notes)
    for bad, msg in (({"setting": "tiny"}, "setting"), ({"seeds": [0, 0]}, "twice"), ({"seeds": "0"}, "seeds"),
                     ({"epochs": 5}, "unknown settings"), ({"crosscheck": "yes"}, "true or false")):
        a, _ = validate({"action": "experiment", **bad}, s, None, _ctx())
        assert not a.ok and msg in " ".join(a.errors), (bad, a.errors)
    gpu = [{"id": "train_1", "kind": "train", "state": "running"}]
    a, _ = validate({"action": "experiment"}, s, None, _ctx(gpu))
    assert not a.ok and "GPU" in a.errors[0]                   # refused, not just warned
    cpu = [{"id": "autocheck_1", "kind": "autocheck", "label": "lorenz", "state": "running"}]
    a, _ = validate({"action": "experiment"}, s, None, _ctx(cpu))
    assert a.ok                                                 # a CPU job of another system: allowed


def test_kuptsov_card():
    s = get_system("bogdanov_takens")
    p = {"action": "kuptsov", "setting": "full", "samples": [1, "2"], "seeds": [0, 1, 2]}
    a, _ = validate(p, s, None, _ctx())
    assert a.ok and p["samples"] == ["1", "2"] and "6 Euler maps, 1000 epochs" in a.notes[0]
    assert "2.5 h" in a.notes[0]                                # measured: 2.5 h for the full run
    a, _ = validate({"action": "kuptsov", "samples": ["3a"]}, s, None, _ctx())
    assert a.ok and any("3a" in n for n in a.notes)
    for bad, msg in (({"samples": ["4"]}, "unknown samples"), ({"samples": []}, "samples"),
                     ({"samples": ["1", "1"]}, "twice"), ({"setting": "half"}, "setting")):
        a, _ = validate({"action": "kuptsov", **bad}, s, None, _ctx())
        assert not a.ok and msg in " ".join(a.errors), (bad, a.errors)
    a, _ = validate({"action": "kuptsov"}, s, None, _ctx([{"id": "experiment_1", "kind": "experiment", "state": "running"}]))
    assert not a.ok and "GPU" in a.errors[0]


def test_sub_status_moves_the_study_job(tmp_path):
    from nldlab.jobs import Status, SubStatus, read_status
    parent = Status(tmp_path / "job", "experiment")
    sub = SubStatus(tmp_path / "job" / "train", "train", parent, (0.2, 0.6), "Training")
    sub.data["live"] = {"model": "bifnet_0", "epoch": 3, "epochs": 10}
    sub.update("training bifnet", 0.5)
    st = read_status(tmp_path / "job")
    assert abs(st["progress"] - 0.4) < 1e-9 and st["step"] == "Training: training bifnet"
    assert st["live"]["epoch"] == 3 and st["state"] == "running"
    sub.finish(True)                                            # the step ends, the study goes on
    assert read_status(tmp_path / "job")["state"] == "running"


# ---------------------------------------------------------------- Phase 4: one-time self-correction
def _items(text, s, ctx=None):
    out = []
    for p in parse_actions(text):
        a, _ = validate(p, s, None, ctx)
        out.append({"kind": a.kind, "payload": a.payload if a.kind == "finding" else p, "errors": a.errors,
                    "notes": a.notes, "blocked": a.blocked})
    return out


def test_correction_request_only_for_fixable_errors():
    from nldlab.assistant.actions import correction_request
    s = get_system("bogdanov_takens")
    bad = _items('```nldlab\n{"action": "experiment", "setting": "medium"}\n```', s, _ctx())
    req = correction_request(bad)
    assert req and "setting must be one of quick, full" in req and '"setting": "medium"' in req
    busy = _items('```nldlab\n{"action": "experiment"}\n```', s, _ctx([{"id": "train_1", "kind": "train", "state": "running"}]))
    assert busy[0]["errors"] and correction_request(busy) is None       # a running job: a rewrite cannot fix it
    broken = _items('```nldlab\n{"action": "groundtruth",}\n```', s, _ctx())
    assert "not valid JSON" in correction_request(broken)
    assert correction_request(_items('```nldlab\n{"action": "groundtruth"}\n```', s, _ctx())) is None


def test_apply_corrections():
    from nldlab.assistant.actions import apply_corrections
    s = get_system("bogdanov_takens")
    first = _items('```nldlab\n{"action": "experiment", "setting": "medium"}\n```\n'
                   '```nldlab\n{"action": "groundtruth"}\n```', s, _ctx())
    good = _items('```nldlab\n{"action": "experiment", "setting": "quick"}\n```', s, _ctx())
    out = apply_corrections(first, good)
    assert [o["kind"] for o in out] == ["experiment", "groundtruth"]
    assert not out[0]["errors"] and out[0]["payload"]["setting"] == "quick" and "corrected" in out[0]["notes"][-1]
    still = _items('```nldlab\n{"action": "experiment", "setting": "slow"}\n```', s, _ctx())
    out = apply_corrections(first, still)
    assert out[0]["errors"] and "still failed" in out[0]["notes"][-1]
    out = apply_corrections(first, [])
    assert out[0]["errors"] and "could not correct" in out[0]["notes"][-1]


def test_server_corrects_once_with_a_scripted_model(tmp_path):
    """The real server code: a bad card, the reasons go back once, the corrected card replaces it."""
    import subprocess
    import sys
    script = r'''
import json, os, sys
sys.path.insert(0, os.getcwd())
from web import server
from nldlab.assistant.llm import FakeBackend
s = server.current_system()
raw = 'Here you go.\n```nldlab\n{"action": "experiment", "setting": "medium", "seeds": [0]}\n```'
b = FakeBackend(["unused", '```nldlab\n{"action": "experiment", "setting": "quick", "seeds": [0]}\n```'])
acts = server._validated_actions(raw, s)
assert acts[0]["errors"]
fixed, saved = server._correct_once(b, [{"role": "user", "content": "run experiments"}], "SYS", raw, acts, s)
req = b.calls[0]["messages"][-1]["content"]
print(json.dumps({"errors": fixed[0]["errors"], "setting": fixed[0]["payload"]["setting"], "calls": len(b.calls),
                  "req": req, "saved": saved, "notes": fixed[0]["notes"]}))
'''
    env = {**__import__("os").environ, "NLDLAB_RUNS": str(tmp_path / "runs"), "NLDLAB_OPEN": "0"}
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["calls"] == 1 and not out["errors"] and out["setting"] == "quick"
    assert "setting must be one of" in out["req"] and "corrected card" in out["saved"]


def test_correction_must_keep_the_request_and_duplicates_merge():
    from nldlab.assistant.actions import apply_corrections, dedupe
    first = [{"kind": "system", "payload": {"name": "vdp_bautin", "params": {"delta": 1}}, "errors": ["not a valid system"],
              "notes": [], "blocked": []}]
    copied = [{"kind": "system", "payload": {"name": "duffing", "params": {"delta": 0.2}}, "errors": [], "notes": [],
               "blocked": []}]
    out = apply_corrections(first, copied)
    assert out[0]["payload"]["name"] == "vdp_bautin" and out[0]["errors"] and "changed name" in out[0]["notes"][-1]
    same = [{"kind": "system", "payload": {"name": "vdp_bautin", "params": {"lam": 1}}, "errors": [], "notes": [],
             "blocked": []}]
    assert not apply_corrections(first, same)[0]["errors"]
    card = {"kind": "experiment", "payload": {"action": "experiment", "setting": "quick", "_x": 1}, "errors": []}
    assert len(dedupe([card, dict(card, payload={"action": "experiment", "setting": "quick"}), first[0]])) == 2
