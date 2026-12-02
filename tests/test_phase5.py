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
