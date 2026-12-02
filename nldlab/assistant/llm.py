"""Language-model backends for the assistant: Ollama (local), the Claude API, or any OpenAI-compatible server.

Only the Python standard library is used. Every backend streams text:

    llm = make_backend({"backend": "ollama", "model": "qwen3.5:9b"})
    for piece in llm.chat([{"role": "user", "content": "hello"}], system="You are..."):
        print(piece, end="")
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Iterator

DEFAULTS = {
    "ollama": {"model": "qwen3.5:9b", "url": "http://localhost:11434"},
    "claude": {"model": "claude-sonnet-5-5", "url": "https://api.anthropic.com"},
    "openai": {"model": "local-model", "url": "http://localhost:1234/v1"},   # LM Studio's default address
}
CLAUDE_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]


class LLMError(RuntimeError):
    """A backend problem described in plain words (not running, wrong model, bad key...)."""


def _post(url: str, payload: dict, headers: dict | None = None, timeout: float = 600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"content-type": "application/json", **(headers or {})})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:500]
        raise LLMError(f"{url} answered {exc.code}: {body}") from None
    except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
        raise LLMError(f"Cannot reach {url}: {getattr(exc, 'reason', exc)}") from None


def _sse(resp) -> Iterator[dict]:
    """Parse a server-sent-events stream into JSON payloads."""
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


class _ThinkFilter:
    """Remove <think>...</think> sections that some local reasoning models put in their answer."""

    def __init__(self):
        self.buf, self.inside = "", False

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while True:
            if self.inside:
                j = self.buf.find("</think>")
                if j < 0:
                    self.buf = self.buf[-7:]        # may hold the start of "</think>"
                    break
                self.buf, self.inside = self.buf[j + 8:], False
            else:
                i = self.buf.find("<think>")
                if i >= 0:
                    out.append(self.buf[:i])
                    self.buf, self.inside = self.buf[i + 7:], True
                    continue
                k = next((n for n in range(6, 0, -1) if self.buf.endswith("<think>"[:n])), 0)
                out.append(self.buf[:len(self.buf) - k])
                self.buf = self.buf[len(self.buf) - k:]
                break
        return "".join(out)

    def flush(self) -> str:
        out = "" if self.inside else self.buf
        self.buf = ""
        return out


@dataclass
class Backend:
    kind: str
    model: str
    url: str
    api_key: str | None = None
    temperature: float = 0.2
    max_tokens: int = 3000
    options: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return {"ollama": "Ollama (local)", "claude": "Claude API", "openai": "OpenAI-compatible server"}[self.kind] \
            + f" · {self.model}"

    # -------------------------------------------------------------- chat
    def chat(self, messages: list[dict], system: str = "") -> Iterator[str]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")]
        if self.kind == "ollama":
            yield from self._ollama(msgs, system)
        elif self.kind == "claude":
            yield from self._claude(msgs, system)
        elif self.kind == "openai":
            yield from self._openai(msgs, system)
        else:
            raise LLMError(f"Unknown backend {self.kind}")

    def complete(self, messages: list[dict], system: str = "") -> str:
        return "".join(self.chat(messages, system))

    def _ollama(self, msgs, system):
        payload = {"model": self.model, "stream": True, "think": False,
                   "messages": ([{"role": "system", "content": system}] if system else []) + msgs,
                   "options": {"temperature": self.temperature, "num_ctx": 16384, **self.options}}
        resp = _post(self.url.rstrip("/") + "/api/chat", payload)
        flt = _ThinkFilter()
        for raw in resp:
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if d.get("error"):
                raise LLMError(f"Ollama: {d['error']}")
            text = flt.feed(d.get("message", {}).get("content", ""))
            if text:
                yield text
            if d.get("done"):
                break
        tail = flt.flush()
        if tail:
            yield tail

    def _claude(self, msgs, system):
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("No Claude API key. Enter it in the assistant settings, or set the ANTHROPIC_API_KEY "
                           "environment variable before starting the app.")
        payload = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "stream": True, "messages": msgs}
        if system:
            payload["system"] = system
        resp = _post(self.url.rstrip("/") + "/v1/messages", payload,
                     {"x-api-key": key, "anthropic-version": "2023-06-01"})
        for ev in _sse(resp):
            if ev.get("type") == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                yield ev["delta"]["text"]
            elif ev.get("type") == "error":
                raise LLMError(f"Claude API: {ev.get('error', {}).get('message', ev)}")

    def _openai(self, msgs, system):
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model, "stream": True, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": ([{"role": "system", "content": system}] if system else []) + msgs}
        resp = _post(self.url.rstrip("/") + "/chat/completions", payload, headers)
        flt = _ThinkFilter()
        for ev in _sse(resp):
            for ch in ev.get("choices", []):
                text = flt.feed((ch.get("delta") or {}).get("content") or "")
                if text:
                    yield text
        tail = flt.flush()
        if tail:
            yield tail

    # -------------------------------------------------------------- checks
    def check(self) -> str:
        """A one-line health check; raises LLMError with advice if the backend is not usable."""
        if self.kind == "ollama":
            models = ollama_models(self.url)
            if not models:
                raise LLMError(f"Ollama is running but has no models. In a terminal: ollama pull {self.model}")
            if self.model not in models and f"{self.model}:latest" not in models:
                raise LLMError(f"Ollama does not have '{self.model}'. Installed: {', '.join(models)}. "
                               f"To add it: ollama pull {self.model}")
            return f"Ollama is running with {self.model}."
        reply = self.complete([{"role": "user", "content": "Reply with the single word: ready"}])
        return f"{self.label} answered: {reply.strip()[:40]}"


def ollama_model_info(url: str = DEFAULTS["ollama"]["url"]) -> list[dict]:
    """Models installed in a local Ollama with their size and details (LLMError if Ollama is not running)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=3) as r:
            return json.loads(r.read()).get("models", [])
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        raise LLMError(f"Ollama is not running at {url}. Start the Ollama app (or run 'ollama serve'), "
                       "then reload this page.") from None


def ollama_models(url: str = DEFAULTS["ollama"]["url"]) -> list[str]:
    return [m["name"] for m in ollama_model_info(url)]


def total_ram_bytes() -> int | None:
    """Physical memory of this computer, without extra packages."""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullTotalPhys)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:  # noqa: BLE001
        return None


def is_chat_model(info: dict) -> bool:
    caps = info.get("capabilities")
    if caps:                                   # newer Ollama reports what each model can do
        return "completion" in caps
    fam = " ".join([info.get("details", {}).get("family", "")] + (info.get("details", {}).get("families") or []))
    return "embed" not in info.get("name", "").lower() and "bert" not in fam.lower()


def model_fit(info: dict, ram: int | None = None, vram: float = 8e9) -> str:
    """'gpu' (fits in GPU memory), 'ram' (GPU + RAM), or 'too_big' for this computer."""
    size = float(info.get("size") or 0)
    ram = ram or total_ram_bytes() or 16e9
    if size <= 0.85 * vram:
        return "gpu"
    if size <= vram + 0.65 * ram:        # leave room for Windows, the app and training
        return "ram"
    return "too_big"


def rank_ollama_models(infos: list[dict], ram: int | None = None) -> list[dict]:
    """Chat models, best usable first: the largest that fits, then smaller ones, then those too big."""
    chat = [m for m in infos if is_chat_model(m)]
    order = {"ram": 0, "gpu": 0, "too_big": 1}
    return sorted(chat, key=lambda m: (order[model_fit(m, ram)], -float(m.get("size") or 0)))


def make_backend(settings: dict) -> Backend:
    fake = os.environ.get("NLDLAB_FAKE_LLM")       # tests: a JSON file with a list of scripted replies
    if fake:
        return FakeBackend(json.loads(open(fake, encoding="utf-8").read()))
    kind = settings.get("backend", "ollama")
    d = DEFAULTS[kind]
    return Backend(kind=kind, model=settings.get("model") or d["model"], url=settings.get("url") or d["url"],
                   api_key=settings.get("api_key") or None, temperature=float(settings.get("temperature", 0.2)))


class FakeBackend(Backend):
    """Scripted replies, for tests and demos without a model."""

    def __init__(self, replies: list[str]):
        super().__init__("ollama", "fake", "")
        self.replies, self.calls = list(replies), []

    @property
    def label(self) -> str:
        return "Fake backend"

    def chat(self, messages, system=""):
        self.calls.append({"messages": messages, "system": system})
        n = sum(m["role"] == "assistant" for m in messages)      # reply number n, so reruns are repeatable
        text = self.replies[min(n, len(self.replies) - 1)] if self.replies else "(no scripted replies)"
        for piece in re.findall(r"\S+\s*|\s+", text):
            yield piece

    def check(self):
        return "fake backend ready"
