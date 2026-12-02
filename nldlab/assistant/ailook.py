"""The language model's part of the first look: recognise the model, and explain the computed facts.

The model is never asked to do the algebra. It is asked for two things:

1. recognition: which known model this is, what the states and parameters mean, which signs are physical, and
   typical values from the literature. Shown as "from the AI, please confirm"; nothing is applied silently.
2. a short summary of the facts the first look computed, in plain words, written once per system.
"""
from __future__ import annotations

import json
import re
import time

from .llm import LLMError, make_backend

RECOGNISE = """You are given a dynamical system dx/dt = f(x, p). Say what is known about it.
Reply with ONE JSON object and nothing else:
{{"model": "<name of the known model, or 'not a standard model'>",
  "field": "<where it is used, a few words>",
  "states": {{"<state>": "<meaning, a few words>"}},
  "parameters": {{"<parameter>": {{"meaning": "<a few words>", "sign": "positive" | "negative" | "any",
                                   "typical": <a typical value from the literature, or null>}}}},
  "confidence": "high" | "medium" | "low"}}
Use "sign": "any" unless the parameter is physically signed (rates, masses, concentrations are positive).
Do not compute equilibria or bifurcations.

System:
{equations}
States: {states}
Parameters: {params}"""

SUMMARY = """Below are facts computed exactly or numerically for a dynamical system. Write a short explanation
(5 to 8 sentences, plain words, no headings, no lists) for a researcher who will train neural networks on it:
what kind of system it is, what happens as the two chosen parameters change, which organising points matter,
and what a trained model must reproduce. Use ONLY these facts; do not add numbers that are not here. If a fact is
marked numerical, say it was found numerically.

{facts}"""


def facts_text(system_text: str, look: dict) -> str:
    lines = [system_text]
    for sec in ("structure", "equilibria", "stability", "conditions", "defaults", "boundedness", "timescales"):
        for f in look.get(sec, []):
            lines.append(f"- {f['label']}: {f['text']} [{f['source']}]")
    for f in (look.get("scaling") or {}).get("facts", []):
        lines.append(f"- {f['label']}: {f['text']}")
    pl = look.get("plane") or {}
    if pl:
        pair = pl["pair"]
        lines.append(f"- Chosen parameters: {', '.join(pair)}; box " +
                     ", ".join(f"{p} in [{pl['box'][p][0]:g}, {pl['box'][p][1]:g}]" for p in pair))
        for o in pl.get("codim2", []):
            lines.append(f"- {o['kind']} point at " + ", ".join(f"{p} = {o[p]:.4g}" for p in pair) +
                         f" ({o['why']}) [{o['source']}]")
        mp = pl.get("map") or {}
        if mp:
            lines.append("- Regions of the box by equilibria: " +
                         "; ".join(f"{lab} ({100 * fr:.0f}% of the box)" for lab, fr in zip(mp["legend"], mp["fractions"])))
    return "\n".join(lines)


def _json_obj(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def clean_recognition(obj: dict | None, states: list[str], params: list[str]) -> dict | None:
    """Keep only well-formed entries for names that exist; values are suggestions, never applied silently."""
    if not obj:
        return None
    out = {"model": str(obj.get("model", ""))[:80], "field": str(obj.get("field", ""))[:80],
           "confidence": obj.get("confidence") if obj.get("confidence") in ("high", "medium", "low") else "low",
           "states": {}, "parameters": {}}
    for s, v in (obj.get("states") or {}).items():
        if s in states:
            out["states"][s] = str(v)[:80]
    for p, v in (obj.get("parameters") or {}).items():
        if p not in params or not isinstance(v, dict):
            continue
        typ = v.get("typical")
        try:
            typ = float(typ) if typ is not None else None
        except (TypeError, ValueError):
            typ = None
        out["parameters"][p] = {"meaning": str(v.get("meaning", ""))[:80],
                                "sign": v.get("sign") if v.get("sign") in ("positive", "negative", "any") else "any",
                                "typical": typ}
    return out


def ai_look(settings: dict, system, look: dict) -> dict:
    backend = make_backend(settings)
    eqs = "\n".join(system.equations_text())
    out = {"model": getattr(backend, "label", ""), "computed": time.strftime("%Y-%m-%d %H:%M"), "errors": []}
    try:
        reply = backend.complete([{"role": "user", "content": RECOGNISE.format(
            equations=eqs, states=", ".join(system.states), params=", ".join(system.params))}])
        out["recognition"] = clean_recognition(_json_obj(reply), list(system.states), list(system.params))
        if out["recognition"] is None:
            out["errors"].append("The model did not return a readable description.")
    except LLMError as exc:
        out["recognition"] = None
        out["errors"].append(str(exc))
    try:
        out["summary"] = backend.complete([{"role": "user", "content": SUMMARY.format(
            facts=facts_text(eqs, look))}]).strip()
    except LLMError as exc:
        out["summary"] = ""
        out["errors"].append(str(exc))
    return out
