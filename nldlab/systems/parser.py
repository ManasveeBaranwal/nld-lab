"""Safe parsing of user-written equations into SymPy expressions.

User text is never passed to Python's eval unchecked. Before SymPy sees it, the
text is restricted to a small character set, and every identifier must be a
declared state, a declared parameter, or a whitelisted function or constant.
"""
from __future__ import annotations

import keyword
import re

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

ALLOWED_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "tanh": sp.tanh,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "atan": sp.atan,
    "abs": sp.Abs,
    "Abs": sp.Abs,
}
ALLOWED_CONSTANTS = {"pi": sp.pi, "E": sp.E}
RESERVED = set(ALLOWED_FUNCTIONS) | set(ALLOWED_CONSTANTS)

_ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/^().\s]*$")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

# Names SymPy's parser needs to build numbers; nothing else is reachable.
_GLOBALS = {
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "__builtins__": {},
}


class SystemParseError(ValueError):
    """Raised when a system definition or equation cannot be accepted."""


def validate_name(name: str, kind: str = "name") -> str:
    """Check that a state or parameter name is a safe identifier."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise SystemParseError(
            f"Invalid {kind} '{name}': use letters, digits and underscores, starting with a letter."
        )
    if keyword.iskeyword(name):
        hint = " Use 'lam' instead." if name == "lambda" else ""
        raise SystemParseError(f"'{name}' is a reserved Python word and cannot be a {kind}.{hint}")
    if name in RESERVED:
        raise SystemParseError(f"'{name}' is a built-in function or constant and cannot be a {kind}.")
    return name


def parse_expression(text: str, symbols: dict[str, sp.Symbol]) -> sp.Expr:
    """Parse one right-hand side, e.g. ``"(lam - x**2)*y - w0**2*x"``.

    ``^`` is accepted as a power operator. Only names in ``symbols`` plus the
    whitelisted functions and constants are allowed.
    """
    if not isinstance(text, str) or not text.strip():
        raise SystemParseError("Empty equation.")
    if not _ALLOWED_CHARS.match(text):
        bad = sorted(set(ch for ch in text if not _ALLOWED_CHARS.match(ch)))
        raise SystemParseError(f"Equation contains characters that are not allowed: {bad}")
    if "__" in text:
        raise SystemParseError("Double underscores are not allowed in equations.")
    if re.search(r"\.\s*[A-Za-z_]", text):
        raise SystemParseError("Attribute access (a dot followed by a name) is not allowed.")

    stripped = _NUMBER.sub(" ", text)
    names = set(_IDENTIFIER.findall(stripped))
    unknown = names - set(symbols) - RESERVED
    if unknown:
        raise SystemParseError(
            f"Unknown names {sorted(unknown)} in '{text}'. Declare them as states or parameters."
        )

    local = {**symbols, **ALLOWED_FUNCTIONS, **ALLOWED_CONSTANTS}
    try:
        expr = parse_expr(
            text.replace("^", "**"),
            local_dict=local,
            global_dict=dict(_GLOBALS),
            transformations=standard_transformations,
            evaluate=True,
        )
    except Exception as exc:  # SymPy raises many exception types for bad syntax
        raise SystemParseError(f"Could not parse '{text}': {exc}") from exc

    stray = {s.name for s in expr.free_symbols} - set(symbols)
    if stray:
        raise SystemParseError(f"Unexpected symbols {sorted(stray)} in '{text}'.")
    return sp.sympify(expr)
