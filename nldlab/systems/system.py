"""The ODESystem class: a parsed system of first-order ODEs with exact derivatives."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Mapping, Sequence

import numpy as np
import sympy as sp

from .parser import SystemParseError, parse_expression, validate_name

ParamsLike = Mapping[str, float] | Sequence[float] | np.ndarray | None


@dataclass
class ODESystem:
    """A first-order autonomous system dx/dt = f(x; p).

    Parameters
    ----------
    name: short identifier, e.g. ``"vdp_bautin"``.
    states: state variable names in order, e.g. ``["x", "y"]``.
    params: parameter names mapped to default values.
    equations: right-hand sides, either a dict keyed by state name or a list in
        state order. Written as text, e.g. ``"(lam - x**2)*y - w0**2*x"``.
    param_ranges: parameter ranges of interest, used as defaults by analyses.
    region: state-space box of interest, ``{state: (lo, hi)}``.
    known: known analytic results, used by tests and documentation.
    """

    name: str
    states: list[str]
    params: dict[str, float]
    equations: dict[str, str] | list[str]
    param_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    region: dict[str, tuple[float, float]] = field(default_factory=dict)
    description: str = ""
    known: dict = field(default_factory=dict)

    def __post_init__(self):
        self.states = [validate_name(s, "state") for s in self.states]
        self.params = {validate_name(k, "parameter"): float(v) for k, v in self.params.items()}
        names = self.states + list(self.params)
        if len(set(names)) != len(names):
            raise SystemParseError("State and parameter names must all be different.")
        if isinstance(self.equations, Mapping):
            missing = set(self.states) - set(self.equations)
            extra = set(self.equations) - set(self.states)
            if missing or extra:
                raise SystemParseError(
                    f"Equations must be given for exactly the states. Missing: {sorted(missing)}, "
                    f"extra: {sorted(extra)}"
                )
            texts = [self.equations[s] for s in self.states]
        else:
            texts = list(self.equations)
            if len(texts) != len(self.states):
                raise SystemParseError("Give one equation per state.")
        for key in list(self.param_ranges) + list(self.region):
            if key not in names:
                raise SystemParseError(f"Range given for unknown name '{key}'.")

        self.x_sym = [sp.Symbol(s, real=True) for s in self.states]
        self.p_sym = [sp.Symbol(k, real=True) for k in self.params]
        table = {s.name: s for s in self.x_sym + self.p_sym}
        self.f_expr = sp.Matrix([parse_expression(t, table) for t in texts])
        self._args = self.x_sym + self.p_sym
        self._f_funcs = [sp.lambdify(self._args, e, "numpy") for e in self.f_expr]

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return len(self.states)

    @property
    def param_names(self) -> list[str]:
        return list(self.params)

    def param_vector(self, params: ParamsLike = None) -> np.ndarray:
        """Return parameter values in declared order; dicts override defaults."""
        if params is None:
            return np.array(list(self.params.values()), dtype=float)
        if isinstance(params, Mapping):
            unknown = set(params) - set(self.params)
            if unknown:
                raise KeyError(f"Unknown parameters {sorted(unknown)}")
            return np.array([float(params.get(k, v)) for k, v in self.params.items()])
        vec = np.asarray(params, dtype=float)
        if vec.shape != (len(self.params),):
            raise ValueError(f"Expected {len(self.params)} parameter values")
        return vec

    def param_dict(self, params: ParamsLike = None, **overrides) -> dict[str, float]:
        vec = self.param_vector(params)
        out = dict(zip(self.params, vec.tolist()))
        for k, v in overrides.items():
            if k not in out:
                raise KeyError(f"Unknown parameter '{k}'")
            out[k] = float(v)
        return out

    def region_box(self, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corners of the region of interest (default +-10)."""
        lo = np.array([self.region.get(s, (-10.0, 10.0))[0] for s in self.states], dtype=float)
        hi = np.array([self.region.get(s, (-10.0, 10.0))[1] for s in self.states], dtype=float)
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * scale
        return mid - half, mid + half

    # ------------------------------------------------------- numeric functions
    def f(self, x, params: ParamsLike = None) -> np.ndarray:
        """Vector field. ``x`` has shape (n,) or (n, N) for N points at once."""
        x = np.asarray(x)
        p = self.param_vector(params)
        vals = [np.asarray(fn(*x, *p)) for fn in self._f_funcs]
        out = np.stack([np.broadcast_to(v, x.shape[1:]) for v in vals])
        return out if np.iscomplexobj(out) else out.astype(float)

    @cached_property
    def _f_scalar_func(self):
        try:
            return sp.lambdify(self._args, list(self.f_expr), "math")
        except Exception:  # noqa: BLE001 - fall back to numpy for unusual functions
            return sp.lambdify(self._args, list(self.f_expr), "numpy")

    def rhs(self, x, pvec: np.ndarray) -> list[float]:
        """Fast right-hand side for one point; ``pvec`` from :meth:`param_vector`.

        Used inside ODE integrators, where per-call overhead dominates.
        """
        return self._f_scalar_func(*x, *pvec)

    @cached_property
    def _f_torch_funcs(self):
        import math

        import torch

        table = {
            "sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "exp": torch.exp, "log": torch.log,
            "sqrt": torch.sqrt, "tanh": torch.tanh, "sinh": torch.sinh, "cosh": torch.cosh,
            "atan": torch.atan, "Abs": torch.abs, "sign": torch.sign, "pi": math.pi, "E": math.e,
        }
        return [sp.lambdify(self._args, e, modules=[table, "math"]) for e in self.f_expr]

    def f_torch(self, X, P):
        """Vector field on torch tensors (any device). X: (n, N), P: (m, N) or (m, 1)."""
        import torch

        vals = [fn(*X, *P) for fn in self._f_torch_funcs]
        return torch.stack([torch.as_tensor(v, dtype=X.dtype, device=X.device).expand(X.shape[1:]) for v in vals])

    @cached_property
    def jac_expr(self) -> sp.Matrix:
        return self.f_expr.jacobian(self.x_sym)

    @cached_property
    def _jac_func(self):
        return sp.lambdify(self._args, self.jac_expr, "numpy")

    def jac(self, x, params: ParamsLike = None) -> np.ndarray:
        """Jacobian df/dx at a single point, shape (n, n)."""
        return np.array(self._jac_func(*np.asarray(x, dtype=float), *self.param_vector(params)), dtype=float)

    @cached_property
    def _dfdp_funcs(self):
        return {
            k: sp.lambdify(self._args, self.f_expr.diff(s), "numpy")
            for k, s in zip(self.params, self.p_sym)
        }

    def dfdp(self, x, params: ParamsLike, name: str) -> np.ndarray:
        """Derivative of f with respect to parameter ``name``, shape (n,)."""
        out = self._dfdp_funcs[name](*np.asarray(x, dtype=float), *self.param_vector(params))
        return np.array(out, dtype=float).reshape(self.n)

    @cached_property
    def _hessian_func(self):
        H = [[[sp.diff(fi, xj, xk) for xk in self.x_sym] for xj in self.x_sym] for fi in self.f_expr]
        return sp.lambdify(self._args, H, "numpy")

    @cached_property
    def _third_func(self):
        T = [
            [[[sp.diff(fi, xj, xk, xl) for xl in self.x_sym] for xk in self.x_sym] for xj in self.x_sym]
            for fi in self.f_expr
        ]
        return sp.lambdify(self._args, T, "numpy")

    def hessian(self, x, params: ParamsLike = None) -> np.ndarray:
        """Second-derivative tensor H[i, j, k] = d2 f_i / dx_j dx_k."""
        return np.array(self._hessian_func(*np.asarray(x, dtype=float), *self.param_vector(params)), dtype=float)

    def third_derivative(self, x, params: ParamsLike = None) -> np.ndarray:
        """Third-derivative tensor T[i, j, k, l]."""
        return np.array(self._third_func(*np.asarray(x, dtype=float), *self.param_vector(params)), dtype=float)

    def B(self, x, params, u, v) -> np.ndarray:
        """Quadratic multilinear form B(u, v) of the Taylor expansion at x."""
        return np.einsum("ijk,j,k->i", self.hessian(x, params), u, v)

    def C(self, x, params, u, v, w) -> np.ndarray:
        """Cubic multilinear form C(u, v, w) of the Taylor expansion at x."""
        return np.einsum("ijkl,j,k,l->i", self.third_derivative(x, params), u, v, w)

    # ------------------------------------------------------------- display
    def equations_text(self) -> list[str]:
        return [f"d{s}/dt = {sp.sstr(e)}" for s, e in zip(self.states, self.f_expr)]

    def __repr__(self) -> str:
        eqs = "; ".join(self.equations_text())
        return f"ODESystem('{self.name}': {eqs}; params={self.params})"

    def to_dict(self) -> dict:
        """Plain-data form, suitable for saving as JSON."""
        return {
            "name": self.name,
            "states": self.states,
            "params": self.params,
            "equations": {s: sp.sstr(e) for s, e in zip(self.states, self.f_expr)},
            "param_ranges": {k: list(v) for k, v in self.param_ranges.items()},
            "region": {k: list(v) for k, v in self.region.items()},
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "ODESystem":
        return cls(
            name=data["name"],
            states=list(data["states"]),
            params=dict(data["params"]),
            equations=data["equations"],
            param_ranges={k: tuple(v) for k, v in data.get("param_ranges", {}).items()},
            region={k: tuple(v) for k, v in data.get("region", {}).items()},
            description=data.get("description", ""),
        )
