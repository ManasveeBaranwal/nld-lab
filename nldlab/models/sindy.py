"""Sparse identification of nonlinear dynamics (SINDy) with parameters as inputs.

Fits du/dt = Theta(u, p) Xi, where Theta holds all monomials of the states and
varied parameters up to ``degree``, by sequentially thresholded least squares
(Brunton, Proctor & Kutz, PNAS 113, 3932 (2016)).

Two fitting back ends give the same model:

* ``backend="pysindy"`` (default when PySINDy is installed) uses the PySINDy
  library (Kaptanoglu et al., JOSS 7, 3994 (2022)): a polynomial library over
  the states and the (centred, scaled) parameters, with the STLSQ optimiser
  on derivatives from fourth-order central differences.
* ``backend="nldlab"`` is NLD-Lab's own integral-form STRidge, which needs no
  extra package.

The result is a set of explicit equations: ``to_system()`` returns an
:class:`ODESystem` that the analysis engine can study exactly like the true one.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import sympy as sp
import torch

from ..systems.system import ODESystem
from .nets import DynamicsModel


def monomial_exponents(n_vars: int, degree: int) -> list[tuple[int, ...]]:
    out = []
    for d in range(degree + 1):
        for combo in combinations_with_replacement(range(n_vars), d):
            e = [0] * n_vars
            for i in combo:
                e[i] += 1
            out.append(tuple(e))
    return out


def _monomials(Z: np.ndarray, E: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """All monomials Z^E for rows of Z (rows, vars) -> (rows, terms), by repeated products."""
    deg = int(E.max()) if E.size else 0
    out = np.empty((len(Z), len(E)))
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]
        powers = np.ones((deg + 1,) + z.shape)          # powers[k] = z**k
        for k in range(1, deg + 1):
            powers[k] = powers[k - 1] * z
        block = np.ones((len(z), len(E)))
        for v in range(Z.shape[1]):
            block *= powers[E[:, v], :, v].T
        out[s:s + chunk] = block
    return out


def _terms(expr):
    poly = sp.Poly(expr, *sorted(expr.free_symbols, key=lambda t: t.name)) if expr.free_symbols else None
    if poly is None:
        return [sp.Integer(1)], [float(expr)]
    mons, coefs = [], []
    for powers, c in poly.terms():
        mons.append(sp.Mul(*[g ** k for g, k in zip(poly.gens, powers)]))
        coefs.append(float(c))
    return mons, coefs


def central_derivative(U: np.ndarray, dt: float):
    """Fourth-order central differences. U (N, L+1, n) -> (states, derivatives) at interior points."""
    if U.shape[1] < 5:
        d = (U[:, 2:] - U[:, :-2]) / (2 * dt)
        return U[:, 1:-1], d
    d = (-U[:, 4:] + 8 * U[:, 3:-1] - 8 * U[:, 1:-3] + U[:, :-4]) / (12 * dt)
    return U[:, 2:-2], d


def _fit_pysindy(U: np.ndarray, Pr: np.ndarray, dt: float, E: np.ndarray, hp: dict, seed: int) -> np.ndarray:
    """Coefficients (terms, n) in NLD-Lab's monomial order, fitted by PySINDy.

    The parameters enter as constant control inputs, so PySINDy's polynomial
    library over [states, inputs] is exactly the library Theta(u, p).
    Thresholding is relative: with normalised columns, a term is dropped when
    its contribution is below ``threshold`` times the size of the derivative.
    """
    import pysindy as ps  # optional dependency; ImportError falls back to NLD-Lab's fit

    N, L1, n = U.shape
    rng = np.random.default_rng(seed)
    # Derivatives by fourth-order central differences on every chunk at once (vectorised), then
    # one stacked data set: PySINDy builds the library and runs STLSQ on it.
    X, D = central_derivative(U, dt)
    k = X.shape[1]
    Xf, Df = X.reshape(-1, n), D.reshape(-1, n)
    Pf = np.repeat(Pr, k, axis=0)
    pick = np.sort(rng.choice(len(Xf), min(len(Xf), int(hp.get("max_rows", 200_000))), replace=False))
    Xf, Df, Pf = Xf[pick], Df[pick], Pf[pick]
    dnorm = np.sqrt((Df ** 2).sum(axis=0))
    degree = int(E.sum(axis=1).max()) if len(E) else 1
    opt = ps.STLSQ(threshold=float(hp.get("threshold", 1e-3)) * float(dnorm.min()),
                   alpha=float(hp.get("ridge", 1e-6)), normalize_columns=True, max_iter=20, unbias=True)
    model = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=degree), optimizer=opt)
    model.fit(Xf, t=dt, x_dot=Df, u=Pf if Pf.shape[1] else None)
    powers = np.asarray(model.feature_library.powers_)
    coef = np.asarray(model.coefficients())                      # (n, features)
    where = {tuple(int(v) for v in e): k for k, e in enumerate(E)}
    Xi = np.zeros((len(E), n))
    for j, pw in enumerate(powers):
        k = where.get(tuple(int(v) for v in pw))
        if k is not None:
            Xi[k] = coef[:, j]
    return Xi


class SINDy(DynamicsModel):
    kind = "sindy"
    discrete = False

    def __init__(self, n_state, n_param, dt, degree=3, threshold=1e-3, ridge=1e-6, max_rows=200_000,
                 state_names=None, param_names=None, backend="auto"):
        super().__init__(n_state, n_param, dt, degree=degree, threshold=threshold, ridge=ridge,
                         max_rows=max_rows, state_names=state_names, param_names=param_names, backend=backend)
        exps = monomial_exponents(n_state + n_param, degree)
        self.register_buffer("exponents", torch.tensor(exps, dtype=torch.float32))
        self.register_buffer("coef", torch.zeros(len(exps), n_state))
        # The library uses centred, scaled parameters (p - pc) / ps for conditioning;
        # equations() converts back to physical parameters exactly.
        self.register_buffer("pc", torch.zeros(n_param))
        self.register_buffer("ps", torch.ones(n_param))
        self.state_names = state_names or [f"x{i}" for i in range(n_state)]
        self.param_names = param_names or [f"p{i}" for i in range(n_param)]

    @property
    def n_parameters(self) -> int:
        return int((self.coef != 0).sum())

    def library(self, z: torch.Tensor) -> torch.Tensor:
        """All monomials of z (B, n+m): (B, n_terms)."""
        return torch.prod(z[:, None, :] ** self.exponents[None], dim=-1)

    def g(self, u, p):
        return self.library(torch.cat([u, (p - self.pc) / self.ps], dim=-1)) @ self.coef

    def fit(self, U: np.ndarray, P: np.ndarray, seed: int = 0, iters: int = 10, form: str = "integral") -> "SINDy":
        """Fit from trajectory chunks U (N, L+1, n) and parameters P (N, m).

        ``form="integral"`` (default) fits u(t+4dt) - u(t) = integral of Theta Xi
        by Simpson's rule, which is several times more accurate than
        differentiating the data when the dynamics are fast relative to dt.
        ``form="derivative"`` uses fourth-order central differences.
        """
        U = U.astype(np.float64)
        N, L1, n = U.shape
        E = self.exponents.cpu().numpy().astype(int)
        P64 = P.astype(np.float64)
        if self.n_param:
            lo, hi = P64.min(axis=0), P64.max(axis=0)
            pc, ps = (lo + hi) / 2, np.where(hi > lo, (hi - lo) / 2, 1.0)
        else:
            pc, ps = np.zeros(0), np.ones(0)
        self.pc = torch.tensor(pc, dtype=torch.float32, device=self.coef.device)
        self.ps = torch.tensor(ps, dtype=torch.float32, device=self.coef.device)
        self._pc64, self._ps64 = pc, ps
        Pr = (P64 - pc) / ps

        def theta(X, Pw):
            return _monomials(np.concatenate([X, Pw], axis=1), E)

        backend = self.hparams.get("backend", "auto")
        if backend in ("auto", "pysindy") and L1 >= 5:
            try:
                Xi = _fit_pysindy(U, Pr, self.dt, E, self.hparams, seed)
            except ImportError:
                if backend == "pysindy":
                    raise
            else:
                self.fitted_with = "pysindy"
                self.coef = torch.tensor(Xi, dtype=torch.float32, device=self.coef.device)
                self._coef64 = Xi
                return self
        self.fitted_with = "nldlab"

        rng = np.random.default_rng(seed)
        if form == "integral" and L1 >= 5:
            starts = np.arange(L1 - 4)
            rows = N * len(starts)
            pick = rng.choice(rows, min(rows, self.hparams["max_rows"]), replace=False)
            ci, si = pick // len(starts), starts[pick % len(starts)]
            w = np.array([1, 4, 2, 4, 1]) * self.dt / 3
            Theta = sum(w[k] * theta(U[ci, si + k], Pr[ci]) for k in range(5))
            D = U[ci, si + 4] - U[ci, si]
        else:
            X, Dd = central_derivative(U, self.dt)
            k = X.shape[1]
            Xf, Df = X.reshape(-1, n), Dd.reshape(-1, n)
            Pf = np.repeat(Pr, k, axis=0)
            pick = rng.choice(len(Xf), min(len(Xf), self.hparams["max_rows"]), replace=False)
            Theta, D = theta(Xf[pick], Pf[pick]), Df[pick]

        scale = Theta.std(axis=0)
        mean_abs = np.abs(Theta).mean(axis=0)
        const = scale <= 1e-9 * np.maximum(mean_abs, 1e-300)     # constant column (up to rounding)
        scale[const] = mean_abs[const]
        scale[scale == 0] = 1.0
        Ts = Theta / scale
        thr = self.hparams["threshold"]
        alpha = self.hparams.get("ridge", 1e-6) * len(Ts)
        G = Ts.T @ Ts                      # Gram matrix, computed once
        B = Ts.T @ D
        Xi = np.zeros((Theta.shape[1], n))
        for i in range(n):
            target_std = D[:, i].std()
            tol = thr * target_std
            active = np.ones(Theta.shape[1], dtype=bool)
            xi = np.zeros(Theta.shape[1])
            for _ in range(iters):
                # Sequentially thresholded ridge regression (STRidge) on unit-scaled columns.
                Ga = G[np.ix_(active, active)]
                sol = np.linalg.solve(Ga + alpha * np.eye(Ga.shape[0]), B[active, i])
                xi[:] = 0
                xi[active] = sol
                # Keep a term only if its contribution is not negligible next to the signal.
                new_active = np.abs(xi) > tol
                if np.array_equal(new_active, active) or not new_active.any():
                    break
                active = new_active
            if active.any():
                Ga = G[np.ix_(active, active)]
                xi[:] = 0
                xi[active] = np.linalg.lstsq(Ga, B[active, i], rcond=None)[0]   # unbiased refit
            Xi[:, i] = xi / scale
        self.coef = torch.tensor(Xi, dtype=torch.float32, device=self.coef.device)
        self._coef64 = Xi
        return self

    def equations(self, tol: float = 0.0, digits: int = 8) -> list[sp.Expr]:
        """Discovered right-hand sides in physical states and parameters."""
        xs = [sp.Symbol(s, real=True) for s in self.state_names]
        ps_ = [sp.Symbol(s, real=True) for s in self.param_names]
        pc = getattr(self, "_pc64", self.pc.cpu().numpy().astype(np.float64))
        pscale = getattr(self, "_ps64", self.ps.cpu().numpy().astype(np.float64))
        phat = [(p - sp.Float(float(c), 17)) / sp.Float(float(sc), 17) for p, c, sc in zip(ps_, pc, pscale)]
        variables = xs + phat
        Xi = getattr(self, "_coef64", self.coef.cpu().numpy().astype(np.float64))
        E = self.exponents.cpu().numpy().astype(int)
        out = []
        for i in range(self.n_state):
            expr = sp.Integer(0)
            for c, e in zip(Xi[:, i], E):
                if c != 0:
                    term = sp.Float(float(c), 17)
                    for v, k in zip(variables, e):
                        term *= v ** int(k)
                    expr += term
            expr = sp.expand(expr)
            # Drop round-off left over from converting centred parameters back.
            cleaned = sum((sp.Float(float(cf), digits) * mon for mon, cf in
                           zip(*_terms(expr)) if abs(float(cf)) > max(tol, 1e-9)), sp.Integer(0))
            out.append(cleaned)
        return out

    def to_system(self, name: str = "sindy_model", fixed: dict | None = None, **kwargs) -> ODESystem:
        """The discovered equations as an ODESystem with the varied parameters as parameters."""
        eqs = [sp.sstr(e) if e != 0 else "0" for e in self.equations()]
        params = {k: float((fixed or {}).get(k, 0.0)) for k in self.param_names}
        return ODESystem(name=name, states=list(self.state_names), params=params, equations=eqs, **kwargs)
