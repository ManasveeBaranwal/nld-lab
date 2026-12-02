"""Neural models of dynamics with a shared interface.

Every model maps a state ``u`` (B, n) and the varied parameters ``p`` (B, m)
to the next state after ``dt``: ``step(u, p)``. Inputs are normalised with
statistics from the training data; outputs are in physical units.

Discrete maps (``discrete = True``) are written as ``u + dt * g(u, p)``:
  mlp_map    g is a plain MLP
  euler_map  g has the per-component structure of Kuptsov et al. (2026), Eq. (8)
  bifnet     g is an MLP whose layers are modulated by p (FiLM); trained with
             extra losses on equilibria, Jacobians and the far field
Continuous models (``discrete = False``) learn a vector field g and step it
with RK4:
  neural_ode g is an MLP
  sindy      g is a sparse polynomial (see sindy.py)

For a discrete map, fixed points satisfy g = 0, and stability is read from the
map multipliers eig(I + dt * dg/du), not from eig(dg/du) directly.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU, "softplus": nn.Softplus}


try:  # optional: torchdiffeq's solvers for continuous-time models; NLD-Lab's own RK4 otherwise
    from torchdiffeq import odeint as _odeint
except ImportError:  # pragma: no cover
    _odeint = None


class DynamicsModel(nn.Module):
    kind = "base"
    discrete = True

    def __init__(self, n_state: int, n_param: int, dt: float, **hparams):
        super().__init__()
        self.n_state, self.n_param, self.dt = int(n_state), int(n_param), float(dt)
        self.hparams = dict(hparams)
        self.register_buffer("u_mean", torch.zeros(n_state))
        self.register_buffer("u_std", torch.ones(n_state))
        self.register_buffer("p_mean", torch.zeros(n_param))
        self.register_buffer("p_std", torch.ones(n_param))
        self.register_buffer("g_scale", torch.ones(n_state))

    # ---------------------------------------------------------------- setup
    def set_normalization(self, U: np.ndarray, P: np.ndarray, center_u: bool = True):
        """Statistics from trajectory chunks U (N, L+1, n) and parameters P (N, m)."""
        flat = U.reshape(-1, U.shape[-1]).astype(np.float64)
        rate = ((U[:, 1:] - U[:, :-1]) / self.dt).reshape(-1, U.shape[-1]).astype(np.float64)
        dev = self.u_mean.device
        self.u_mean = torch.tensor(flat.mean(0) if center_u else np.zeros(flat.shape[1]), dtype=torch.float32, device=dev)
        self.u_std = torch.tensor(flat.std(0) + 1e-8, dtype=torch.float32, device=dev)
        if self.n_param:
            self.p_mean = torch.tensor(P.mean(0), dtype=torch.float32, device=dev)
            self.p_std = torch.tensor(P.std(0) + 1e-8, dtype=torch.float32, device=dev)
        self.g_scale = torch.tensor(rate.std(0) + 1e-8, dtype=torch.float32, device=dev)
        return self

    def nu(self, u):
        return (u - self.u_mean) / self.u_std

    def np_(self, p):
        return (p - self.p_mean) / self.p_std if self.n_param else p

    # ------------------------------------------------------------- dynamics
    def g(self, u, p):
        """Increment rate (maps) or vector field (continuous models), physical units."""
        raise NotImplementedError

    substeps = 1   # RK4 sub-steps per dt for continuous models

    def set_step(self, dt: float, substeps: int = 1):
        """Change the output step of a continuous model (e.g. to compare on coarser data)."""
        if self.discrete and dt != self.dt:
            raise ValueError("A discrete map is tied to the dt it was trained with.")
        self.dt, self.substeps = float(dt), int(substeps)
        return self

    def step(self, u, p):
        if self.discrete:
            return u + self.dt * self.g(u, p)
        h = self.dt / self.substeps
        solver = self.hparams.get("solver", "rk4")
        if _odeint is not None and solver != "nldlab-rk4":
            # torchdiffeq (Chen et al., NeurIPS 2018): fixed-step RK4 by default, or an adaptive
            # method such as "dopri5"; gradients flow through the solver steps.
            ts = torch.tensor([0.0, self.dt], dtype=u.dtype, device=u.device)
            opts = {"step_size": h} if solver in ("rk4", "euler", "midpoint", "explicit_adams", "implicit_adams") else None
            return _odeint(lambda t, y: self.g(y, p), u, ts, method=solver, options=opts)[-1]
        for _ in range(self.substeps):
            k1 = self.g(u, p)
            k2 = self.g(u + 0.5 * h * k1, p)
            k3 = self.g(u + 0.5 * h * k2, p)
            k4 = self.g(u + h * k3, p)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u

    def forward(self, u, p):
        return self.step(u, p)

    def rollout(self, u0, p, n_steps: int):
        out = [u0]
        u = u0
        for _ in range(n_steps):
            u = self.step(u, p)
            out.append(u)
        return torch.stack(out, dim=1)

    # ---------------------------------------------------------------- info
    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config(self) -> dict:
        return {"kind": self.kind, "n_state": self.n_state, "n_param": self.n_param, "dt": self.dt,
                "substeps": self.substeps, **self.hparams}

    def describe(self) -> str:
        hp = ", ".join(f"{k}={v}" for k, v in self.hparams.items())
        return f"{self.kind}({hp}) - {self.n_parameters} parameters"


def mlp(n_in, n_out, hidden, depth, act="tanh"):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), ACTIVATIONS[act]()]
        d = hidden
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class MLPMap(DynamicsModel):
    """u(n+1) = u(n) + dt * MLP(u, p)."""

    kind = "mlp_map"

    def __init__(self, n_state, n_param, dt, hidden=64, depth=2, act="tanh"):
        super().__init__(n_state, n_param, dt, hidden=hidden, depth=depth, act=act)
        self.net = mlp(n_state + n_param, n_state, hidden, depth, act)

    def g(self, u, p):
        return self.g_scale * self.net(torch.cat([self.nu(u), self.np_(p)], dim=-1))


class EulerMap(DynamicsModel):
    """Neural-network map of Kuptsov, Panyushev & Stankevich (2026), Eq. (8).

    u_i(n+1) = u_i(n) + dt * ( f( u_i a_i + c_i + g( u_{-i} A_i + p B_i + d_i ) ) b_i + gamma_i ),
    with f = g = tanh and N_h hidden units per component.
    """

    kind = "euler_map"

    def __init__(self, n_state, n_param, dt, n_hidden=100):
        super().__init__(n_state, n_param, dt, n_hidden=n_hidden)
        n, m, H = n_state, n_param, n_hidden
        s = 1.0 / math.sqrt(max(n + m, 1))
        self.a = nn.Parameter(torch.randn(n, H) * s)
        self.c = nn.Parameter(torch.zeros(n, H))
        self.A = nn.Parameter(torch.randn(n, max(n - 1, 0), H) * s)
        self.B = nn.Parameter(torch.randn(n, m, H) * s)
        self.d = nn.Parameter(torch.zeros(n, H))
        self.b = nn.Parameter(torch.randn(n, H) / math.sqrt(H))
        self.gamma = nn.Parameter(torch.zeros(n))
        others = [[j for j in range(n) if j != i] for i in range(n)]
        self.register_buffer("others", torch.tensor(others, dtype=torch.long).reshape(n, max(n - 1, 0)))

    def g(self, u, p):
        un, pn = self.nu(u), self.np_(p)
        u_not = un[:, self.others]                                   # (B, n, n-1)
        inner = torch.einsum("bnk,nkh->bnh", u_not, self.A) + self.d
        if self.n_param:
            inner = inner + torch.einsum("bm,nmh->bnh", pn, self.B)
        h = torch.tanh(un[:, :, None] * self.a + self.c + torch.tanh(inner))
        return self.g_scale * ((h * self.b).sum(-1) + self.gamma)


class NeuralODE(DynamicsModel):
    """du/dt = MLP(u, p), stepped with RK4 over dt."""

    kind = "neural_ode"
    discrete = False

    def __init__(self, n_state, n_param, dt, hidden=64, depth=2, act="tanh", solver="rk4"):
        super().__init__(n_state, n_param, dt, hidden=hidden, depth=depth, act=act, solver=solver)
        self.net = mlp(n_state + n_param, n_state, hidden, depth, act)

    def g(self, u, p):
        return self.g_scale * self.net(torch.cat([self.nu(u), self.np_(p)], dim=-1))


class BifNet(DynamicsModel):
    """u(n+1) = u(n) + dt * g(u, p), with g an MLP whose layers are modulated by p (FiLM).

    Each hidden layer computes tanh(gamma_l(p) * (W_l h + b_l) + beta_l(p)), so
    the dynamics change smoothly across parameter space. With ``odd=True`` the
    map is odd in u, g(-u, p) = -g(u, p), for systems with that symmetry.
    Trained with extra losses on equilibria, Jacobians and the far field (see
    nldlab.training).
    """

    kind = "bifnet"

    def __init__(self, n_state, n_param, dt, hidden=64, depth=3, film_hidden=32, odd=False):
        super().__init__(n_state, n_param, dt, hidden=hidden, depth=depth, film_hidden=film_hidden, odd=odd)
        self.odd = bool(odd)
        self.inp = nn.Linear(n_state, hidden)
        self.hid = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(depth - 1)])
        self.out = nn.Linear(hidden, n_state)
        if n_param:
            self.film = nn.Sequential(nn.Linear(n_param, film_hidden), nn.Tanh(), nn.Linear(film_hidden, 2 * hidden * depth))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.depth, self.hidden = depth, hidden

    def set_normalization(self, U, P, center_u=True):
        return super().set_normalization(U, P, center_u=not self.odd and center_u)

    def _h(self, un, pn):
        B = un.shape[0]
        if self.n_param:
            mod = self.film(pn).view(B, self.depth, 2, self.hidden)
            scale, shift = 1.0 + mod[:, :, 0], mod[:, :, 1]
        else:
            scale = torch.ones(B, self.depth, self.hidden, device=un.device)
            shift = torch.zeros_like(scale)
        h = torch.tanh(scale[:, 0] * self.inp(un) + shift[:, 0])
        for l, layer in enumerate(self.hid, start=1):
            h = torch.tanh(scale[:, l] * layer(h) + shift[:, l])
        return self.out(h)

    def g(self, u, p):
        un, pn = self.nu(u), self.np_(p)
        raw = 0.5 * (self._h(un, pn) - self._h(-un, pn)) if self.odd else self._h(un, pn)
        return self.g_scale * raw
