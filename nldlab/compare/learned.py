"""Trained models as systems the analysis engine can study.

:class:`LearnedSystem` wraps a trained model so that every analysis written for
the true equations (equilibria, continuation, Hopf and fold detection,
codimension-2 points, cycles) runs unchanged on the model:

* derivatives (Jacobian, parameter derivatives, second and third derivative
  tensors) come from automatic differentiation in float64;
* a discrete map u + dt*g is analysed as a map: fixed points are g = 0, and
  stability uses the multipliers mu = eig(I + dt*dg/du), reported to the engine
  as log(mu)/dt so that Re < 0 still means stable. A Hopf point reported for a
  map is therefore a Neimark-Sacker point, and its criticality uses the map
  formula (``neimark_sacker_coefficient``);
* cycles (invariant circles of a map) are found with a return map that
  iterates the model itself, vectorised over many starting radii.

SINDy models are better analysed exactly through ``model.to_system()``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import torch
from torch.func import jacfwd, jacrev, vmap

from ..models.nets import DynamicsModel
from ..systems.system import ODESystem


class LearnedSystem:
    def __init__(self, model: DynamicsModel, template: ODESystem, vary, name: str | None = None):
        self.model = copy.deepcopy(model).cpu().double().eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.template = template
        self.vary = list(vary)
        if len(self.vary) != model.n_param:
            raise ValueError(f"Model takes {model.n_param} parameters but vary={self.vary}")
        self.name = name or f"learned_{model.kind}"
        self.kind = model.kind
        self.states = list(template.states)
        self.params = {k: float(template.params[k]) for k in self.vary}
        self.param_ranges = {k: tuple(template.param_ranges[k]) for k in self.vary if k in template.param_ranges}
        self.region = dict(template.region)
        self.discrete = bool(model.discrete)
        self.dt = float(model.dt)
        self.known = {}
        self.description = f"Learned {model.kind} of {template.name}"

        def g1(x, p):
            return self.model.g(x[None], p[None])[0]

        self._g1 = g1
        self._jx = jacrev(g1, argnums=0)
        self._jp = jacrev(g1, argnums=1)
        self._hess = jacfwd(self._jx, argnums=0)
        self._third = jacfwd(self._hess, argnums=0)
        self._jx_batch = vmap(self._jx)

    # ------------------------------------------------------- ODESystem API
    @property
    def n(self) -> int:
        return len(self.states)

    @property
    def param_names(self) -> list[str]:
        return list(self.params)

    def param_vector(self, params=None) -> np.ndarray:
        if params is None:
            return np.array(list(self.params.values()), dtype=float)
        if isinstance(params, Mapping):
            unknown = set(params) - set(self.params)
            if unknown:
                raise KeyError(f"Unknown parameters {sorted(unknown)} (the model takes {self.vary})")
            return np.array([float(params.get(k, v)) for k, v in self.params.items()])
        vec = np.asarray(params, dtype=float)
        if vec.shape != (len(self.params),):
            raise ValueError(f"Expected {len(self.params)} parameter values")
        return vec

    def param_dict(self, params=None, **overrides) -> dict[str, float]:
        out = dict(zip(self.params, self.param_vector(params).tolist()))
        for k, v in overrides.items():
            if k not in out:
                raise KeyError(f"Unknown parameter '{k}'")
            out[k] = float(v)
        return out

    region_box = ODESystem.region_box

    def _t(self, a):
        return torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)

    def f(self, x, params=None) -> np.ndarray:
        """g(x, p): the vector field (continuous models) or increment rate (maps)."""
        x = np.asarray(x, dtype=float)
        X = x.reshape(self.n, -1).T
        P = np.tile(self.param_vector(params), (X.shape[0], 1))
        with torch.no_grad():
            out = self.model.g(self._t(X), self._t(P)).numpy().T
        return out.reshape(x.shape)

    def rhs(self, x, pvec):
        return self.f(np.asarray(x, dtype=float), pvec).tolist()

    def jac(self, x, params=None) -> np.ndarray:
        return self._jx(self._t(x), self._t(self.param_vector(params))).numpy()

    def dfdp(self, x, params, name: str) -> np.ndarray:
        J = self._jp(self._t(x), self._t(self.param_vector(params))).numpy()
        return J[:, self.vary.index(name)]

    def hessian(self, x, params=None) -> np.ndarray:
        return self._hess(self._t(x), self._t(self.param_vector(params))).numpy()

    def third_derivative(self, x, params=None) -> np.ndarray:
        return self._third(self._t(x), self._t(self.param_vector(params))).numpy()

    def B(self, x, params, u, v):
        return np.einsum("ijk,j,k->i", self.hessian(x, params), u, v)

    def C(self, x, params, u, v, w):
        return np.einsum("ijkl,j,k,l->i", self.third_derivative(x, params), u, v, w)

    def stability_eigenvalues(self, x, params=None) -> np.ndarray:
        J = self.jac(x, params)
        if not self.discrete:
            return np.linalg.eigvals(J)
        mu = np.linalg.eigvals(np.eye(self.n) + self.dt * J).astype(complex)
        return np.log(mu) / self.dt

    def multipliers(self, x, params=None) -> np.ndarray:
        """Map multipliers eig(dF/du); for continuous models, those of the time-dt flow."""
        if self.discrete:
            return np.linalg.eigvals(np.eye(self.n) + self.dt * self.jac(x, params))
        return np.exp(self.dt * np.linalg.eigvals(self.jac(x, params)))

    # ---------------------------------------------------- batched helpers
    def solve_many(self, starts: np.ndarray, params=None, iters: int = 40) -> np.ndarray:
        """Damped Newton on g = 0 from many starting points at once."""
        X = self._t(starts)
        p = self._t(self.param_vector(params))
        P = p.expand(len(X), -1)
        lo, hi = self.region_box(3.0)
        lo, hi = self._t(lo), self._t(hi)
        with torch.no_grad():
            for _ in range(iters):
                G = self.model.g(X, P)
                J = self._jx_batch(X, P)
                try:
                    dX = torch.linalg.solve(J, -G.unsqueeze(-1)).squeeze(-1)
                except RuntimeError:
                    dX = torch.linalg.lstsq(J, -G.unsqueeze(-1)).solution.squeeze(-1)
                dX = torch.nan_to_num(dX, nan=0.0, posinf=0.0, neginf=0.0)
                scale = torch.clamp(dX.abs().max(dim=1).values / (0.5 * (hi - lo).max()), min=1.0)
                X = torch.clamp(X + dX / scale[:, None], lo, hi)
        return X.numpy()

    def step_batch(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return self.model.step(X, P)

    def make_return_map(self, params=None, center=None, ray=(1.0, 0.0)):
        if center is not None:
            # Centre the ray on the model's own fixed point near the given centre, if it has one.
            from ..analysis.equilibria import newton
            lo, hi = self.region_box()
            x, ok = newton(self, center, params)
            if ok and np.linalg.norm((x - np.asarray(center, float)) / (hi - lo)) < 0.1:
                center = x
        return MapReturnMap(self, params, center, ray)


class MapReturnMap:
    """Return map on a ray from ``center``, by iterating the model's step.

    Each starting radius is iterated until it has turned once around the
    centre; the crossing of the ray is located by cubic interpolation in the
    accumulated angle. Works for maps and, via their RK4 step, continuous models.
    """

    def __init__(self, system: LearnedSystem, params=None, center=None, ray=(1.0, 0.0), r_escape=None):
        from ..analysis.cycles import default_center

        self.system = system
        self.params = system.param_dict(params)
        self.P = torch.as_tensor(system.param_vector(params), dtype=torch.float64)
        if center is None:
            center = default_center(system, params)
        self.c = np.asarray(center, dtype=float)
        e = np.asarray(ray, dtype=float)
        self.e = e / np.linalg.norm(e)
        lo, hi = system.region_box()
        self.r_escape = r_escape if r_escape is not None else 10 * float(np.linalg.norm(hi - lo))
        mu = system.multipliers(self.c, params)
        th = float(np.max(np.abs(np.angle(mu))))
        self.max_steps = int(min(20000, 4 * 2 * np.pi / th + 50)) if th > 1e-6 else 20000

    def batch(self, rs, record: bool = False):
        """P(r) for many r at once. Returns (P, period[, trajectories])."""
        rs = np.atleast_1d(np.asarray(rs, dtype=float))
        k = len(rs)
        c = torch.as_tensor(self.c, dtype=torch.float64)
        e = torch.as_tensor(self.e, dtype=torch.float64)
        Z = c + torch.as_tensor(rs, dtype=torch.float64)[:, None] * e
        P = self.P.expand(k, -1)
        hist_a = [torch.zeros(k, dtype=torch.float64)]
        hist_z = [Z.clone()]
        acc = torch.zeros(k, dtype=torch.float64)
        out_r = np.full(k, np.nan)
        out_T = np.full(k, np.nan)
        done = np.zeros(k, dtype=bool)
        traj = [Z.numpy().copy()] if record else None
        with torch.no_grad():
            for step in range(1, self.max_steps + 1):
                Zn = self.system.step_batch(Z, P)
                d0, d1 = Z - c, Zn - c
                cross = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
                dot = (d0 * d1).sum(1)
                acc = acc + torch.atan2(cross, dot)
                Z = Zn
                hist_a.append(acc.clone())
                hist_z.append(Z.clone())
                hist_a, hist_z = hist_a[-4:], hist_z[-4:]
                if record:
                    traj.append(Z.numpy().copy())
                bad = ~torch.isfinite(Z).all(1) | ((Z - c).norm(dim=1) > self.r_escape)
                newly = (acc.abs() >= 2 * np.pi).numpy() & ~done & ~bad.numpy()
                for i in np.flatnonzero(newly):
                    a = torch.stack([h[i] for h in hist_a]).numpy()
                    z = torch.stack([h[i] for h in hist_z]).numpy()
                    target = 2 * np.pi * np.sign(a[-1])
                    zc = _lagrange(a, z, target)
                    frac = (target - a[-2]) / (a[-1] - a[-2])
                    out_r[i] = float((zc - self.c) @ self.e)
                    out_T[i] = (step - 1 + frac) * self.system.dt
                done |= newly
                esc = bad.numpy() & ~done
                out_r[esc] = np.inf
                done |= esc
                if done.all():
                    break
        return (out_r, out_T, np.array(traj)) if record else (out_r, out_T)

    def __call__(self, r: float, dense: bool = False):
        Pr, T = self.batch([r])
        return float(Pr[0]), float(T[0])

    def D(self, r: float) -> float:
        return self(r)[0] - r

    def profile(self, r: float):
        Pr, T, traj = self.batch([r], record=True)
        n_steps = int(np.ceil(T[0] / self.system.dt)) + 1 if np.isfinite(T[0]) else traj.shape[0]
        pts = traj[:n_steps, 0, :]
        return float(T[0]), pts.min(axis=0), pts.max(axis=0)


def _lagrange(a: np.ndarray, z: np.ndarray, t: float) -> np.ndarray:
    """Cubic Lagrange interpolation of points z (4, d) at nodes a (4,) evaluated at t."""
    w = np.ones(len(a))
    for j in range(len(a)):
        for m in range(len(a)):
            if m != j:
                w[j] *= (t - a[m]) / (a[j] - a[m])
    return w @ z


def as_system(model: DynamicsModel, template: ODESystem, vary, name: str | None = None):
    """The analysable form of a trained model: exact equations for SINDy, a LearnedSystem otherwise."""
    if model.kind == "sindy":
        ranges = {k: template.param_ranges[k] for k in vary if k in template.param_ranges}
        return model.to_system(name=name or "learned_sindy", param_ranges=ranges, region=dict(template.region))
    return LearnedSystem(model, template, vary, name=name)


@dataclass
class RunRef:
    """A picklable pointer to a trained model in the registry, loaded where it is needed (in a worker process)."""
    root: str
    run_id: int
    system: dict          # the template system, as ODESystem.to_dict()
    vary: list
    name: str

    def load(self):
        from ..registry import Registry
        from ..systems import ODESystem
        return as_system(Registry(self.root).load_model(self.run_id), ODESystem.from_dict(self.system), self.vary,
                         name=self.name)
