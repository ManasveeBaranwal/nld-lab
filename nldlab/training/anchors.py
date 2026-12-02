"""Knowledge from the analysis engine, turned into training targets (BifNet losses).

* Equilibria: for sampled parameter values, the true equilibria x* (g(x*) = 0).
* Jacobians: the true linearisation at x*. A discrete map u + dt*g must match
  the time-dt flow, so its target is dg/du = (expm(dt*J) - I)/dt; a
  continuous model's target is J itself.
* Far field: the true dynamics at points outside the training region, which
  constrains the model where trajectory data never goes (the region where
  Kuptsov et al. found spurious fixed points).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..analysis.equilibria import find_equilibria
from ..data.generate import TrajectoryDataset, integrate_chunks
from ..systems.system import ODESystem


@dataclass
class Anchors:
    x_eq: np.ndarray       # (K, n)
    p_eq: np.ndarray       # (K, m)
    J_target: np.ndarray   # (K, n, n) target for dg/du
    x_far: np.ndarray      # (F, n)
    p_far: np.ndarray      # (F, m)
    g_far: np.ndarray      # (F, n) target for g

    def __repr__(self) -> str:
        return f"Anchors({len(self.x_eq)} equilibria, {len(self.x_far)} far-field points)"


def _param_vectors(system, dataset, Pv):
    names = list(system.params)
    base = system.param_dict(dataset.fixed_params)
    full = np.tile(system.param_vector(base), (len(Pv), 1))
    for j, k in enumerate(dataset.vary):
        full[:, names.index(k)] = Pv[:, j]
    return full


def make_anchors(
    system: ODESystem,
    dataset: TrajectoryDataset,
    discrete: bool,
    n_param_samples: int = 200,
    n_far: int = 4096,
    far_box: float = 2.0,
    seed: int = 0,
) -> Anchors:
    rng = np.random.default_rng(seed)
    ranges = dataset.meta.get("p_ranges", {})
    m = len(dataset.vary)

    def sample_p(k):
        if not m:
            return np.zeros((k, 0))
        return np.column_stack([rng.uniform(*ranges[v], k) for v in dataset.vary])

    # Equilibria and their Jacobians.
    Pv = sample_p(n_param_samples)
    Pfull = _param_vectors(system, dataset, Pv)
    xs, ps, Js = [], [], []
    for pv, pf in zip(Pv, Pfull):
        for eq in find_equilibria(system, pf, n_starts=20, seed=int(rng.integers(1 << 30))):
            J = system.jac(eq.x, pf)
            xs.append(eq.x)
            ps.append(pv)
            Js.append((expm(dataset.dt * J) - np.eye(system.n)) / dataset.dt if discrete else J)

    # Far field: points between the region box and a box far_box times larger.
    lo, hi = system.region_box()
    flo, fhi = system.region_box(far_box)
    far = np.empty((0, system.n))
    while len(far) < n_far:
        X = flo + (fhi - flo) * rng.random((2 * n_far, system.n))
        inside = np.all((X >= lo) & (X <= hi), axis=1)
        far = np.vstack([far, X[~inside]])
    far = far[:n_far]
    Pf = sample_p(n_far)
    Pff = _param_vectors(system, dataset, Pf)
    if discrete:
        # Step size from the stiffness at the far points themselves (they can be
        # much stiffer than the training region).
        idx = rng.choice(len(far), min(len(far), 400), replace=False)
        rad = max(float(np.max(np.abs(np.linalg.eigvals(system.jac(far[i], Pff[i]))))) for i in idx)
        sub = max(1, int(np.ceil(dataset.dt * rad / 0.2)))
        U = integrate_chunks(system, far, Pff, dataset.dt, 1, substeps=sub, device="numpy")
        g_far = (U[:, 1] - U[:, 0]) / dataset.dt
    else:
        g_far = np.stack([system.f(x, p) for x, p in zip(far, Pff)])
    ok = np.all(np.isfinite(g_far), axis=1) & (np.abs(g_far).max(axis=1) < 1e30)

    return Anchors(
        x_eq=np.array(xs, dtype=np.float32).reshape(-1, system.n),
        p_eq=np.array(ps, dtype=np.float32).reshape(-1, m),
        J_target=np.array(Js, dtype=np.float32).reshape(-1, system.n, system.n),
        x_far=far[ok].astype(np.float32),
        p_far=Pf[ok].astype(np.float32),
        g_far=g_far[ok].astype(np.float32),
    )
