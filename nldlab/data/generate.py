"""Training data: short trajectory chunks sampled from a known ODE system.

Follows Kuptsov, Panyushev & Stankevich (2026): pick random parameter values
in a box and random initial conditions in the region of interest, integrate a
short chunk of ``chunk_len`` steps of size ``dt``, and record it. Attractors
are never shown explicitly unless a transient is integrated first.

Sampling strategies (their Table IV):
  uniform      initial conditions uniform in the region          ("Sample 1")
  exclude_box  uniform in the region minus an excluded box       ("Sample 2")
  boundary     on the boundary of the region, usually with a
               transient so recorded chunks lie near attractors  ("Sample 3")

Integration is RK4 with sub-steps small enough to be stable (see
``nldlab.analysis.basins.suggest_dt``), on the GPU when torch and CUDA are
available.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..analysis.basins import _f_batch, suggest_dt
from ..systems.system import ODESystem

SAMPLINGS = ("uniform", "exclude_box", "boundary")


@dataclass
class TrajectoryDataset:
    """Trajectory chunks U (N, L+1, n) with the varied parameter values P (N, m)."""

    system: str
    states: list[str]
    vary: list[str]
    fixed_params: dict[str, float]
    dt: float
    U: np.ndarray
    P: np.ndarray
    sampling: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n_chunks(self) -> int:
        return self.U.shape[0]

    @property
    def chunk_len(self) -> int:
        return self.U.shape[1] - 1

    def __repr__(self) -> str:
        return (f"TrajectoryDataset({self.system}: {self.n_chunks} chunks x {self.chunk_len} steps, dt={self.dt}, "
                f"vary={self.vary}, sampling={self.sampling.get('kind')})")

    def pairs(self):
        """One-step pairs: X (N*L, n), P (N*L, m), Y (N*L, n)."""
        N, L1, n = self.U.shape
        X = self.U[:, :-1].reshape(-1, n)
        Y = self.U[:, 1:].reshape(-1, n)
        P = np.repeat(self.P, L1 - 1, axis=0)
        return X, P, Y

    def windows(self, k: int):
        """All length-(k+1) windows: W (M, k+1, n) and their parameters (M, m)."""
        N, L1, n = self.U.shape
        if k >= L1:
            raise ValueError(f"Rollout of {k} steps needs chunks longer than {L1 - 1} steps.")
        W = np.stack([self.U[:, s:s + k + 1] for s in range(L1 - k)], axis=1).reshape(-1, k + 1, n)
        P = np.repeat(self.P, L1 - k, axis=0)
        return W, P

    def split(self, val_frac: float = 0.2, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(self.n_chunks)
        n_val = int(round(val_frac * self.n_chunks))
        return self._subset(idx[n_val:]), self._subset(idx[:n_val])

    def _subset(self, idx):
        return TrajectoryDataset(self.system, self.states, self.vary, self.fixed_params, self.dt,
                                 self.U[idx], self.P[idx], self.sampling, dict(self.meta))

    def save(self, path) -> Path:
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, U=self.U, P=self.P)
        info = {k: getattr(self, k) for k in ("system", "states", "vary", "fixed_params", "dt", "sampling", "meta")}
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))
        return path

    @classmethod
    def load(cls, path) -> "TrajectoryDataset":
        path = Path(path).with_suffix(".npz")
        with np.load(path, allow_pickle=False) as npz:   # close the file (Windows keeps open files locked)
            U, P = np.array(npz["U"]), np.array(npz["P"])
        info = json.loads(path.with_suffix(".json").read_text())
        return cls(U=U, P=P, **info)


def _box(system: ODESystem, region=None):
    lo, hi = system.region_box()
    if region:
        for k, (a, b) in region.items():
            i = system.states.index(k)
            lo[i], hi[i] = a, b
    return lo, hi


def sample_initial_conditions(system: ODESystem, n: int, kind: str = "uniform", region=None, exclude=None, rng=None):
    """Initial conditions (n, dim) by one of the sampling strategies."""
    rng = np.random.default_rng() if rng is None else rng
    lo, hi = _box(system, region)
    d = system.n
    if kind == "uniform":
        return lo + (hi - lo) * rng.random((n, d))
    if kind == "exclude_box":
        if not exclude:
            raise ValueError("exclude_box sampling needs exclude={state: (lo, hi), ...}")
        elo, ehi = lo.copy(), hi.copy()
        for k, (a, b) in exclude.items():
            i = system.states.index(k)
            elo[i], ehi[i] = a, b
        out = np.empty((0, d))
        while len(out) < n:
            X = lo + (hi - lo) * rng.random((2 * (n - len(out)) + 16, d))
            inside = np.all((X >= elo) & (X <= ehi), axis=1)
            out = np.vstack([out, X[~inside]])
        return out[:n]
    if kind == "boundary":
        X = lo + (hi - lo) * rng.random((n, d))
        face = rng.integers(0, d, n)
        side = rng.integers(0, 2, n)
        X[np.arange(n), face] = np.where(side == 0, lo[face], hi[face])
        return X
    raise ValueError(f"Unknown sampling '{kind}'. Use one of {SAMPLINGS}.")


def _rk4_numpy(system, X, P, h, steps):
    for _ in range(steps):
        k1 = _f_batch(system, X, P)
        k2 = _f_batch(system, X + 0.5 * h * k1, P)
        k3 = _f_batch(system, X + 0.5 * h * k2, P)
        k4 = _f_batch(system, X + h * k3, P)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def _rk4_torch(system, X, P, h, steps):
    f = system.f_torch
    for _ in range(steps):
        k1 = f(X, P)
        k2 = f(X + 0.5 * h * k1, P)
        k3 = f(X + 0.5 * h * k2, P)
        k4 = f(X + h * k3, P)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def integrate_chunks(system: ODESystem, X0, Pfull, dt: float, n_steps: int, transient: float = 0.0,
                     substeps: int | None = None, device: str = "auto", batch: int = 200_000):
    """Integrate many trajectories and record every ``dt``.

    X0: (N, n) initial conditions. Pfull: (N, m_all) full parameter vectors.
    Returns U (N, n_steps+1, n) as float64, with NaN rows for blown-up runs.
    """
    if substeps is None:
        # Training data must be accurate, not just stable: keep h*|eigenvalue| <= 0.2,
        # where the RK4 local error is about (0.2)^5/120 ~ 3e-6 per step.
        h_max = suggest_dt(system, Pfull, safety=0.2)
        substeps = max(1, int(np.ceil(dt / h_max)))
    h = dt / substeps
    n_tr = int(round(transient / dt))
    # "auto": the GPU if torch sees one, otherwise NumPy. "cpu"/"cuda": torch on that device.
    dev = None
    if device != "numpy":
        try:
            import torch
            if device == "auto":
                dev = "cuda" if torch.cuda.is_available() else None
            else:
                dev = device
        except ImportError:
            dev = None
    use_torch = dev is not None

    N, n = X0.shape
    U = np.empty((N, n_steps + 1, n))
    for s in range(0, N, batch):
        Xb, Pb = X0[s:s + batch].T, Pfull[s:s + batch].T
        if use_torch:
            import torch
            Xt = torch.as_tensor(Xb, dtype=torch.float64, device=dev)
            Pt = torch.as_tensor(Pb, dtype=torch.float64, device=dev)
            for _ in range(n_tr):
                Xt = _rk4_torch(system, Xt, Pt, h, substeps)
            out = [Xt.T.cpu().numpy()]
            for _ in range(n_steps):
                Xt = _rk4_torch(system, Xt, Pt, h, substeps)
                out.append(Xt.T.cpu().numpy())
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                for _ in range(n_tr):
                    Xb = _rk4_numpy(system, Xb, Pb, h, substeps)
                out = [Xb.T.copy()]
                for _ in range(n_steps):
                    Xb = _rk4_numpy(system, Xb, Pb, h, substeps)
                    out.append(Xb.T.copy())
        U[s:s + batch] = np.stack(out, axis=1)
    return U


def generate_dataset(
    system: ODESystem,
    vary: list[str],
    n_chunks: int = 100_000,
    chunk_len: int = 10,
    dt: float = 0.01,
    sampling: str = "uniform",
    p_ranges: dict | None = None,
    fixed: dict | None = None,
    region: dict | None = None,
    exclude: dict | None = None,
    transient: float = 0.0,
    seed: int = 0,
    device: str = "auto",
    param_sampling: str = "uniform",
) -> TrajectoryDataset:
    """Generate trajectory chunks with random parameters and initial conditions.

    ``vary``: parameters drawn uniformly from ``p_ranges`` (default: the
    system's ranges); they become model inputs. Other parameters are fixed at
    ``fixed`` or the system defaults. Chunks that blow up are dropped.
    """
    rng = np.random.default_rng(seed)
    base = system.param_dict(fixed)
    names = list(system.params)
    p_ranges = {k: (p_ranges or {}).get(k, system.param_ranges.get(k)) for k in vary}
    for k, r in p_ranges.items():
        if r is None:
            raise ValueError(f"No range for parameter '{k}'.")
    shares = None
    if param_sampling == "balanced" and vary:
        # every region of the parameter plane (number and stability of equilibria) gets a fair share of the data
        from ..analysis.firstlook import balanced_parameters, region_map_for
        pmap = region_map_for(system, list(vary), p_ranges)
        Pv, shares = balanced_parameters(pmap, n_chunks, rng)
    elif vary:
        Pv = np.column_stack([rng.uniform(*p_ranges[k], n_chunks) for k in vary])
    else:
        Pv = np.zeros((n_chunks, 0))
    Pfull = np.tile(system.param_vector(base), (n_chunks, 1))
    for j, k in enumerate(vary):
        Pfull[:, names.index(k)] = Pv[:, j]
    X0 = sample_initial_conditions(system, n_chunks, sampling, region, exclude, rng)
    U = integrate_chunks(system, X0, Pfull, dt, chunk_len, transient, device=device)

    lo, hi = _box(system, region)
    r_escape = 10 * float(np.linalg.norm(hi - lo))
    ok = np.all(np.isfinite(U), axis=(1, 2)) & (np.abs(U).max(axis=(1, 2)) < r_escape)
    return TrajectoryDataset(
        system=system.name,
        states=list(system.states),
        vary=list(vary),
        fixed_params={k: v for k, v in base.items() if k not in vary},
        dt=float(dt),
        U=U[ok].astype(np.float32),
        P=Pv[ok].astype(np.float32),
        sampling={"kind": sampling, "region": {k: list(v) for k, v in (region or {}).items()},
                  "exclude": {k: list(v) for k, v in (exclude or {}).items()}, "transient": transient},
        meta={"seed": seed, "p_ranges": {k: list(v) for k, v in p_ranges.items()},
              "param_sampling": {"kind": param_sampling, "shares": shares},
              "dropped": int((~ok).sum()), "system_def": system.to_dict()},
    )
