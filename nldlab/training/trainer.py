"""Training loop shared by all neural models (SINDy is fitted directly)."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from ..data.generate import TrajectoryDataset
from ..models.nets import DynamicsModel
from ..models.sindy import SINDy
from .anchors import Anchors


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 1000          # Kuptsov et al. used 1000
    lr: float = 1e-3                # with Adam, as in Kuptsov et al.
    lr_min: float = 1e-5            # cosine decay to this
    weight_decay: float = 0.0
    rollout: int = 1                # steps per training window (1 = one-step loss)
    loss: str = "mse"               # "mse" or "mae"
    val_frac: float = 0.2
    patience: int = 40              # epochs without validation improvement before stopping
    device: str = "auto"
    seed: int = 0
    # BifNet knowledge losses (zero for the other models)
    w_eq: float = 0.0
    w_jac: float = 0.0
    w_far: float = 0.0
    anchor_batch: int = 256
    anchor_every: int = 1           # knowledge losses every k-th batch (weighted by k); 1 converges best
    max_minutes: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    model: DynamicsModel
    history: dict = field(default_factory=dict)
    best_val: float = math.nan
    epochs_run: int = 0
    train_seconds: float = 0.0
    device: str = "cpu"
    config: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (f"{self.model.describe()}: best val {self.best_val:.3e} after {self.epochs_run} epochs, "
                f"{self.train_seconds:.1f}s on {self.device}")


def pick_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _tensor(a, dev):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)


def _jacobian_fd(model, x, p, eps):
    """Central-difference Jacobian dg/du (K, n, n), differentiable in the weights."""
    cols = []
    for j in range(x.shape[1]):
        e = torch.zeros_like(x)
        e[:, j] = eps[j]
        cols.append((model.g(x + e, p) - model.g(x - e, p)) / (2 * eps[j]))
    return torch.stack(cols, dim=-1)


def evaluate(model: DynamicsModel, dataset: TrajectoryDataset, k: int = 1, device="auto", batch=65536) -> float:
    """Mean squared k-step error, normalised per state by the data's standard deviation."""
    dev = pick_device(device)
    model = model.to(dev).eval()
    W, P = dataset.windows(k)
    total, count = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(W), batch):
            w, p = _tensor(W[s:s + batch], dev), _tensor(P[s:s + batch], dev)
            pred = model.rollout(w[:, 0], p, k)[:, 1:]
            err = ((pred - w[:, 1:]) / model.u_std) ** 2
            total += float(err.sum())
            count += err.numel()
    return total / count


def train(
    model: DynamicsModel,
    dataset: TrajectoryDataset,
    config: TrainConfig | None = None,
    anchors: Anchors | None = None,
    verbose: bool = True,
    log_every: int = 10,
    on_epoch=None,
) -> TrainResult:
    """Train a model on trajectory chunks. SINDy models are fitted by regression instead."""
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = pick_device(cfg.device)
    train_ds, val_ds = dataset.split(cfg.val_frac, cfg.seed)

    if isinstance(model, SINDy):
        t0 = time.time()
        model.fit(train_ds.U, train_ds.P, seed=cfg.seed)
        val = evaluate(model, val_ds, 1, cfg.device)
        secs = time.time() - t0
        if verbose:
            print(f"  sindy: {model.n_parameters} active terms, val {val:.3e}, {secs:.1f}s")
        return TrainResult(model.cpu(), {"val": [val]}, val, 1, secs, str(dev), cfg.to_dict())

    model.set_normalization(train_ds.U, train_ds.P)
    model = model.to(dev)
    k = cfg.rollout
    Wtr, Ptr = train_ds.windows(k)
    Wtr, Ptr = _tensor(Wtr, dev), _tensor(Ptr, dev)
    use_anchors = anchors is not None and (cfg.w_eq or cfg.w_jac or cfg.w_far)
    if use_anchors:
        A = {k_: _tensor(v, dev) for k_, v in vars(anchors).items()}
        eps = (1e-3 * model.u_std).tolist()

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr_min)
    hist = {k_: [] for k_ in ("epoch", "train", "val", "eq", "jac", "far", "lr", "seconds")}
    best, best_state, stale = math.inf, None, 0
    t0 = time.time()
    n = len(Wtr)
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = {key: torch.zeros((), device=dev) for key in ("train", "eq", "jac", "far")}
        nb = 0
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            w, p = Wtr[idx], Ptr[idx]
            pred = model.rollout(w[:, 0], p, k)[:, 1:]
            diff = (pred - w[:, 1:]) / model.u_std
            loss = diff.abs().mean() if cfg.loss == "mae" else (diff ** 2).mean()
            tot["train"] += loss.detach()
            if use_anchors and nb % cfg.anchor_every == 0:
                k_every = cfg.anchor_every
                if cfg.w_eq or cfg.w_jac:
                    j = torch.randint(0, len(A["x_eq"]), (min(cfg.anchor_batch, len(A["x_eq"])),), device=dev)
                    xe, pe = A["x_eq"][j], A["p_eq"][j]
                    if cfg.w_eq:
                        l_eq = ((model.g(xe, pe) / model.g_scale) ** 2).mean()
                        loss = loss + k_every * cfg.w_eq * l_eq
                        tot["eq"] += l_eq.detach()
                    if cfg.w_jac:
                        J = _jacobian_fd(model, xe, pe, eps)
                        scale = model.u_std[None, None, :] / model.g_scale[None, :, None]
                        l_jac = (((J - A["J_target"][j]) * scale) ** 2).mean()
                        loss = loss + k_every * cfg.w_jac * l_jac
                        tot["jac"] += l_jac.detach()
                if cfg.w_far:
                    j = torch.randint(0, len(A["x_far"]), (cfg.anchor_batch,), device=dev)
                    gt = A["g_far"][j]
                    # Relative error: far-field rates can be orders of magnitude larger than in the region.
                    rel = (model.g(A["x_far"][j], A["p_far"][j]) - gt) / (gt.abs() + model.g_scale)
                    l_far = (rel ** 2).mean()
                    loss = loss + k_every * cfg.w_far * l_far
                    tot["far"] += l_far.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            nb += 1
        sched.step()

        val = evaluate(model, val_ds, 1, str(dev))
        hist["epoch"].append(epoch)
        n_anchor_batches = max(1, -(-nb // cfg.anchor_every)) if use_anchors else 1
        hist["train"].append(float(tot["train"]) / max(nb, 1))
        for key in ("eq", "jac", "far"):
            hist[key].append(float(tot[key]) / n_anchor_batches)
        hist["val"].append(val)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["seconds"].append(time.time() - t0)
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if verbose and (epoch == 1 or epoch % log_every == 0):
            extra = "".join(f" {k_} {hist[k_][-1]:.2e}" for k_ in ("eq", "jac", "far") if hist[k_][-1])
            print(f"  {model.kind} epoch {epoch:4d}  train {hist['train'][-1]:.3e}  val {val:.3e}{extra}  "
                  f"[{hist['seconds'][-1]:.0f}s]", flush=True)
        if on_epoch is not None:
            on_epoch(epoch, cfg.epochs, val)
        if stale >= cfg.patience:
            break
        if cfg.max_minutes and (time.time() - t0) > 60 * cfg.max_minutes:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model.cpu().eval(), hist, best, epoch, time.time() - t0, str(dev), cfg.to_dict())
