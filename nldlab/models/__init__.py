"""Model zoo: discrete maps and continuous-time models with one interface."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .nets import BifNet, DynamicsModel, EulerMap, MLPMap, NeuralODE
from .sindy import SINDy

MODEL_TYPES = {cls.kind: cls for cls in (MLPMap, EulerMap, NeuralODE, BifNet, SINDy)}


def build_model(kind: str, n_state: int, n_param: int, dt: float, substeps: int = 1, seed: int | None = None,
                **hparams) -> DynamicsModel:
    """Create a model. ``seed`` fixes the initial weights, so runs are reproducible."""
    try:
        cls = MODEL_TYPES[kind]
    except KeyError:
        raise KeyError(f"Unknown model '{kind}'. Available: {sorted(MODEL_TYPES)}") from None
    if seed is not None:
        torch.manual_seed(seed)
    model = cls(n_state, n_param, dt, **hparams)
    model.substeps = int(substeps)
    return model


def save_model(model: DynamicsModel, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # SINDy's float64 coefficients are stored as tensors (not numpy arrays), so every model file can be
    # opened with torch.load(weights_only=True), which cannot run code hidden in a file
    extra = {k: torch.as_tensor(np.asarray(getattr(model, "_" + k)))
             for k in ("coef64", "pc64", "ps64") if getattr(model, "_" + k, None) is not None}
    torch.save({"config": model.config(), "state_dict": model.state_dict(), **extra}, path)
    return path


def load_model(path, map_location="cpu", trusted: bool = False) -> DynamicsModel:
    """Load a saved model.

    Files are opened in PyTorch's safe mode (weights_only=True), which cannot execute code, so a model file
    received from someone else is safe to load. trusted=True also accepts older NLD-Lab files that need the
    full loader; use it only for files this computer created (the registry does).
    """
    try:
        blob = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        if not trusted:
            raise ValueError(f"{path} cannot be opened in safe mode. If this computer created it, load it with "
                             "trusted=True; never do that for a file from someone else.") from None
        blob = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(blob["config"])
    model = build_model(cfg.pop("kind"), cfg.pop("n_state"), cfg.pop("n_param"), cfg.pop("dt"), **cfg)
    model.load_state_dict(blob["state_dict"])
    for k in ("coef64", "pc64", "ps64"):
        if k in blob:
            v = blob[k]
            setattr(model, "_" + k, v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
    return model


__all__ = ["BifNet", "DynamicsModel", "EulerMap", "MLPMap", "NeuralODE", "SINDy", "MODEL_TYPES",
           "build_model", "load_model", "save_model"]
