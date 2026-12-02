"""Train every model family on the van der Pol systems of Kuptsov et al. (2026).

Data follow the paper: random (lam, mu) or (lam, beta), random initial conditions
in the region, chunks of 10 steps with dt = 0.01, 10^5 chunks (10^6 pairs).
SINDy gets its own finer dataset (dt = 0.001), which it needs to identify exact
equations. Every run is stored in the local registry (runs/registry.sqlite).

Run from the repo root:
    python examples/02_train_paper1.py --quick            # small data, few epochs: a check
    python examples/02_train_paper1.py                    # model (4), paper-sized data
    python examples/02_train_paper1.py --system vdp_subcritical --epochs 500
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from nldlab import get_system
from nldlab.data import generate_dataset
from nldlab.models import build_model
from nldlab.registry import Registry
from nldlab.training import TrainConfig, evaluate, make_anchors, pick_device, train

SETUPS = {
    "vdp_bautin": {"vary": ["lam", "mu"], "sindy_degree": 5},
    "vdp_subcritical": {"vary": ["lam", "beta"], "sindy_degree": 6},
}

MODELS = {
    # name: (kind, architecture, extra training settings)
    "euler_map": ("euler_map", {"n_hidden": 100}, {}),                       # Kuptsov et al., N_h = 100
    "mlp_map": ("mlp_map", {"hidden": 64, "depth": 2}, {}),
    "neural_ode": ("neural_ode", {"hidden": 64, "depth": 2}, {}),
    "bifnet_plain": ("bifnet", {"hidden": 64, "depth": 3}, {}),              # architecture only
    "bifnet": ("bifnet", {"hidden": 64, "depth": 3}, {"w_eq": 1.0, "w_jac": 0.1, "w_far": 0.01}),
    "sindy": ("sindy", {}, {}),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="vdp_bautin", choices=sorted(SETUPS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--chunks", type=int, default=100_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--quick", action="store_true", help="20k chunks, 15 epochs")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.quick:
        args.chunks, args.epochs = 20_000, 15
    tag = args.tag or f"paper1-{args.system}{'-quick' if args.quick else ''}"

    dev = pick_device()
    print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    system = get_system(args.system)
    setup = SETUPS[args.system]
    reg = Registry("runs")

    t0 = time.time()
    ds = generate_dataset(system, setup["vary"], n_chunks=args.chunks, chunk_len=10, dt=0.01)
    ds_id = reg.add_dataset(ds)
    print(f"Data: {ds} [{time.time() - t0:.1f}s], registry id {ds_id}")
    fine = None
    if "sindy" in args.models:
        fine = generate_dataset(system, setup["vary"], n_chunks=min(args.chunks, 20_000), chunk_len=10, dt=0.001)
        fine_id = reg.add_dataset(fine)
        print(f"SINDy data: {fine}, registry id {fine_id}")
    anchors = None
    if "bifnet" in args.models:
        anchors = make_anchors(system, ds, discrete=True)
        print(f"BifNet anchors: {anchors}")

    _, val_ds = ds.split(0.2, 0)
    results = {}
    for seed in args.seeds:
        for name in args.models:
            kind, arch, extra = MODELS[name]
            print(f"\n== {name} (seed {seed}) ==")
            if kind == "sindy":
                model = build_model("sindy", system.n, len(setup["vary"]), fine.dt, degree=setup["sindy_degree"],
                                    state_names=system.states, param_names=setup["vary"])
                res = train(model, fine, TrainConfig(seed=seed))
                for e, s in zip(model.equations(), system.states):
                    print(f"   d{s}/dt = {e}")
                # Compare on the same dt = 0.01 data as the other models, with 10 RK4 sub-steps.
                res.model.set_step(ds.dt, substeps=10)
                data_id = fine_id
            else:
                model = build_model(kind, system.n, len(setup["vary"]), ds.dt, seed=seed, **arch)
                cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch, seed=seed, **extra)
                res = train(model, ds, cfg, anchors=anchors if extra else None, log_every=max(args.epochs // 10, 1))
                data_id = ds_id
            # Same yardstick for every model: 1- and 10-step error on the dt = 0.01 validation chunks.
            metrics = {"val_1step": evaluate(res.model, val_ds, 1), "val_10step": evaluate(res.model, val_ds, 10)}
            rid = reg.add_run(res, system.name, data_id, metrics, tag=f"{tag}:{name}")
            print(f"   {res.summary()}  | 10-step val {metrics['val_10step']:.3e}  -> run {rid}")
            results[f"{name}/seed{seed}"] = {"run_id": rid, "params": res.model.n_parameters,
                                             "seconds": res.train_seconds, **metrics, "history": res.history}

    out = Path("runs") / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "history"}
                                                  for k, v in results.items()}, indent=2))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, r in results.items():
        h = r["history"]
        if len(h.get("val", [])) > 1:
            ax.semilogy(h["epoch"], h["val"], label=f"{key} ({r['params']} params)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation one-step MSE (normalised)")
    ax.set_title(f"{args.system}: learning curves")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)

    print("\n" + reg.table(system=system.name))
    print(f"\nSummary and learning curves in {out.resolve()}")
    print(f"Total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
