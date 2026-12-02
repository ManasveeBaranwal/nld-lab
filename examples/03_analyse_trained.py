"""Phase 3: run the bifurcation analysis on every trained model and score it against the truth.

For each model from a training run (examples/02_train_paper1.py), NLD-Lab finds
its Hopf / Neimark-Sacker curve and criticality, Bautin point, fold-of-cycles
curve, fixed points and their stability, compares each with the true system,
and says whether the model replicates the system's bifurcation structure.

Run from the repo root, after training:
    python examples/03_analyse_trained.py --tag paper1-vdp_bautin-quick --quick
    python examples/03_analyse_trained.py --tag paper1-vdp_bautin --prob
Results go to runs/<tag>-analysis/ (scorecard.txt, scorecard.json, comparison.png).
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from nldlab import get_system
from nldlab.compare import as_system, plot_scorecard_grid, save_scorecard, scorecard, scorecard_table
from nldlab.registry import Registry

# Where the fold-of-cycles curve lies inside the parameter ranges (p2 from, to).
LPC_SPAN = {"vdp_bautin": (4.8, 0.3), "vdp_subcritical": (0.098, 0.045)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="paper1-vdp_bautin", help="tag given to the training run (before the ':')")
    ap.add_argument("--runs", type=int, nargs="*", help="analyse only these run ids")
    ap.add_argument("--quick", action="store_true", help="fewer slices (a few minutes)")
    ap.add_argument("--prob", action="store_true", help="also compare probability charts (uses the GPU if present)")
    args = ap.parse_args()

    reg = Registry("runs")
    rows = [r for r in reg.runs() if r["tag"].split(":")[0] == args.tag]
    if args.runs:
        rows = [r for r in rows if r["id"] in args.runs]
    if not rows:
        raise SystemExit(f"No runs with tag '{args.tag}'. Tags present: {sorted({r['tag'].split(':')[0] for r in reg.runs()})}")
    system = get_system(rows[0]["system"])
    vary = reg.dataset_info(rows[0]["dataset_id"])["vary"]
    p1, p2 = vary
    p1_range, p2_range = system.param_ranges[p1], system.param_ranges[p2]

    learned = {}
    for r in rows:
        name = f"{r['id']}:{r['tag'].split(':')[-1]}"
        learned[name] = as_system(reg.load_model(r["id"]), system, vary, name=name)
        print(f"loaded run {name} ({r['kind']}, {r['n_params']} weights, val {r['metrics'].get('best_val', float('nan')):.2e})")

    n2, nl = (5, 5) if args.quick else (9, 10)
    # p2 slices avoid hitting the Bautin point exactly, so it is located by bisection.
    p2_values = np.linspace(p2_range[0] + 0.07, p2_range[1] - 0.1, n2)
    lpc_values = np.linspace(*LPC_SPAN[system.name], nl) if system.name in LPC_SPAN else None
    probability = None
    if args.prob:
        k = 12 if args.quick else 25
        probability = dict(p1_values=np.linspace(*p1_range, k), p2_values=np.linspace(*p2_range, k),
                           n_samples=100 if args.quick else 300, t_end=30.0)

    t0 = time.time()
    res = scorecard(system, learned, p1, p2, p2_values, p1_range, lpc_values, center=np.zeros(system.n),
                    probability=probability)
    if probability:
        res["prob_axes"] = [probability["p1_values"].tolist(), probability["p2_values"].tolist()]

    out = Path("runs") / f"{args.tag}-analysis"
    out.mkdir(parents=True, exist_ok=True)
    table = scorecard_table(res)
    (out / "scorecard.txt").write_text(table + "\n")
    save_scorecard(res, out / "scorecard.json")
    fig = plot_scorecard_grid(res, p1_range, p2_range)
    fig.savefig(out / "comparison.png", dpi=140)

    for r in rows:
        name = f"{r['id']}:{r['tag'].split(':')[-1]}"
        m = res["models"][name]["metrics"]
        reg.update_metrics(r["id"], **{f"phase3_{k}": v for k, v in m.items() if isinstance(v, (int, float, bool))})

    print("\n" + table)
    print(f"\nResults in {out.resolve()}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
