# NLD-Lab

A local workbench for testing whether neural networks learn the **bifurcation structure** of nonlinear dynamical systems, not just their trajectories.

You write an ODE system as text. NLD-Lab computes its ground truth (equilibria, stability, bifurcation curves, codimension-2 points, limit cycles, basins), trains neural-network models on data from the system, then runs the same analysis on each trained model and scores how closely it matches.

> Status: **v0.1 in progress.** Phases 0–5 are done and tested: the analysis engine, training-data generation, five model families, the trainer, a local model registry, the analysis and scoring of trained models, a browser interface with downloads, and an assistant (rule-based recommender plus an optional language model, local or API). The BifNet study comes next (see the roadmap below).

## What works now

| Area | Capability |
| --- | --- |
| Input | Systems written as text (`"(lam - x^2)*y - w0^2*x"`), parsed safely to SymPy; exact Jacobians and higher derivatives |
| Equilibria | Multi-start numerical search; exact symbolic solutions when SymPy can find them; stability classification |
| One parameter | Pseudo-arclength continuation; fold (LP), branch point (BP) and Hopf (H) detection; first Lyapunov coefficient (super/subcritical); branch switching |
| Two parameters | Fold, Hopf and BP curves; Bautin (GH), Bogdanov–Takens (BT) and cusp (CP) points, refined by bisection |
| Cycles (2D) | Stable and unstable limit cycles via a Poincaré return map; fold of cycles (LPC), single point or whole curve |
| Basins | Vectorised RK4 over thousands of initial conditions and parameter values; basin maps; convergence-probability charts |
| Library | 13 benchmark systems with known answers, including the van der Pol variants of Kuptsov et al. (2026) |
| Data | Trajectory chunks with random parameters and initial conditions, using Paper 1's sampling strategies (uniform, excluded box, boundary + transient); GPU-accelerated |
| Models | Paper 1's Euler map, MLP map, Neural ODE, SINDy (returns equations), and BifNet; one interface for all |
| Training | GPU trainer with multi-step loss, early stopping and BifNet's knowledge losses; every run stored in a local SQLite registry |
| Scoring | Each trained model analysed with the same engine and scored against the truth (Hopf/fold curves, criticality, Bautin point, fold of cycles, stability, spurious fixed points) |
| Interface | Local browser app: write or pick a system, see its analysis, get model recommendations with reasons, train in the background, compare scorecards |
| Downloads | Every figure as PNG, PDF or SVG with its data as CSV; datasets (.npz or CSV); trained models with settings and learning curves; whole analysis folders |
| Assistant | Optional language model (Ollama on your GPU, the Claude API, or LM Studio) that reads the computed results, explains them, and proposes training runs, analyses or new systems that you start with one click |
| Sharing | Optional, by email: send chosen experiments to the maintainer for the NLD-Lab community dataset, with a preview of every file, private mode for unpublished systems, a license, consent and withdrawal |

The test suite checks every method against exact or published results: Hopf at B = 1 + A² for the Brusselator, ρ = 470/19 for Lorenz, exact cycle radii and fold of cycles for the Bautin normal form, Bautin, Bogdanov–Takens and cusp points at the origin of their normal forms, and Paper 1's fold of cycles at λ ≈ −1.78.

## Install (Windows with Miniforge, or any OS with conda)

Open **Miniforge Prompt** or PowerShell and run:

```powershell
cd "E:\pc\nld nn builder"
conda env create -f environment.yml
conda activate nldlab
pip install -e ".[dev]"
python -m pytest -q
python scripts/check_env.py
```

All tests should pass (about a minute). `check_env.py` prints the installed versions.

### Install PyTorch with CUDA (needed from Phase 2)

PyTorch is installed separately so you get the build that uses your GPU.

1. Check the driver: run `nvidia-smi`. The top right shows the highest CUDA version the driver supports. It should be 13.0 or higher; if not, update the NVIDIA driver first.
2. In the `nldlab` environment, install the CUDA 13.0 build:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu130
python scripts\check_env.py
```

`check_env.py` should report `CUDA available` with your GPU's name. If it says CUDA is not available, run `pip uninstall torch` and install again with the command above. Current PyTorch needs Python 3.11 or newer; the `nldlab` environment uses 3.11. If the command above stops working in future, take the current one from the selector at <https://pytorch.org/get-started/locally/> (Stable · Windows · Pip · Python · newest CUDA).

## Quick start

```python
from nldlab import ODESystem
from nldlab.analysis import bifurcation_diagram_1d, find_planar_cycles, two_parameter_scan

system = ODESystem(
    name="my_oscillator",
    states=["x", "y"],
    params={"lam": -0.5, "mu": 3.0, "w0": 5.1},
    equations={"x": "y", "y": "(lam + mu*x^2 - x^4)*y - w0^2*x"},
    param_ranges={"lam": (-3, 1), "mu": (-1, 5)},
    region={"x": (-3.3, 3.3), "y": (-29, 29)},
)

print(bifurcation_diagram_1d(system, "lam").summary())
# H at lam=0, omega=5.1, l1=0.01089 (subcritical)

print(find_planar_cycles(system, {"lam": -0.5}, center=[0, 0]))
# an unstable cycle (r = 0.874) inside a stable one (r = 2.289)

print(two_parameter_scan(system, "lam", "mu").summary())
# GH (Bautin point) at (0, 0)
```

The full version is `examples/00_quickstart.py`. Benchmark systems are available by name:

```python
from nldlab import get_system, list_systems
print(list_systems())
s = get_system("lorenz")
```

## Reproduce the ground truth of Paper 1

```bat
python examples\01_paper1_ground_truth.py --quick
```

![Two-parameter ground truth for Paper 1's models (3) and (4)](docs/figures/fig3_two_parameter.png)

*Probability that a random initial condition converges to the equilibrium, with the Hopf line (open circles: subcritical) and the fold-of-cycles curve computed by NLD-Lab. Model (4)'s fold-of-cycles curve ends at the Bautin point (GH) at (0, 0). Quick-mode resolution.*

This recomputes, from the equations alone, the reference figures that Kuptsov et al. (2026) compare their neural-network maps against: the one-parameter diagram of model (3) (their Fig. 1b), basins of attraction (Fig. 2), and the two-parameter Hopf and fold-of-cycles curves, Bautin point and probability charts (Fig. 3). Figures go to `runs\paper1\`. Leave out `--quick` for full resolution.

**Note on "escaping" trajectories.** For model (3), the x⁴ damping term makes the system stiff near |x| = 10 (eigenvalues around −500). A fixed-step integrator with too large a step blows up there, and the trajectory looks as if it escaped to infinity. With a stable step (NLD-Lab picks one automatically, see `suggest_dt`) or an implicit solver, these trajectories stay bounded. Escape fractions reported for this region should be checked against the step size used.

## Train models (Phase 2)

Double-click `scripts\run_phase2_check.bat` for a quick check (all tests, then a few epochs of every model on the GPU), or run:

```powershell
python examples\02_train_paper1.py --quick                 # a few minutes
python examples\02_train_paper1.py                         # Paper 1's data size, 300 epochs, about 1.5 hours
python examples\02_train_paper1.py --system vdp_subcritical --seeds 0 1 2
```

`scripts\train_paper1_full.bat` runs the full version. Each run is stored in `runs\registry.sqlite` with its model file and learning curve, and printed as a table at the end.

| Model | What it learns | Notes |
| --- | --- | --- |
| `euler_map` | u(n+1) = u(n) + dt·g(u, p), with g structured per component as in Kuptsov et al., Eq. (8) | The published method; N_h = 100 gives 1,402 weights for 2 states and 2 parameters |
| `mlp_map` | Same map form, g a plain MLP | Baseline |
| `neural_ode` | A vector field g(u, p), stepped with RK4 | Continuous time |
| `sindy` | A sparse polynomial in the states and parameters | Returns readable equations; `to_system()` turns them into an `ODESystem` for the analysis engine. Needs a finer time step (dt = 0.001), which the example generates |
| `bifnet` | Map form, g an MLP whose layers are modulated by p (FiLM) | Optional extra losses from the analysis engine: g = 0 at the true equilibria, the true Jacobian there, and the true dynamics outside the training region |

```python
from nldlab import get_system
from nldlab.data import generate_dataset
from nldlab.models import build_model
from nldlab.training import TrainConfig, train

system = get_system("vdp_bautin")
data = generate_dataset(system, vary=["lam", "mu"], n_chunks=100_000, chunk_len=10, dt=0.01)
model = build_model("euler_map", n_state=2, n_param=2, dt=data.dt, n_hidden=100, seed=0)
result = train(model, data, TrainConfig(epochs=300))
print(result.summary())
```

**Stability of a learned map.** A discrete map approximates the exact time-dt flow, so its fixed points are where g = 0 and its stability comes from the map multipliers eig(I + dt·∂g/∂u) (stable inside the unit circle). Reading eig(∂g/∂u) as if g were the ODE's vector field shifts the Hopf point by about dt·ω² (≈ 0.26 in λ for these oscillators). BifNet's Jacobian target is therefore (e^{dt·J} − I)/dt, and Phase 3 analyses maps as maps.

## Analyse trained models (Phase 3)

Every analysis written for the true equations runs unchanged on a trained model, and the results are scored against the truth:

```powershell
python examples\03_analyse_trained.py --tag paper1-vdp_bautin-quick --quick --prob
```

or double-click `scripts\analyse_quick.bat` (`scripts\train_paper1_full.bat` trains and then analyses). Results go to `runs\<tag>-analysis\`: `scorecard.txt`, `scorecard.json` and `comparison.png`, which draws each model's Hopf curve, fold-of-cycles curve and Bautin point over the true ones.

| Metric | Meaning | Pass |
| --- | --- | --- |
| `hopf_err` | Mean error of the Hopf / Neimark–Sacker curve in p1, over p2 slices | ≤ 5% of the p1 range |
| `hopf_found`, `hopf_extra` | True Hopf points reproduced; extra ones | ≥ 95%; reported |
| `type_agree` | Matched Hopf points with the right criticality (super/sub) | ≥ 95% |
| `gh_err` | Distance between Bautin points, in units of the parameter ranges | ≤ 0.05 |
| `lpc_err`, `lpc_found` | Fold-of-cycles curve error and coverage | ≤ 5% of the p1 range; ≥ 90% |
| `stability_agree` | Parameter grid points where the equilibrium's stability matches | ≥ 95% |
| `extra_fixed` | Fixed points beyond the true ones, in a box 1.5× the region | 0 |
| `prob_mae` | Mean difference of the convergence-probability charts (`--prob`) | reported |

How a trained model is analysed (`nldlab.compare.LearnedSystem`):

- derivatives up to third order come from automatic differentiation in float64, so continuation, Lyapunov coefficients and codimension-2 detection are exact for the model;
- a map u + dt·g is analysed as a map: stability from its multipliers, a Neimark–Sacker point in place of a Hopf point, with the map's own criticality formula; cycles are invariant circles, found with a return map that iterates the model;
- SINDy models are analysed through their discovered equations.

Two exact references calibrate the scorecard: a model whose g is the true vector field replicates the system with zero error, while the exact Euler map u + dt·f fails, because its whole bifurcation set moves by −dt·ω₀² ≈ −0.26 in λ.

## Browser interface (Phase 4)

Double-click `scripts\run_app.bat` (first time: it installs Streamlit). Your browser opens at http://localhost:8501. Keep the black window open while you work; close it to stop. From a terminal: `streamlit run app/Home.py`.

| Page | What it does |
| --- | --- |
| 1 · System | Pick a library system, a saved one, or write a new one (states, equations, parameters, ranges). Shows the equations, the symbolic summary and the equilibria |
| 2 · Analysis | One-parameter bifurcation diagram (with limit cycles), two-parameter plane (with fold of cycles), basins of attraction |
| 3 · Train | Choose which parameters the models learn, the data (amount, step, sampling strategy) and the models. The recommender ranks the model families for this system and says why; every setting can be changed. Training runs in the background on the GPU |
| 4 · Results | All trained models, learning curves; start an analysis of selected models against the truth; scorecards and comparison figures |
| 5 · Library | Stored datasets and models, SINDy's discovered equations; download datasets and models |
| 6 · Assistant | Chat with a language model about this system and its results; it proposes experiments as cards you can start |
| 7 · Share | Optionally send chosen experiments to the maintainer for the community dataset (see below) |

### Downloads

- **Analysis page:** under every diagram, the figure as PNG, PDF or SVG (PDF and SVG are vector, for papers), its data as CSV (continuation points with eigenvalues, special points, Hopf/fold/fold-of-cycles curves, codimension-2 points, basin grids), and *Everything (zip)* with the figures, tables, system definition and settings.
- **Library page:** each dataset as a zip (`.npz` arrays + metadata + README) or as one CSV (`chunk, step, t, parameters, states`); each model as a zip (`model.pt`, learning curves, architecture, training settings, metrics, the system definition, SINDy's equations, a README on loading it); several models in one zip with a summary table.
- **Results page:** an analysis as a zip (comparison figure in PNG and PDF, scorecard as JSON, CSV and text, settings, log), or all the models it analysed.

Jobs run as separate processes (`python -m nldlab.cli train|analyse config.json --job DIR`), so you can close the browser tab while they run; each job folder in `runs/jobs/` holds its configuration, log, status and outputs. Saved systems are JSON files in `runs/systems/`.

The recommender (`nldlab.assistant.recommend`) reads the equations: polynomial right-hand sides favour SINDy (the library contains the exact equations), odd symmetry turns on BifNet's symmetric mode, stiff or fast dynamics favour the Neural ODE with substeps, three or more states add multi-step training. It is rule-based and explains each rule it applies.

## Assistant (Phase 5)

The **6 · Assistant** page connects a language model to the platform. Before each answer it is given the facts NLD-Lab computed: the system and its exact analysis, the equilibria, the rule-based recommendations, any diagrams you computed on the Analysis page, every trained model of the system with its metrics, the latest scorecards and the pass thresholds. It is told to use only those numbers. When useful it proposes one next step: a training run, an analysis, or a new system. NLD-Lab checks the proposal (parameters exist and have ranges, model kinds and settings are valid, sizes are sensible, models belong to one system), shows it as a card with an estimated training time, and starts nothing until you click.

Choose the model in *Assistant settings*:

| Option | Setup | Notes |
| --- | --- | --- |
| Ollama (local, free, private) | Install from [ollama.com](https://ollama.com), then in a terminal `ollama pull qwen3:8b` | About 5 GB of GPU memory; use `qwen3:4b` if you train at the same time. Nothing leaves your computer |
| Claude API | An API key from the Claude Console; paste it in the settings (kept for the session only) or set `ANTHROPIC_API_KEY` | Best quality for explanations and paper drafts; the facts (system, metrics) are sent to the API |
| OpenAI-compatible server | LM Studio, llama.cpp server, vLLM...; give its address (LM Studio: `http://localhost:1234/v1`) | Any local model these servers run |

Quick starts: *Explain this system*, *Read the latest scorecard*, *Plan the next experiment*, *Help write a system* (describe a system in words; it writes the equations as a system card), *Draft a results paragraph*. Conversations download as Markdown. Settings (without keys) are saved in `runs/assistant_settings.json`.

From Python:

```python
from nldlab import get_system
from nldlab.assistant import build_context, full_system_prompt, make_backend
llm = make_backend({"backend": "ollama", "model": "qwen3:8b"})
facts = build_context(get_system("vdp_bautin"))
print(llm.complete([{"role": "user", "content": "Where is the Bautin point?"}], system=full_system_prompt(facts)))
```

## Sharing results (optional)

NLD-Lab never sends anything by itself. If you want your experiments to count in the research, the **7 · Share** page prepares a contribution for the maintainer's **NLD-Lab community dataset**:

1. Choose the experiments (and, if you like, leave some models out). For an unpublished system, tick *Keep private*: then only its structure (dimension, polynomial degree, symmetry, oscillatory, stiff) and the models' scores are shared, with generic names, and no equations, model files, figures, true bifurcations or data.
2. Give your name, affiliation and ORCID, or nothing to stay anonymous, and choose the license (CC BY 4.0 or CC0).
3. Look at the preview: every file, its size, and the content of each JSON file and figure.
4. Accept the three consent statements and click *Prepare contribution*. You get a zip, an email draft addressed to the maintainer, and a private withdrawal key.
5. Attach the zip and send the email yourself.

Credit is given through the dataset: papers cite the NLD-Lab community dataset, and named contributors are listed in its contributor list. The full policy (what is shared, use, credit, license, email addresses, withdrawal) is in [nldlab/data_sharing_policy.md](nldlab/data_sharing_policy.md) and on the Share page. Receipts, with the withdrawal key, are kept in `runs/contributions/`.

**For the maintainer.** Save the attachments into `contributions_inbox/` and double-click `scripts\collect_contributions.bat` (or `python scripts/collect_contributions.py`). Every zip is checked without being unpacked (file names, sizes, a SHA-256 checksum for every file, the manifest and consent record) and model files are never loaded, so a malicious attachment cannot run code. Accepted contributions are filed in `contributions_db/bundles/`, and the tables for the paper are rebuilt: `summary.md`, `runs.csv` (one row per trained model, duplicates marked), `systems.csv`, `analyses.csv`, `contributions.csv`, `contributors.csv` (the dataset's contributor list) and `rejected.csv`. To honour a withdrawal email: `python scripts/collect_contributions.py --withdraw <ID> <KEY>`. Both folders are in `.gitignore`, so received data never goes into the code repository. The recipient address is set in `nldlab/share_config.json`.

Model files are always opened in PyTorch's safe mode (`weights_only=True`), which cannot run code; older files made on your own computer still open through the registry.

## Troubleshooting

**Windows: crashes in `numpy.linalg` ("Windows fatal exception: code 0xc06d007f"), "OMP: Error #15", or torch failing to load (`WinError 127`).** These come from DLL clashes. Two causes:

1. Python started without `conda activate nldlab`, so numpy finds another program's LAPACK DLL on PATH (MATLAB, Intel oneAPI). Importing `nldlab` now fixes PATH itself, and the scripts in `scripts\` set it as activation does.
2. Conda's numpy/scipy built on Intel MKL, whose OpenMP runtime clashes with PyTorch's. Run `python scripts\fix_blas.py` (or double-click `scripts\fix_and_check.bat`) to switch numpy and scipy to the PyPI builds, which bundle OpenBLAS without OpenMP. New environments made from `environment.yml` get the PyPI builds from the start.

`python scripts\diagnose_dll.py` shows which folders on PATH hold BLAS/LAPACK DLLs and which combinations work.

## Repo layout

```
nldlab/
  systems/     parser, ODESystem class, benchmark library
  analysis/    equilibria, symbolic, continuation, lyapunov, two_param, cycles, basins
  data/        trajectory-chunk generation and sampling strategies
  models/      euler_map, mlp_map, neural_ode, bifnet, sindy
  training/    trainer, BifNet knowledge anchors
  compare/     trained models as analysable systems, replication scorecard, comparison plots
  assistant/   rule-based recommender; language-model backends, facts, prompts and validated proposals
  export.py    figures, CSV tables, dataset and model bundles for download
  share.py     optional contributions: bundles, privacy, consent, receipts, email drafts
  collect.py   maintainer side: checks received bundles, tables for the paper, withdrawals
  jobs.py      background training and analysis jobs; cli.py runs them
  registry.py  local SQLite index of datasets and trained models
  plotting.py  diagrams, two-parameter planes, basins, probability charts
app/          browser interface (Home.py and one file per page in views/)
tests/         checks against known analytical and published results
examples/      quick start; Paper 1 ground truth; training; analysing trained models
scripts/       environment check, PyTorch install, training and analysis runs, run_app.bat
runs/          generated figures, data and models (not committed)
```

## Roadmap

| Phase | Content | Status |
| --- | --- | --- |
| 0 | Repo, environment, tests | Done |
| 1 | Analysis engine | Done |
| 2 | Data generation (sampling strategies) and training (MLP map, Euler map, Neural ODE, SINDy, BifNet), local model registry | Done |
| 3 | Analyse trained models with the same tools; replication scorecard | Done |
| 4 | Local browser interface (Streamlit), background jobs, rule-based model recommender | Done |
| 5 | Downloads; language-model assistant (Ollama, Claude API, OpenAI-compatible) grounded in computed results, with validated one-click proposals; optional sharing for the community dataset | Done |
| 6 | BifNet study (paper 1): seeds, data sizes, sampling strategies, ablations of the knowledge losses | Next |
| 7 | Release v0.1 | |

## Current limitations

- Limit cycles and folds of cycles are computed for **2D systems** with a return map. Periodic-orbit continuation for higher dimensions (collocation) is planned for v0.2.
- Two-parameter curves are **sampled** slice by slice, not continued with defining systems; codimension-2 points are refined by bisection between slices.
- Symbolic analysis has a time limit and falls back to numerics when SymPy cannot solve the system.
- l1 uses Kuznetsov's normalisation; only its sign is convention-free.
- SINDy needs data sampled finely enough to resolve the fastest dynamics (dt = 0.001 for the van der Pol variants); at Paper 1's dt = 0.01 the stiff part of the region makes it pick up spurious terms.

## Put it on GitHub

```bat
git init
git add .
git commit -m "Phase 0-1: analysis engine"
git branch -M main
git remote add origin https://github.com/<your-username>/nld-lab.git
git push -u origin main
```

Create the empty repository on GitHub first. `runs/`, data and model files are ignored by `.gitignore`.

## References

1. P. V. Kuptsov, A. A. Panyushev, N. V. Stankevich. Neural-network maps for two-parameter modeling of bistability and codimension-two bifurcations in two-dimensional flow dynamical systems. *Chaos* 36, 053138 (2026). <https://doi.org/10.1063/5.0332036>
2. D. Durstewitz, G. Koppe, M. I. Thurm. Reconstructing computational system dynamics from neural data with recurrent neural networks. *Nature Reviews Neuroscience* 24, 693–710 (2023). <https://doi.org/10.1038/s41583-023-00740-7>
3. Y. A. Kuznetsov. *Elements of Applied Bifurcation Theory*, 3rd ed. Springer (2004).

## License

MIT, see `LICENSE`.
