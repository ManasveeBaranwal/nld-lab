# NLD-Lab

A local workbench for testing whether neural networks learn the **bifurcation structure** of nonlinear dynamical systems, not just their trajectories.

You write an ODE system as text. NLD-Lab computes its ground truth (equilibria, stability, bifurcation curves, codimension-2 points, limit cycles, basins), trains neural-network models on data from the system, then runs the same analysis on each trained model and scores how closely it matches.

> Status: **v0.1, release in preparation.** Done and tested: the analysis engine; an independent ground truth from **AUTO-07p**, cross-checked against **BifurcationKit.jl** and NLD-Lab's own engine (three tools side by side); training-data generation; five model families; the trainer; a local model registry; the analysis and scoring of trained models; a local **web portal** with downloads; an assistant (rule-based recommender plus an optional language model, local or API) that proposes runs as one-click cards; a one-command publishing checklist; and a reproduction of Kuptsov et al. (2026). The full GPU experiment runs for the BifNet study come next (see the roadmap).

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
| Ground truth | AUTO-07p (Fortran) is the reference; NLD-Lab's engine and BifurcationKit.jl are cross-checked against it and shown three tools side by side |
| Reproductions | A one-command publishing checklist (`nldlab.experiments`) and a reproduction of Kuptsov et al. (2026) (`nldlab.repro_kuptsov`) |
| Interface | Local browser app: write or pick a system, see its analysis, get model recommendations with reasons, train in the background, compare scorecards |
| Downloads | Every figure as PNG, PDF or SVG with its data as CSV; datasets (.npz or CSV); trained models with settings and learning curves; whole analysis folders |
| Assistant | Optional language model (Ollama on your GPU, the Claude API, or LM Studio) that reads the computed results, explains them, and proposes training runs, analyses or new systems that you start with one click |
| Sharing | Optional, by email: send chosen experiments to the maintainer for the NLD-Lab community dataset, with a preview of every file, private mode for unpublished systems, a license, consent and withdrawal |

The test suite checks every method against exact or published results: Hopf at B = 1 + A² for the Brusselator, ρ = 470/19 for Lorenz, exact cycle radii and fold of cycles for the Bautin normal form, Bautin, Bogdanov–Takens and cusp points at the origin of their normal forms, and Paper 1's fold of cycles at λ ≈ −1.78.

## Install

NLD-Lab needs Python 3.11 or newer and works on Windows, Linux and macOS (the tests run on all three). With conda
(Miniforge or Anaconda), from a terminal (on Windows: **Miniforge Prompt**):

```bash
git clone https://github.com/ManasveeBaranwal/nld-lab.git
cd nld-lab
conda env create -f environment.yml
conda activate nldlab
```

Install PyTorch (see the next section for the GPU build; for a quick try the CPU build is enough):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu     # Windows / Linux, CPU only
pip install torch                                                       # macOS
```

Then NLD-Lab itself, with the web portal (`web`) and the model libraries (`libs`):

```bash
pip install -e ".[dev,web,libs]"
python -m pytest -q -m "not slow"      # about 5 minutes; tests for AUTO-07p / BifurcationKit skip if not installed
python scripts/check_env.py            # prints the installed versions and whether a GPU is found
```

Start the portal with `python -m web.server` and open http://127.0.0.1:8600 (on Windows, double-clicking
`NLD-Lab.bat` does all of this, see [The web portal](#the-web-portal)). Without conda, a Python 3.11 virtual
environment (`python -m venv`) with the same `pip` commands works too.

### Install PyTorch with CUDA

For training on an NVIDIA GPU, install the CUDA build of PyTorch instead of the CPU one.

1. Check the driver: run `nvidia-smi`. The top right shows the highest CUDA version the driver supports. It should be 13.0 or higher; if not, update the NVIDIA driver first.
2. In the `nldlab` environment, install the CUDA 13.0 build:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu130
python scripts\check_env.py
```

`check_env.py` should report `CUDA available` with your GPU's name. If it says CUDA is not available, run `pip uninstall torch` and install again with the command above. Current PyTorch needs Python 3.11 or newer; the `nldlab` environment uses 3.11. If the command above stops working in future, take the current one from the selector at <https://pytorch.org/get-started/locally/> (Stable · Windows · Pip · Python · newest CUDA).

### Optional: the cross-check tools

NLD-Lab's ground truth uses **AUTO-07p**, and it can take a second opinion from **BifurcationKit.jl**. Both are optional one-time installs — the portal works without them, using NLD-Lab's own engine. On Windows:

```powershell
scripts\install_auto07p.bat          # builds AUTO-07p (Fortran) into tools\auto-07p
scripts\install_bifurcationkit.bat   # installs Julia + BifurcationKit via juliacall
```

On Linux or macOS (needs `gfortran`, e.g. `conda install -c conda-forge gfortran`):

```bash
git clone --depth 1 https://github.com/auto-07p/auto-07p.git tools/auto-07p
sh scripts/build_auto07p.sh          # AUTO-07p
pip install juliacall                # BifurcationKit: Julia and the package download on first use
```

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

## Train models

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

**Stability of a learned map.** A discrete map approximates the exact time-dt flow, so its fixed points are where g = 0 and its stability comes from the map multipliers eig(I + dt·∂g/∂u) (stable inside the unit circle). Reading eig(∂g/∂u) as if g were the ODE's vector field shifts the Hopf point by about dt·ω² (≈ 0.26 in λ for these oscillators). BifNet's Jacobian target is therefore (e^{dt·J} − I)/dt, and NLD-Lab analyses maps as maps.

## Analyse trained models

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

## The web portal

Double-click **`NLD-Lab.bat`** in the project root. It starts the local Ollama app if it is not already answering, stops any previous server, then serves the portal at http://127.0.0.1:8600 and opens it in your browser. Keep the window open while you work; closing it stops NLD-Lab (Ollama keeps running). From a terminal: `python -m web.server` (env vars `NLDLAB_PORT`, `NLDLAB_RUNS`, `NLDLAB_OPEN`).

The portal serves only your own browser on this computer and refuses requests from other web pages or other host names (see [Security](#security)).

| Page | What it does |
| --- | --- |
| System | Pick a library system, a saved one, or write a new one (states, equations, parameters, ranges). Shows the typeset equations, the symbolic summary and the equilibria |
| Analyse | Ground truth: one-parameter diagram (with limit cycles), two-parameter plane (with fold of cycles), basins, and a "three tools side by side" table (NLD-Lab / BifurcationKit / AUTO-07p). Suggests tighter ranges when part of a range has no equilibrium |
| Train | Choose which parameters the models learn, the data (amount, step, sampling) and the models. The recommender ranks the model families and says why; every setting can be changed. Training runs in the background on the GPU |
| Compare | Start an analysis of selected models against the truth; scorecards and comparison figures, with the models scored in parallel |
| Library | Stored datasets and models, SINDy's discovered equations; downloads |
| Projects | Every system you have worked on, with its results; export and import whole projects |
| Share | Optionally send chosen experiments to the maintainer for the community dataset (see below) |

A collapsible **assistant panel** sits on the right of every page (see [Assistant](#assistant)). The earlier Streamlit interface (`app/`) is kept only for reference.

### Downloads

- **Analysis page:** under every diagram, the figure as PNG, PDF or SVG (PDF and SVG are vector, for papers), its data as CSV (continuation points with eigenvalues, special points, Hopf/fold/fold-of-cycles curves, codimension-2 points, basin grids), and *Everything (zip)* with the figures, tables, system definition and settings.
- **Library page:** each dataset as a zip (`.npz` arrays + metadata + README) or as one CSV (`chunk, step, t, parameters, states`); each model as a zip (`model.pt`, learning curves, architecture, training settings, metrics, the system definition, SINDy's equations, a README on loading it); several models in one zip with a summary table.
- **Results page:** an analysis as a zip (comparison figure in PNG and PDF, scorecard as JSON, CSV and text, settings, log), or all the models it analysed.

Every long task runs as a separate process (`python -m nldlab.cli {train|analyse|system_analysis|crosscheck|autocheck|experiment|kuptsov|…} config.json --job DIR`), so you can close the browser tab while it runs; each job folder in `runs/jobs/` holds its configuration, log, status and outputs. Systems, datasets, models and results all live under `runs/`.

The recommender (`nldlab.assistant.recommend`) reads the equations: polynomial right-hand sides favour SINDy (the library contains the exact equations), odd symmetry turns on BifNet's symmetric mode, stiff or fast dynamics favour the Neural ODE with substeps, three or more states add multi-step training. It is rule-based and explains each rule it applies.

## Assistant

The **assistant panel** connects a language model to the platform. Before each answer it is given the facts NLD-Lab computed: the system and its exact analysis, the equilibria, the rule-based recommendations, any diagrams you computed, every trained model of the system with its metrics, the latest scorecards, the pass thresholds, and which cross-check tools and jobs are available. It is told to use only those numbers. When useful it proposes one next step as a card you start with a click — a training run, a comparison, a new system, a recorded finding, running the ground truth or a cross-check (AUTO-07p / BifurcationKit), changing the ranges, stopping a job, or a whole publishing or Kuptsov study. NLD-Lab checks every proposal (parameters exist and have ranges, settings and sizes are valid, models belong to one system) and starts nothing until you click; when a card's settings are off, the reasons go back to the model once so it can correct them. Every setting a card may use is generated from the code, so the model is never told about a setting that does not exist.

Choose the model in *Assistant settings*:

| Option | Setup | Notes |
| --- | --- | --- |
| Ollama (local, free, private) | Install from [ollama.com](https://ollama.com), then in a terminal `ollama pull qwen3.5:9b` | About 7 GB of GPU memory; use a smaller model if you train at the same time (a long study unloads it automatically). Nothing leaves your computer |
| Claude API | An API key from the Claude Console; paste it in the settings (kept for the session only) or set `ANTHROPIC_API_KEY` | Best quality for explanations and paper drafts; the facts (system, metrics) are sent to the API |
| OpenAI-compatible server | LM Studio, llama.cpp server, vLLM...; give its address (LM Studio: `http://localhost:1234/v1`) | Any local model these servers run |

Quick starts: *Explain this system*, *Read the latest scorecard*, *Plan the next experiment*, *Help write a system* (describe a system in words; it writes the equations as a system card), *Draft a results paragraph*. Conversations download as Markdown. Settings (without keys) are saved in `runs/assistant_settings.json`.

From Python:

```python
from nldlab import get_system
from nldlab.assistant import build_context, full_system_prompt, make_backend
llm = make_backend({"backend": "ollama", "model": "qwen3.5:9b"})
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
  systems/          parser, ODESystem class, benchmark library (13 systems)
  analysis/         equilibria, symbolic, continuation, lyapunov, two_param, cycles, basins
  data/             trajectory-chunk generation and sampling strategies
  models/           euler_map, mlp_map, neural_ode, bifnet, sindy
  training/         trainer, BifNet knowledge anchors
  compare/          trained models as analysable systems, replication scorecard, comparison plots
  auto07p.py        ground truth from AUTO-07p (Fortran)
  crosscheck.py     second opinion from BifurcationKit.jl (via juliacall)
  truth.py          the agreed ground truth, reconciled across the three tools
  ranges.py         tighter-range suggestions after an analysis
  findings.py       your own claims about a system, checked against the engine
  experiments.py    the publishing checklist in one run
  repro_kuptsov.py  reproduction of Kuptsov et al. (2026)
  assistant/        rule-based recommender; language-model backends, facts, prompts, validated action cards
  jobs.py           background jobs (train/analyse/ground truth/cross-check/experiment/…); cli.py runs them
  registry.py       local SQLite index of datasets and trained models
  project.py, project_io.py   per-system projects; export and import
  export.py, figdata.py, tex.py, plotting.py   downloads, figure data, LaTeX names, plots
  share.py, collect.py   optional community-dataset sharing and the maintainer side
web/              the web portal: server.py (FastAPI) and static/ (vanilla-JS UI, vendored Plotly/KaTeX/fonts)
app/              earlier Streamlit interface, kept for reference
tests/            checks against known analytical and published results, plus test_security.py
examples/         quick start; Paper 1 ground truth; training; analysing trained models
scripts/          environment check, PyTorch install, outside-tool installers, experiment runners
tools/            AUTO-07p build (created by the installer; not part of this repo)
runs/             generated projects, data, models and results (not committed)
```

## Roadmap

| Area | Status |
| --- | --- |
| Analysis engine: 1-parameter, 2-parameter, cycles, basins, codimension-2 | Done |
| Data generation (sampling strategies) and training (MLP map, Euler map, Neural ODE, SINDy, BifNet); local model registry | Done |
| Analyse trained models with the same tools; replication scorecard; parallel scoring | Done |
| Independent ground truth from AUTO-07p; BifurcationKit.jl cross-check; three tools reconciled | Done |
| Web portal, background jobs, rule-based recommender, assistant with one-click action cards | Done |
| Publishing checklist and Kuptsov (2026) reproduction, scripted and startable from the chat | Done |
| Full GPU experiment runs for the BifNet study: seeds, data sizes, sampling, ablations of the knowledge losses | In progress |
| v0.1 release (README, citation, third-party notices, cross-platform install) | In preparation |

## Current limitations

- Limit cycles and folds of cycles are computed for **2D systems** with a return map. Periodic-orbit continuation for higher dimensions (collocation) is planned for v0.2.
- Two-parameter curves are **sampled** slice by slice, not continued with defining systems; codimension-2 points are refined by bisection between slices.
- Symbolic analysis has a time limit and falls back to numerics when SymPy cannot solve the system.
- l1 uses Kuznetsov's normalisation; only its sign is convention-free.
- SINDy needs data sampled finely enough to resolve the fastest dynamics (dt = 0.001 for the van der Pol variants); at Paper 1's dt = 0.01 the stiff part of the region makes it pick up spurious terms.

## Security

NLD-Lab is a local tool, and its web server is built to stay that way. It binds to `127.0.0.1` and answers only your own browser on this computer: it refuses any request whose `Host` is not local (which blocks DNS rebinding) and any state-changing request that does not come from its own page, so another website open in your browser cannot read your data, change settings, or start jobs. API keys are kept in memory for the session only and never written to disk. Imported projects are opened safely — archives are checked for path traversal, model files load in PyTorch's `weights_only` mode, array data is read with `allow_pickle=False`, and analyses are recomputed rather than unpickled. Equations you type are parsed in a restricted namespace, not evaluated as code. These guards have regression tests in `tests/test_security.py`.

If a portal page was open from before you updated NLD-Lab, reload it once so it sends the header its buttons now require.

## Citing NLD-Lab

If you use NLD-Lab in your research, please cite it. GitHub's **"Cite this repository"** button (from
`CITATION.cff`) gives the citation in APA and BibTeX; each release also has a Zenodo DOI.

> Manasvee Baranwal. *NLD-Lab: a workbench for testing whether neural networks learn the bifurcation structure of
> nonlinear dynamical systems*, version 0.1.0 (2026). https://github.com/ManasveeBaranwal/nld-lab

## References

1. P. V. Kuptsov, A. A. Panyushev, N. V. Stankevich. Neural-network maps for two-parameter modeling of bistability and codimension-two bifurcations in two-dimensional flow dynamical systems. *Chaos* 36, 053138 (2026). <https://doi.org/10.1063/5.0332036>
2. D. Durstewitz, G. Koppe, M. I. Thurm. Reconstructing computational system dynamics from neural data with recurrent neural networks. *Nature Reviews Neuroscience* 24, 693–710 (2023). <https://doi.org/10.1038/s41583-023-00740-7>
3. Y. A. Kuznetsov. *Elements of Applied Bifurcation Theory*, 3rd ed. Springer (2004).

## License

MIT, see `LICENSE`. The web portal bundles a few third-party libraries and fonts (Plotly, KaTeX, Inter, JetBrains Mono, Material Symbols) that keep their own licenses; see `THIRD_PARTY_NOTICES.md`.
