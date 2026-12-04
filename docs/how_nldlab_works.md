# How NLD-Lab works: the nine pieces

*Written 4 December 2026. A plain-language guide to what NLD-Lab is made of, how each part works, what is our
own code and what is borrowed, and where the assistant (chat box) stops.*

---

## The idea in one paragraph

Most papers judge a learned model of a dynamical system by its trajectory error. NLD-Lab asks a harder
question: **does the model have the same bifurcations as the real system?** A model can predict trajectories
well and still put its Hopf point in the wrong place, get the stability wrong, or invent equilibria that do not
exist. NLD-Lab computes the true bifurcation structure, trains models on simulated data, analyses every model
the same way, and grades it against the truth.

```
1 Write the system → 2 Ground truth → 3 Training data → 4 Models → 5 Training runs
                                                                         ↓
          9 Portal (the website around all of it)    ←    7 Experiments ← 6 Scoring
                          8 Helpers: findings, assistant, sharing
```

| # | Piece | Job | Main code | Borrowed tools |
|---|---|---|---|---|
| 1 | Writing a system | equations → exact, fast and GPU forms; ranges | `nldlab/systems/` | SymPy, NumPy |
| 2 | Ground truth | the answer key | `nldlab/analysis/`, `truth.py`, `auto07p.py`, `crosscheck.py` | AUTO-07p, BifurcationKit, SymPy, SciPy |
| 3 | Training data | trajectory chunks | `nldlab/data/generate.py` | PyTorch (GPU) |
| 4 | Models | the learners | `nldlab/models/` | PyTorch, PySINDy, torchdiffeq |
| 5 | Training runs | jobs, records, seeds | `jobs.py`, `registry.py`, `nldlab/training/` | PyTorch, SQLite |
| 6 | Scoring | grade models on bifurcations | `nldlab/compare/` | PyTorch (derivatives) |
| 7 | Experiments | whole studies → reports | `experiments.py`, `repro_kuptsov.py` | – |
| 8 | Helpers | findings, assistant, sharing | `findings.py`, `assistant/`, `share.py` | Ollama / Qwen (optional) |
| 9 | Portal | the website | `web/` | FastAPI, Plotly, KaTeX, Tailwind |

Our scientific contributions: the scoring method (Piece 6), BifNet with knowledge losses (Piece 4), the
AUTO-07p-anchored ground truth with three-tool voting (Piece 2), and the reproducible experiment pipeline
(Piece 7).

---

## Piece 1 — Writing a system (`nldlab/systems/`)

**Purpose.** Turn typed equations into one object that every other piece uses.

1. **Reading the equations (`freeform.py`).** Accepts `x' =`, `dx/dt =`, `ẋ =`, LaTeX (`\dot{x}`,
   `\frac{dx}{dt}`), Greek letters, `^`/`**`/`²`, implicit multiplication (`2x`, `mu x`). Second-order equations
   (`x'' = ...`) are split into two first-order ones. States are the names with a derivative on the left;
   everything else is a parameter.
2. **Safety check (`parser.py`).** The text is never run as Python. Only a small character set is allowed and
   every name must be a state, a parameter, or an approved function (sin, cos, exp, tanh, ...).
3. **The system object (`system.py`, `ODESystem`).** Holds the system in three forms: symbolic (SymPy, for exact
   algebra), fast numerical (NumPy, for simulation and continuation) and PyTorch (GPU, for BifNet's training
   targets). First, second and third derivatives and parameter derivatives are exact, from the formulas.
4. **Ranges and region (`suggest.py`, our code, not a neural network).**
   - *Region* (box of states): 400 trajectories with random starts and random parameter values are simulated;
     escaping ones are dropped; the box covers the rest (1st–99th percentile) and every equilibrium, plus 15%.
   - *Parameter ranges*: first by exact algebra (`analysis/critical.py`: fold `det J = 0`, Hopf `trace J = 0`
     with `det J > 0`, Routh–Hurwitz in 3D, Bautin where l1 changes sign), keeping the condition as the stated
     reason; otherwise by a numerical scan of the "fingerprint" (number of equilibria, number stable) with
     bisection where it changes. It cannot see cycle bifurcations or chaos; `ranges.py` (Piece 2) refines later.
5. **Benchmark library (`library.py`).** 13 systems with known answers (saddle-node, pitchfork, transcritical,
   Hopf, Bautin, Bogdanov–Takens, van der Pol and two variants, Brusselator, FitzHugh–Nagumo, Duffing, Lorenz),
   used by the automated tests.

---

## Piece 2 — Ground truth: the answer key

**Purpose.** The true bifurcations of the system, against which every model is graded.

**Layer 1 — exact algebra** (`firstlook.py`, `symbolic.py`, `critical.py`; SymPy). Equilibria, stability,
conditions for fold/Hopf, codimension-2 points (BT, Bautin, cusp, zero-Hopf), in closed form when possible. Runs
in a separate process with a time limit. Used for the first look and range suggestions, not as the final truth.

**Layer 2 — NLD-Lab's numerical engine** (our code, ~1,700 lines, textbook methods from Kuznetsov, *Elements of
Applied Bifurcation Theory*; NumPy and SciPy as calculators). It exists because it must analyse **neural
networks** as well as equations, the same way.

| Tool | File | Method |
|---|---|---|
| Equilibria | `equilibria.py` | multi-start Newton; stability from Jacobian eigenvalues |
| Following equilibria | `continuation.py` | pseudo-arclength continuation; detects fold (tangent turns), branch point (determinant sign change), Hopf (complex pair crosses the imaginary axis); branch switching |
| Criticality | `lyapunov.py` | first Lyapunov coefficient l1, Kuznetsov eq. 3.20, exact 2nd/3rd derivatives |
| Cycles (2D) | `cycles.py` | Poincaré return map on a ray; cycles where P(r) = r (finds unstable ones too); fold of cycles where two meet; extra samples next to Hopf points; a "cycle end" (stable cycle vanishing without partner) only where a saddle exists and not at a Hopf point |
| Two parameters | `two_param.py` | slices in p2, 1D diagrams in p1; Bautin, BT and cusp found between slices and refined by bisection |
| Basins | `basins.py` | vectorised RK4 on a grid of starting points |

**Layer 3 — two outside tools** (not our code; our connection code translates, runs and reads them back):
AUTO-07p (Doedel et al., Fortran, the field's standard) via `auto07p.py`, and BifurcationKit.jl (Veltz, Julia)
via `crosscheck.py`. All three tools are numerical continuation programs written independently.

**Layer 4 — the vote** (`truth.py`). AUTO-07p is the judge (decision of 2 Dec). Each point gets a status:
*agree* (all three), *auto* (one differs, AUTO stands), *recheck* (two differ → AUTO rerun in a ±5% window with
finer settings → confirmed / corrected / found / unresolved). Saved as `truth.json`. Before comparing, tool
artefacts are removed (`crosscheck.clean_points`): a branch point exactly at a range end, and a fold sitting on a
branch point (a pitchfork seen from its side branch).

**What comes from where when a model is graded:**

| Part | Source |
|---|---|
| Hopf curve position, Bautin and BT points, fold-of-cycles curve | AUTO-07p |
| l1 along the Hopf curve (super/sub) | NLD-Lab engine (AUTO gives it at single points; they agree there) |
| Fold curve of equilibria | NLD-Lab engine (agrees with AUTO on all test systems) |
| Stability over a grid, spurious equilibria | NLD-Lab engine |
| Cycle end (homoclinic loop) | NLD-Lab engine |

**Verified (3–4 Dec):** all three tools agree on Bogdanov–Takens, Bautin (`Td_1e`), Lorenz (Hopf at
ρ = 24.7368 = 470/19), `td_check_2`; NLD-Lab and AUTO-07p agree on `vdp_bautin`.

**Range trimming (`ranges.py`).** After the full analysis, if over 5% of a range has no equilibria (and in 2D no
cycles), it suggests cutting only the empty side, keeping every bifurcation with a margin ("Use these ranges").

---

## Piece 3 — Training data (`nldlab/data/generate.py`)

**Method** from Kuptsov, Panyushev & Stankevich, *Chaos* 36, 053138 (2026); our code; runs on the GPU.

One **chunk**: random parameter values from the ranges → random starting point in the region → 10 RK4 steps of
dt = 0.01 of the true equations (with sub-steps for accuracy, local error ~3×10⁻⁶) → dropped if it blows up.
100,000 chunks (20,000 quick).

**The model never sees a sequence as input.** Each chunk is cut into 10 pairs:
*(position now + parameters) → position one step later*. With rollout = k (5 for 3D systems) the model is run k
steps on its own predictions and compared with the true k positions. Sequences are needed for rollout training,
for SINDy (speeds from 4th-order central differences), to match real measured data, and to match Kuptsov et al.

**Starting points:** `uniform` (Kuptsov sample 1), `exclude_box` (sample 2), `boundary` with a transient
(sample 3).

**Parameter values:** `uniform` (each region of the parameter plane gets data in proportion to its area) or
`balanced` (half the data split equally between regions of different equilibrium structure, half by area).
Bogdanov–Takens example: the small region with a stable equilibrium (9% of the plane) gets 9% uniform vs 21%
balanced. No difference in results on that system.

**Split:** 80% train / 20% validation by default, optional test share. Saved as `.npz` + `.json` with the seed
and settings, so every dataset can be recreated exactly.

---

## Piece 4 — The models (`nldlab/models/`)

Every model: **(state, varied parameters) → state after dt**. Inputs are scaled to similar sizes, the output by
the typical speed. *Maps* learn the jump (`next = now + dt · g`); *rate models* learn dx/dt and are stepped with
RK4. For a map, fixed points are g = 0 and stability uses multipliers eig(I + dt ∂g/∂u).

| Model | Form | Size (2D, 2 params) | Source | Code |
|---|---|---|---|---|
| SINDy | sparse polynomial for dx/dt (STLSQ), degree = the equations' degree | a few terms | Brunton, Proctor & Kutz, *PNAS* 2016 | PySINDy (Kaptanoglu et al., *JOSS* 2022) + our backup |
| MLP map | 2×64 tanh MLP gives the jump | ~4,600 | standard | ours |
| Euler map | per-state network, Eq. (8): `b·tanh(a·u_i + c + tanh(A·u_others + B·p + d)) + γ`, 100 units | ~1,400 | Kuptsov et al. 2026 | ours (inputs scaled; otherwise Eq. 8) |
| Neural ODE | 2×64 tanh MLP gives dx/dt; RK4 with gradients through the steps | ~4,600 | Chen et al., *NeurIPS* 2018 | ours + torchdiffeq |
| **BifNet** | 3×64 tanh network; parameters steer every layer (FiLM: per-layer scale and shift from a 32-unit net, starting at identity); optional odd symmetry `½[net(u) − net(−u)]`; trained with knowledge losses | ~21,400 | FiLM: Perez et al., *AAAI* 2018; physics-informed losses: Raissi et al. 2019; derivative matching: Czarnecki et al. 2017 | **ours** |
| BifNet plain | identical, knowledge losses off | ~21,400 | control | ours |

**BifNet's knowledge losses** (targets computed from the true equations before training):

```
loss = trajectory  + 1.0 · L_eq  + 0.1 · L_jac  + 0.01 · L_far
```
- `L_eq`: the jump must be zero at true equilibria (200 random parameter points, all equilibria found there).
- `L_jac`: the local slope must match the true one; for a map the target is (e^{dt·J} − I)/dt. Model slope by
  central differences, differentiable in the weights.
- `L_far`: behaviour at 4,096 points between the region and a box twice as large, relative error. Targets the
  spurious fixed points Kuptsov et al. found.

**Training settings** (`training/trainer.py`): Adam lr 1e-3 with cosine decay to 1e-5, batch 1000, MSE (MAE for
the Kuptsov reproduction), 300 epochs (60 quick), early stop after 40 epochs without validation improvement, the
best validation weights kept.

**Open points for the paper:** a size-matched MLP (~21,000 weights) to separate FiLM from size; a small
sensitivity test of the loss weights; a literature check before calling BifNet new; verify every reference.

---

## Piece 5 — Training runs (`jobs.py`, `registry.py`, `training/`)

- **Jobs.** Every long task (training, analysis, Compare, cross-checks) runs as a separate background process:
  `python -m nldlab.cli <kind> config.json --job runs/jobs/<name>`. Its folder holds `config.json`,
  `status.json` (progress, read by the portal), `log.txt`, `pid.txt` (for the Stop button).
- **One training job:** make the data once (shared by all models and seeds) → split → fine dataset for SINDy
  (dt ≤ 0.001) and BifNet's knowledge targets → train each model × each seed on the GPU → 1-step and 10-step
  errors (and test errors) → save with a run number.
- **Registry** (`runs/registry.sqlite` + `runs/datasets/`, `runs/models/<id>/`): every dataset and model is
  numbered with all its settings, seed, timing and errors, so every result can be traced.
- **Seeds** fix the starting weights, batch order and validation split, not the data.
  *Same seed, data and settings → byte-identical model* (35 runs on `td_check_2` were 12 distinct models): the
  Train page warns about used seeds, and Compare hashes model files and scores each distinct model once.
  *Verdicts flip with the seed* (4 of 5 neural types on `td_check_2`): always 3 seeds, report "k of 3".
- The user's findings can add training targets (equilibria → BifNet targets; cycles → extra chunks).

---

## Piece 6 — Scoring (`nldlab/compare/`), the core of the paper

**The adapter (`learned.py`).** `LearnedSystem` makes a trained network look like an equation to the engine,
with exact derivatives from automatic differentiation (float64). Maps are analysed as maps (multipliers;
Neimark–Sacker criticality formula); cycles by a return map that iterates the model itself. SINDy is analysed
exactly through its equations. So the **same engine** analyses the truth and every model.

**Sampling the plane.** 9 slices in p2 (5 quick) plus 12 fold-of-cycles slices (8 quick), placed off round
numbers.

**Metrics** (errors as fractions of the parameter range):

| Metric | Question | Pass |
|---|---|---|
| `hopf_err_rel` | Hopf curve in the right place? (mean over slices) | ≤ 5% |
| `hopf_found` | share of true Hopf points reproduced (within 25% on the same slice) | ≥ 95% |
| `type_agree` | super/subcritical right? (sign of l1) | ≥ 95% |
| `gh_err` | Bautin point distance (∞ if the model has none) | ≤ 5% |
| `lpc_err_rel` | fold of cycles in the right place? | ≤ 5% |
| `lpc_found` | cycle window (Hopf → fold of cycles) on the right side and width right within 50%; windows < 0.2% of the range not scored | ≥ 90% |
| `cyc_end_err_rel`, `cyc_end_found` | stable cycle ends at the homoclinic loop in the right place? | ≤ 5%, ≥ 90% |
| `stability_agree` | stability of equilibria right over a parameter grid? | ≥ 95% |
| `extra_fixed` | invented equilibria in a box 1.5× the region | 0 |
| `prob_mae` (optional) | convergence-probability charts (Kuptsov's view) | reported |

**Verdict:** a model *replicates* the system only if every applicable metric passes. The report lists every
failure with its value. **Threshold sensitivity:** every verdict is re-judged at strict (3%, 97%, window 25%),
default (5%, 95%, 50%) and lenient (10%, 90%, 100%).

**Speed:** models are scored in parallel processes (up to 8 here; `td_check_2`, 12 models: 77 → 14 min);
byte-identical models are scored once.

---

## Piece 7 — Experiments (one command per paper result)

**`experiments.py`** (`scripts\run_experiments.bat SYSTEM [quick]`): ground truth → BifurcationKit cross-check
→ every recommended model × seeds 0, 1, 2 (balanced sampling) → BifNet and BifNet plain again with uniform
sampling → one Compare → `report.md` + `results.json`: cross-check, replication k of 3, BifNet vs control,
balanced vs uniform, threshold sensitivity, failures run by run. Settings: tiny (pipeline test), quick (20,000
chunks, 60 epochs, ~1.5 h), full (100,000 chunks, 300 epochs, ~5–7 h per system).

**`repro_kuptsov.py`** (`scripts\run_repro_kuptsov.bat [quick]`): their system (`vdp_bautin`), their Euler map
and exact settings (N_h 100, 1e5 + 2.5e4 chunks of 10, dt 0.01, batch 1000, Adam 1e-3 constant, MAE, 1000
epochs), their samples, 3 seeds; compared with the numbers stated in their paper and scored.

**Results so far:**
- Bogdanov–Takens (quick): SINDy, BifNet, BifNet plain 3 of 3; MLP map and Neural ODE 2 of 3 (a spurious
  equilibrium); Euler map 0 of 3 (Hopf curve ~6% off in every seed). BifNet halves the Hopf error of its control.
- Kuptsov reproduction (full, 1000 epochs, AUTO-07p truth): 0 of 6 maps replicate. Multiplier 0.9916 (paper
  0.9910, true 0.99114); 2–3 fixed points (paper 5, true 1); Bautin point near the true (0, 0), not their
  (−0.27, 2.5). Training error is low, the bifurcation structure is wrong: the paper's central point.

---

## Piece 8 — Helpers

**Findings (`findings.py`).** The user's own claims in words ("subcritical Hopf at mu = 2 when nu = 1") become
structured claims, are checked by the engine (agrees / disagrees, with the found values), and can be used in
training and as extra scorecard checks. Stored in `runs/projects/<system>/findings.json`.

**Assistant (`nldlab/assistant/`).** A chat panel. Backends: Ollama on this PC (`qwen3.5:9b`, nothing leaves
the computer), the Claude API, or any OpenAI-compatible server (keys kept in memory only). Before every answer it
receives a facts sheet of everything computed (`context.py`) and is told to use only those numbers. It can
propose four kinds of action cards (see the next section); nothing runs until the user clicks.

**Projects and sharing.** `project_io.py` exports/imports one system as a zip (definition, analysis, models,
scorecards, chat; models opened in safe mode, analysis recomputed on import). `share.py` builds an opt-in
contribution zip with consent, license and a private withdrawal key; nothing is sent automatically (the user
sends the email). `collect.py` (maintainer side) checks received zips defensively. `export.py`: figures, CSV and
bundles.

---

## Piece 9 — The portal (`web/`)

A local website at `http://127.0.0.1:8600`, started by `NLD-Lab.bat`. Server: FastAPI (`web/server.py`, all
`/api/...`). Pages: plain JavaScript modules (`web/static/js/`). Look: Tailwind CSS, Google Stitch "soothing"
design. Plots: Plotly. Maths: KaTeX. Everything is stored locally, so it works offline.

Layout: system panel (left, 280 px), page (centre), assistant (right, 360 px). Pages: **System** (equations,
ranges), **Analyse** (ground truth, three tools side by side, diagrams, range card, findings), **Train** (models,
data, seeds, live progress), **Compare** (scorecards and plots), **Library** (benchmark systems), **Projects**
(export/import), **Share** (opt-in contributions). Rules: all maths in KaTeX; every plot downloadable as
PNG/SVG/HTML/CSV on white.

---

## What the assistant (chat box) can and cannot do, and why

### How it works today

The assistant is a language model that writes text. It cannot run anything itself. To make something happen it
writes a small JSON block; NLD-Lab checks the block (`assistant/actions.py`) and shows it as a **card**; the work
starts only when the user clicks the card's button (`/api/chat/action` in `web/server.py`).

**Only four kinds of card exist:**

| Card | What it can do |
|---|---|
| `train` | start a training job: varied parameters, data (n_chunks, chunk_len, dt, sampling, exclude, transient, p_ranges, region), up to 12 models of the 5 kinds with architecture and training settings, up to 10 seeds, split |
| `analyse` | score existing models (run ids, quick, fold of cycles on/off, probability charts on/off) |
| `system` | create a new system and switch to it |
| `finding` | record and check a claim about the system |
| `groundtruth` | run the ground-truth analysis of the current system (engine, then AUTO-07p, then the truth) |
| `crosscheck` | run AUTO-07p or BifurcationKit on the current system |
| `ranges` | change values, parameter ranges or the state region (card shows old → new), or take the range suggestion |
| `stop` | stop one running job (only when you ask) |
| `experiment` | the publishing checklist on the current system (quick / full, seeds, cross-check on/off) |
| `kuptsov` | the Kuptsov et al. reproduction on vdp_bautin (quick 200 / full 1000 epochs, samples, seeds) |

### Why a request in the chat box often does nothing

1. **Anything outside the cards has no route.** Since Phase 2 the ground-truth analysis, both cross-checks,
   changing ranges and stopping a job have cards, and since Phase 3 the experiments and the Kuptsov
   reproduction. Still without one: deleting or exporting runs, changing scorecard thresholds.
2. **Some real settings were rejected by the checker** (fixed in Phase 1, see below): balanced sampling was
   refused and analysis options such as the number of slices were dropped.
3. **The model only knows what its instructions list.** Before Phase 1 the instructions missed settings the
   code accepts (loss = MAE, lr_min, the Neural ODE solver, BifNet's `film_hidden`, activation functions,
   balanced sampling). Now the list is generated from the code.
4. **New methods need new code.** A new loss term, a new model type, a new sampling rule or a new scoring rule
   is a change to NLD-Lab's Python code. The assistant cannot edit code, by design: it is an in-app helper,
   not a programmer.
5. **The local model is small.** `qwen3.5:9b` sometimes writes JSON with a wrong field name or format. Since
   Phase 4 the checker's reasons go back to it once and it rewrites the card (see below).
6. **By design, nothing starts without a click** (the agreed rule: nothing happens automatically).

### Phase 1 done (4 Dec)

- Accepted now: `param_sampling` (uniform / balanced; "sampling: balanced" is read as balanced parameter
  sampling, with a note on the card), `loss` mse/mae checked, comparison options `slices`, `score_against`,
  `use_findings`. `val_frac` is refused on purpose (the split sets it).
- The AI's instructions now carry a SETTINGS list generated from the code (`prompts.settings_reference()`):
  every data setting, training setting (with the job's real defaults), every model's architecture options,
  comparison options and limits. A new setting in the code appears there automatically.
- A card the AI writes with broken JSON or an unknown action is shown as "Card that could not be used", with
  the reason, instead of vanishing.
- Listing the same model several times (with the same seeds: byte-identical copies) gives a warning on the card.

### Phase 2 done (4 Dec)

Four new cards: `groundtruth`, `crosscheck`, `ranges`, `stop` (table above). Rules agreed with you:

- `ranges` applies when you click; the card first lists every change as old → new (names typeset), and says
  the analysis will be out of date. A request that changes nothing is refused.
- `stop` is proposed only when you ask. With one running job the card takes it; with several and no name it
  refuses and lists them; it says which other jobs keep running.
- Starting an analysis or check beside another heavy job gives a memory warning, not a refusal. Refused:
  a second ground-truth analysis of the same system while one runs (both would write the same files), a
  cross-check with no analysis, a tool that is not installed. A cross-check against an out-of-date analysis
  gives a warning.
- The AI's facts now list the installed tools, the running jobs and the range suggestion.
- Every card is checked again at the click (jobs, tools or the system may have changed since it was written).

### Phase 3 done (4 Dec)

- `experiment` and `kuptsov` cards start the same code as `run_experiments.bat` / `run_repro_kuptsov.bat`,
  now as portal jobs (`nldlab.cli experiment|kuptsov`): they appear in the Jobs list with a progress bar and
  the live training line (model, seed, epoch), can be stopped there, and give the report path when done.
  The `.bat` scripts still work as before.
- The card shows an estimated time from earlier runs on this PC (Kuptsov: 1.45 s per map and epoch;
  experiments: measured on bogdanov_takens) and refuses to start while a training, comparison or other study
  runs (they share the GPU).
- Before the study starts, the assistant's own Ollama model is unloaded from the GPU (it reloads at the next
  question). Other Ollama models (for example a 35b one you use elsewhere) are not touched, but they take GPU
  memory too: close them before a long study.

### Phase 4 done (4 Dec)

- When a card fails the check for a reason a rewrite can fix (wrong setting name, wrong format, broken JSON),
  NLD-Lab sends the reasons back to the model once, and the corrected card replaces the failed one, marked
  "corrected by the assistant after NLD-Lab's check (...)". The panel shows "the assistant is correcting it"
  meanwhile (3-10 s with qwen3.5:9b). Nothing starts: you still click.
- Not sent back: reasons a rewrite cannot fix (a job is running, a tool is not installed, no analysis yet);
  the card just says why.
- A correction must keep the request: the same system name, the same varied parameters, the same model ids.
  (In the test the 9B model once "corrected" a broken system card by copying the Duffing example from its
  instructions; such a correction is not used.) Identical cards in one answer are shown once.
- The instructions list the mistakes seen before (balanced sampling in the wrong field, repeated models,
  setting names that do not exist).
- Seen in the live test and not fixed by this: the model sometimes drops a part of the request without saying
  so (an unsupported "optimizer" or "dropout" is left out silently, which is right; a request for "medium"
  experiments became "quick"). Read the card before clicking: it shows what will actually run. A confusing
  request once made it write for 7 minutes; the Stop button in the chat ends that.

### What could be added (to discuss first)

- A limit on the length of the model's answer (to stop a runaway reply automatically).
- A card for scoring options (thresholds for one report).
- Every new card would still need a click to start.

New training methods or model types are changed in the code itself (with Claude Code), then become available to
the assistant once its instructions and checker are updated.
