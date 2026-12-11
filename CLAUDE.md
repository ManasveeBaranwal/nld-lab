# NLD-Lab — notes for Claude Code

NLD-Lab is a local, offline tool for data-driven nonlinear dynamics research (owner: Manasvee Baranwal, Dept. of Energy Science and Engineering, IIT Bombay; "Naman" in older notes is the same person).
The user types an ODE system → NLD-Lab computes its exact/numerical bifurcation structure (the
"ground truth") → trains ML models on simulated trajectories → scores every model on whether it
reproduces the true bifurcations (not just its training error). Aim: a GitHub release and a paper.

## Machine and environment
- Windows, RTX 4060 (8 GB), 32 GB RAM. Project folder: `E:\pc\nld nn builder` (git repo; public at https://github.com/ManasveeBaranwal/nld-lab, published 4 Dec 2026).
- Python env: miniforge env `nldlab` at `%USERPROFILE%\miniforge3\envs\nldlab` (see `environment.yml`).
  Always run Python as `%USERPROFILE%\miniforge3\envs\nldlab\python.exe` (scripts set PATH for its DLLs).
- Start the app: double-click `NLD-Lab.bat` (project root): starts the Ollama tray app if port 11434 does not answer,
  stops any old server on 8600 (so new code is always loaded), runs the server in the foreground; closing the window
  closes NLD-Lab, Ollama stays running. Older: `scripts\run_app.bat` → FastAPI server `python -m web.server` on http://127.0.0.1:8600
  (`NLDLAB_PORT`, `NLDLAB_RUNS`, `NLDLAB_OPEN=0` env vars). The old Streamlit UI is
  `scripts\run_app_old_streamlit.bat` (`app/`), kept only for reference.
- Tests: `python -m pytest -q -m "not slow"` (~5 min, ~150 tests; AUTO-07p tests skip when it is not built). `-k name` for a subset.

## Layout
- `nldlab/systems/` — parser (x' =, dx/dt =, LaTeX, 2nd order), `ODESystem` (sympy + lambdified f, jac), benchmark library.
- `nldlab/analysis/` — ground truth: `firstlook.py` (exact, before values: equilibria, stability, conditions,
  codim-2 BT/ZH/Bautin/cusp, parameter plane regions, suggested ranges; `ENGINE` constant is part of the cache key),
  `continuation.py` (1-param diagrams), `cycles.py` (planar return-map cycles, fold of cycles), `two_param.py`,
  `basins.py`, `critical.py`, `symbolic.py` (+ `_symbolic_worker.py` subprocess with timeout).
- `nldlab/models/` — `sindy.py` (backend "auto"/"pysindy"/"nldlab"), `nets.py` (BifNet, BifNet plain, Euler map,
  MLP map, Neural ODE with torchdiffeq `solver`; no ESN). `nldlab/training/` trainer + BifNet anchors.
- `nldlab/compare/` — `scorecard.py` (metrics, THRESHOLDS, replicates verdict), learned-model analysis, plots.
- `nldlab/jobs.py` — every long task is a subprocess job: `python -m nldlab.cli {train|analyse|system_analysis|firstlook|ai_look|crosscheck|autocheck|explore} config.json --job runs/jobs/<name>`;
  each job dir has config.json, status.json, log.txt, pid.txt. `runs/` holds projects, models, datasets, jobs, registry.sqlite.
- `nldlab/ranges.py` — after an analysis, if >5% of a parameter range has no equilibrium (planar: no cycles either),
  `suggest()` cuts only the empty side, keeping every fold, Hopf point, cycle, codim-2 point, curve and truth point
  with a margin. `/api/range_suggestion` → card on the Analyse page ("Use these ranges").
- `nldlab/findings.py` — the user's own analysis ("subcritical Hopf at mu = 2"), checked against the engine, used in training and scoring.
- `nldlab/crosscheck.py` — second opinion from BifurcationKit.jl via juliacall (installed by `scripts\install_bifurcationkit.bat`).
  The Julia part has NOT been run yet on a real machine: verify it first and fix the API calls if needed
  (BifurcationKit 0.9 source was used as reference).
- `nldlab/auto07p.py` — third opinion from AUTO-07p (Fortran). `scripts\install_auto07p.bat` creates conda env
  `nldlab-auto` (gfortran, make, git), clones AUTO-07p into `tools/auto-07p` (not ours: keep it out of git) and runs
  `scripts/build_auto07p.sh` (compiles `src/*.f90` to `tools/auto-07p/lib/*.o`; AUTO's configure does not work on Windows).
  Per system it writes FUNC/STPNT with sympy `fcode`, links `nld.exe` and runs it with `fort.2` (keyword constants).
  Job `autocheck` → `runs/projects/<name>/auto_check.json`; `/api/autocheck`. Gotchas: NPAR ≥ 36; l1 only appears in
  the d-file during an ISW=2 Hopf run (uses a dummy parameter); the LPC curve needs AUTO's two-stage `plp` restart;
  curves are followed with ICP in both orders, because a BT that sits on a turning point in mu is reported only as LP.
  Both outside tools share `crosscheck.compare(..., tool=)` (incl. `_compare_lpc` for the fold-of-cycles curve);
  the Analyse page shows NLD-Lab / BifurcationKit / AUTO-07p in a "Three tools side by side" table.
- `nldlab/assistant/` — local LLM assistant (Ollama / Claude API / OpenAI-compatible), action cards, prompts.
  Cards: train / analyse / system / finding, and (Phase 2, 4 Dec) groundtruth / crosscheck / ranges / stop, which
  get jobs, installed tools, analysis status and the range suggestion from `server._action_ctx` and are checked
  again at the click (`actions.py`: DATA_KEYS, ANALYSE_KEYS, TRAIN_NOT_SETTABLE, RANGES_KEYS). Phase 3: experiment /
  kuptsov cards = job kinds `experiment`/`kuptsov` (`jobs.run_experiment/run_kuptsov`; `jobs.SubStatus` passes each
  step's progress and live line to the study's job); refused while a GPU job runs; `server._unload_assistant_model`
  frees the assistant's Ollama model from the GPU before the start. Phase 4: a card with a fixable error (not
  `Action.blocked`, i.e. not "a job is running" etc.) goes back to the model once (`server._correct_once`,
  marker U+2063 in the stream); the correction is used only if it passes and keeps `actions.IDENTITY`.
  The prompt's SETTINGS list is generated from the code (`prompts.settings_reference()`); unusable ```nldlab blocks
  become "invalid" cards with the reason. Plan for more cards: `docs/assistant_actions_plan.md` (Phases 1-4 done).
  Guide to the whole program: `docs/how_nldlab_works.md`.
- `nldlab/tex.py`, `nldlab/figdata.py` — LaTeX names/equations and JSON figure data for the web UI.
- `web/server.py` — FastAPI API (all `/api/...`). `web/static/` — vanilla JS ES modules (`js/app.js`, `js/util.js`,
  `js/plots.js`, `js/lookview.js`, `js/assistant.js`, `js/pages/*.js`), Plotly, KaTeX, fonts all vendored (offline).
  CSS is Tailwind compiled to `web/static/css/app.css` from `web/build/input.css` + `tailwind.config.js`:
  after adding Tailwind classes run, from inside `web/build`: `npx -y tailwindcss@3.4.17 -c tailwind.config.js -i input.css -o ../static/css/app.css --minify`
  (needs Node; pin v3 — plain `npx tailwindcss` fetches v4, which has no CLI; run from `web/build` because the config's `content` paths are relative to it, otherwise the CSS is emptied).
- UI design: Google Stitch "soothing" design — tokens in `web/build/input.css` (surface #F6F4EF, primary #0F766E,
  280px left system panel, 360px right assistant). Pages: System, Analyse, Train, Compare, Library, Projects, Share.
  Reference: `NLD-Lab — portal structure for UI design (v2).md`.

- `nldlab/experiments.py` + `scripts\run_experiments.bat SYSTEM [quick]` — the publishing checklist in one run:
  ground truth, cross-check (if juliacall), every recommended model x seeds 0,1,2 (balanced sampling), BifNet and
  BifNet-no-knowledge again with uniform sampling, one comparison, then `runs/experiments/<system>-<date>/report.md`
  (k-of-3 seeds replicate, BifNet vs control, balanced vs uniform, threshold sensitivity at 3/5/10%) + results.json.
  Note: "bifnet_plain" is trained as kind "bifnet" with w_eq = w_jac = w_far = 0 (same as web/server.py train_setup).
- `nldlab/repro_kuptsov.py` + `scripts\run_repro_kuptsov.bat [quick]` — reruns Kuptsov, Panyushev & Stankevich,
  Chaos 36, 053138 (2026) with our Euler map on `vdp_bautin` (their model 4) using their exact training settings
  (N_h 100, 1e5+2.5e4 chunks of 10, dt 0.01, batch 1000, Adam 1e-3 constant, MAE, 1000 epochs), samples 1/2/3a/3b/3c
  of their Table IV, and compares with their stated numbers: Bautin point of their map (-0.27, 2.5) vs true (0, 0);
  fixed point (0.0167, 0.0044) with |multiplier| 0.9910 (true 0.99114) at mu=4, lam=-1.78; 5 fixed points (Table III).
  Writes `runs/repro_kuptsov/<date>/report.md`.


## Rules (agreed with the user — keep them)
- All maths in the UI is typeset with KaTeX (data-tex attributes, `tex.py`), never plain "bookish" text.
- Plots: Plotly, white background, downloadable as PNG/SVG/interactive HTML/CSV.
- Sharing (Share page) is opt-in only; nothing is ever sent automatically. Never load others' pickles: torch `weights_only`,
  recompute analysis on import. Keep received contributions out of the repo.
- Never save API keys to disk (session memory only). Never overwrite the user's `nldlab/share_config.json`.
- Local-server guard (5 Dec, `server.request_refusal`): every request must have Host 127.0.0.1/localhost/::1 (stops
  DNS rebinding); every POST/PATCH/DELETE needs the header `X-NLDLab: 1` and no foreign Origin. Pages send it via
  `util.js` `api.*` / `OWN`; any new raw `fetch(..., {method: "POST"})` must add `headers: OWN`. Never add CORS
  middleware. Stop checks the process command line (`_is_job_process`) before killing (Windows reuses PIDs).
  Tests: `tests/test_security.py`.
- Don't touch or close the user's other terminal windows without asking.
- Ask before big rewrites; the user often wants to discuss first ("don't make anything until asked").
- Explain results in plain words; the user is a researcher, not a web developer.

## Status (3 Dec 2026)
- Web app rebuilt to match all five Stitch screens; tested end to end headless.
- Verified test systems (exact answers known):
  - `bt_test`: x' = y, y' = mu + nu*x + x^2 - x*y (Bogdanov–Takens). Engine gives supercritical Hopf at mu = 0
    (l1 = -0.25), fold mu = nu^2/4, BT at (0, 0), stable cycles only, no fold of cycles.
  - Bautin normal form (project `Td_1e` on the PC): fold of cycles exact (mu = -nu^2/4), GH at origin; SINDy replicates;
    neural models replicate everything except one fold-of-cycles point next to the Bautin point.
- GROUND TRUTH = AUTO-07p (user's decision, 2 Dec; NLD-Lab's engine to be revised later to match AUTO-07p).
  `nldlab/truth.py`: Analyse runs AUTO-07p by itself at the end (`_auto_and_truth` in jobs.py, ~1 s) and builds
  `projects/<name>/truth.json`: every AUTO point with NLD-Lab's and BifurcationKit's values and a status —
  agree / auto (1 tool differs: AUTO stands) / recheck (2 differ, or both find a point AUTO missed) → AUTO rerun in
  a ±5% window with `fine=True` (DS/5, NTST 100, EPS 1e-10) → confirmed / corrected / found / unresolved.
  BifurcationKit votes only if its run matches the analysis fingerprint (re-built after each BK run).
  Compare: `scorecard(..., truth_override=)` moves true Hopf points onto AUTO's Hopf curve (keeps NLD-Lab l1),
  takes Bautin/BT and the LPC curve from AUTO (`apply_to_curves`); result has `truth_source`. Training anchors
  come from the true equations and are unaffected. Analyse page top table = "Ground truth" (`/api/truth`).
- Cycle search near Hopf points (2 Dec): `cycles.cycle_values` adds samples at ±(0.05…3.2)% of the range on both
  sides of every Hopf point (1D diagrams, Explore, LPC slices incl. the model scorecard via `hopf=`), because cycle
  windows can be far narrower than the grid (`td_check_2`: stable cycles only for 0.4611 < mu < 0.4656 at nu = 1).
  `cycle_fold`/`cycle_fold_curve` re-centre the return map on the focus at the bracket (it used the slice's default p1).
  A large stable cycle that vanishes with no visible partner away from a Hopf point (fold glued to a repelling
  homoclinic loop) is bisected and recorded with `edge=True`. `td_check_2` now matches AUTO-07p 5/5 points, 17/17 cycles.
  Cross-check comparisons are recomputed on page load (`_recompare`): repeated points merged, BK "branch point" at a
  fold named fold. AUTO's "fold of cycles" where the period blows up is a homoclinic loop, not a fold.
- Recent fixes: bogus "unstable cycle" from escaping trajectories filtered (cycles.py); fold-of-cycles 10× faster
  (return-map centre follows the focus, "settled" event); scorecard ignores fold-of-cycles points closer to the Hopf
  curve than the tolerance (`lpc_found_all` keeps the raw share); quick compare uses 8 LPC slices.

- Seeds and fold-of-cycles scoring (3 Dec): retraining with the same seed, data and settings gives a byte-identical
  model (`td_check_2`: 35 runs were only 12 distinct models). Compare hashes model files (`jobs._identical_runs`) and
  scores each distinct model once (`identical_to` in metrics, `res["identical"]`); Train page warns about used seeds
  (`/api/train/used_seeds`, "Use unused seeds"). Fold of cycles is now scored by the cycle window = fold of cycles
  minus Hopf point on the same slice, model vs truth (`lpc_window_err`; `lpc_found` = right side and width within
  `LPC_WINDOW_REL` 50%; windows thinner than `LPC_GAP_FLOOR` 0.2% of the range are not scored). The old rule
  (ignore points within 5% of the range from Hopf) skipped every point of `td_check_2`, whose window is ~0.005 wide.
  `bifurcation_curves` scans the Hopf curve at the LPC slices too, so both ends of the window are on one slice.
  The verdict flips with the seed for 4 of 5 neural model types on `td_check_2`: always use several seeds.
- Parallel Compare (3 Dec): `scorecard(..., workers=)` scores each model in its own process (`score_one`, models
  passed as picklable `compare.learned.RunRef`, loaded in the worker; 1 thread per worker; serial fallback if the
  pool fails). `run_analyse` uses min(8, cores/2 - 1) workers (`cfg["workers"]` overrides). td_check_2, 12 models:
  77 -> 14 min, identical scores. Scripts that call it need an `if __name__ == "__main__"` guard (Windows spawn).
  Scorecard stores `lpc_window_rel` (per scored fold-of-cycles point) so `lpc_found_at(rel, tol)` can re-score the
  cycle-window tolerance; experiments.py threshold sensitivity uses 25/50/100%.

- Publishing checklist (user's list): (1) cross-check agrees with BifurcationKit on bt_test, Bautin, a 3D system —
  DONE 4 Dec (all three tools agree: BT 3/3 + 8/8 cycles, Td_1e 3/3 + 14/14 cycles, lorenz pitchfork rho=1 and
  subcritical Hopf rho=24.7368 = exact 470/19, td_check_2 5/5); (2) ground truth exact on bt_test & Bautin — DONE; (3) threshold sensitivity — on the Td_1e scorecard
  SINDy, Neural ODE, both BifNet-no-knowledge pass at 3/5/10%; Euler map and BifNet fail at 3% only (GH error ~4%);
  (4) seeds, (5) BifNet vs control, (6) balanced vs uniform — scripted in experiments.py, tested at tiny scale
  (pipeline works), real runs pending on the user's GPU; (7) Kuptsov comparison — FULL run (1000 epochs) DONE 4 Dec, 2.5 h on GPU: runs/repro_kuptsov/20261204-1719/report.md
  (0 of 6 replicate; |mult| 0.9916; 2.7 fixed points vs their 5; Bautin near (0,0) vs their (-0.27, 2.5)). Quick run (200 epochs), 34 min: runs/repro_kuptsov/20261204-1211/report_v2.md
  (AUTO-07p truth; 0 of 6 maps replicate; 5 fixed points and |mult| 0.9912 as in the paper; Bautin near (0,0), not theirs); scripted in repro_kuptsov.py,
  tested at tiny scale, real run pending. CPU here: ~100 s per epoch for their setting, so it must run on the GPU.


## Open items
0. Run `run_repro_kuptsov.bat quick` and `run_experiments.bat bt_test quick` (then Td_1e and a 3D system) on the GPU;
   read the report.md files with the user. Compare now runs models in parallel (see above).
1. BifurcationKit 0.9.0 verified (3-4 Dec) on bogdanov_takens, Td_1e (Bautin), lorenz (3D), td_check_2: every point agrees
   with AUTO-07p and the exact answers. `crosscheck.clean_points` drops two tool artefacts before comparing: a branch
   point exactly at a range end (continuation start) and a fold at the same place/state as a branch point (pitchfork seen
   from its side branch; AUTO reports both). Our BifurcationKit script does not follow the fold-of-cycles curve, so BK
   has no vote on it (`lpc_computed` defaults False for BK; possible later work). FIXED (3 Dec): cycle ends (cycles.py `edge=True`: the stable
   cycle vanishes with no partner, i.e. at a homoclinic loop) are no longer called "fold of cycles". `Curves.cyc_end`
   holds them; scored as `cyc_end_err_rel` / `cyc_end_found` (THRESHOLDS 0.05 / 0.9; a model's fold of cycles may
   match a true cycle end and vice versa); `apply_to_curves` drops cycle ends within 5% of AUTO's LPC curve;
   `crosscheck._compare_lpc` counts cycle ends only near the other tool's LPC curve (BT now 3/3 + 8/8 cycles).
   Shown as "stable cycle ends (homoclinic loop)" in plots. A cycle end is kept only if a saddle exists there (`cycles._has_saddle`; a homoclinic
   loop needs one) and it is not at a Hopf point (4 Dec: vdp_bautin had 2 false ones at mu = 4.82). td_check_2 scores unchanged (its ends lie on AUTO's LPC);
   BT experiment re-scored: `runs/experiments/bogdanov_takens-20261203-2048/report_v2.md`.
   (AUTO-07p is built and verified: Bautin and BT give the exact answers; Td_1e 3/3 points + 14/14 cycles agree.)
2. Ollama reinstalled and working; assistant uses `qwen3.5:9b` (12–26 s per answer). The Ollama app's own
   "Model location" setting points to `E:\Ollama\models` (it overrides the user env var `OLLAMA_MODELS=D:\Ollama\models`);
   the user had asked for D: — not moved yet.
3. Re-run Compare on `Td_1e` to confirm the new LPC scoring.
4. JOSS track (decided 10 Dec): JOSS needs >= 6 months of PUBLIC development history (repo public 4 Dec 2026, so
   earliest submission ~June 2027), tagged releases, public issues and PRs, CI, CONTRIBUTING, and evidence of research
   use (a publication/preprint using NLD-Lab: the planned Chaos paper). From now on: work on a branch + pull request
   (not straight to main), tag releases every month or two, keep CHANGELOG.md. The paper.md needs an "AI usage
   disclosure" section (tools, versions, where used, human review). Done: CI (.github/workflows/tests.yml, Linux/
   Windows/macOS), CONTRIBUTING.md, SECURITY.md, issue templates, CHANGELOG.md. Pending: CITATION.cff (needs the
   user's full name, affiliation, ORCID), v0.1.0 tag + Zenodo DOI, paper.md (~June 2027).
5. Maintainer email in `nldlab/share_config.json` is still unset (ask the user).
