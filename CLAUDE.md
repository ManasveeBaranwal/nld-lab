# NLD-Lab — notes for Claude Code

NLD-Lab is a local, offline tool for data-driven nonlinear dynamics research (owner: Naman, IIT Bombay).
The user types an ODE system → NLD-Lab computes its exact/numerical bifurcation structure (the
"ground truth") → trains ML models on simulated trajectories → scores every model on whether it
reproduces the true bifurcations (not just its training error). Aim: a GitHub release and a paper.

## Machine and environment
- Windows, RTX 4060 (8 GB), 32 GB RAM. Project folder: `E:\pc\nld nn builder` (no git repo yet).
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
  MLP map, Neural ODE with torchdiffeq `solver`, ESN). `nldlab/training/` trainer + BifNet anchors.
- `nldlab/compare/` — `scorecard.py` (metrics, THRESHOLDS, replicates verdict), learned-model analysis, plots.
- `nldlab/jobs.py` — every long task is a subprocess job: `python -m nldlab.cli {train|analyse|system_analysis|firstlook|ai_look|crosscheck} --config ... --job-dir ...`;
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
- `nldlab/tex.py`, `nldlab/figdata.py` — LaTeX names/equations and JSON figure data for the web UI.
- `web/server.py` — FastAPI API (all `/api/...`). `web/static/` — vanilla JS ES modules (`js/app.js`, `js/util.js`,
  `js/plots.js`, `js/lookview.js`, `js/assistant.js`, `js/pages/*.js`), Plotly, KaTeX, fonts all vendored (offline).
  CSS is Tailwind compiled to `web/static/css/app.css` from `web/build/input.css` + `tailwind.config.js`:
  after adding Tailwind classes run, from inside `web/build`: `npx -y tailwindcss@3.4.17 -c tailwind.config.js -i input.css -o ../static/css/app.css --minify`
  (needs Node; pin v3 — plain `npx tailwindcss` fetches v4, which has no CLI; run from `web/build` because the config's `content` paths are relative to it, otherwise the CSS is emptied).
- UI design: Google Stitch "soothing" design — tokens in `web/build/input.css` (surface #F6F4EF, primary #0F766E,
  280px left system panel, 360px right assistant). Pages: System, Analyse, Train, Compare, Library, Projects, Share.
  Reference: `NLD-Lab — portal structure for UI design (v2).md`.

## Rules (agreed with the user — keep them)
- All maths in the UI is typeset with KaTeX (data-tex attributes, `tex.py`), never plain "bookish" text.
- Plots: Plotly, white background, downloadable as PNG/SVG/interactive HTML/CSV.
- Sharing (Share page) is opt-in only; nothing is ever sent automatically. Never load others' pickles: torch `weights_only`,
  recompute analysis on import. Keep received contributions out of the repo.
- Never save API keys to disk (session memory only). Never overwrite the user's `nldlab/share_config.json`.
- Don't touch or close the user's other terminal windows without asking.
- Ask before big rewrites; the user often wants to discuss first ("don't make anything until asked").
- Explain results in plain words; the user is a researcher, not a web developer.

## Status (2 Dec 2026)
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

## Open items
1. Run `scripts\install_bifurcationkit.bat`, then the cross-check on `bt_test` (Analyse page) — debug the Julia driver in `crosscheck.py`.
   (AUTO-07p is built and verified: Bautin and BT give the exact answers; Td_1e 3/3 points + 14/14 cycles agree.)
2. Ollama reinstalled and working; assistant uses `qwen3.5:9b` (12–26 s per answer). The Ollama app's own
   "Model location" setting points to `E:\Ollama\models` (it overrides the user env var `OLLAMA_MODELS=D:\Ollama\models`);
   the user had asked for D: — not moved yet.
3. Re-run Compare on `Td_1e` to confirm the new LPC scoring.
4. `git init` + first commit before larger changes; then README for GitHub.
5. Maintainer email in `nldlab/share_config.json` is still unset (ask the user).
