# Publication plan (draft, 2 Dec 2026)

Two papers, in this order: **A** (the software) first, because B needs a public, versioned code base to be
reproducible. B's GPU runs can start while A is being written, since A is mostly writing and cleanup.

**Order agreed with the user (2 Dec 2026):** refine everything first → public GitHub → JOSS → experiments
and results → *Chaos*.

---

## Stage 0 — refinement before anything is public (proposal, to discuss)

**R1. Trust in the results** (matters most: both papers stand on it)
- Validation run: Analyse + AUTO-07p on all 13 library systems plus `bt_test`, `Td_1e`, `td_check_2` →
  one agreement table (NLD-Lab vs AUTO-07p vs exact answers). This becomes a figure in the JOSS paper.
- Where NLD-Lab differs from AUTO-07p: fix the engine (the planned "revise our engine to match AUTO").
- Run BifurcationKit for real once, then fix it or mark it experimental.
- Slow tests pass; fix the flaky export/import test; re-run Compare on `Td_1e`.

**R2. Code clean-up**
- Remove the old Streamlit interface (`app/`, `.streamlit/`, old launcher): replaced by the web app.
- Split `web/server.py` (1,700 lines, ~110 functions) into a few files by page.
- Linter (ruff) and consistent formatting; docstrings on the public functions.
- Make it run on Linux/macOS: 8 files have Windows-specific parts; a `nldlab` start command; AUTO-07p build
  on Linux.

**R3. First-time user experience**
- Fresh install from the README into a new environment, follow it exactly, fix every snag.
- One worked tutorial end to end (`bt_test`: type the system → Analyse → Train → Compare).
- Share page: set the maintainer address or switch the feature off for v0.1.

**R4. Documentation and packaging**
- README rewrite with screenshots; user guide in `docs/`; API reference.
- CONTRIBUTING.md, CITATION.cff, CHANGELOG, version 0.1.0.
- GitHub Actions test workflow (ready before the first push).

---

## Paper A — software paper: NLD-Lab

**Target:** Journal of Open Source Software (JOSS): free, reviewed openly on GitHub, about 2 months from
submission to acceptance. Fallback: SoftwareX (Elsevier, longer article, open-access fee).

**What JOSS asks for, and where we stand**

| Requirement | Status |
|---|---|
| Open-source licence (OSI) | done: MIT |
| Public repository with issue tracker | missing: no git repo yet |
| Installs and runs for a reviewer (often on Linux or macOS) | missing: Windows-only `.bat` launchers; AUTO-07p build tested only on Windows |
| Automated tests | done: ~157 tests. To do: run them on GitHub Actions (Linux + Windows); fix one flaky test |
| Documentation: install, quick start, examples, API | partly: README (310 lines) and 4 examples; needs screenshots, a user guide and API docstrings |
| Community guidelines (how to contribute, report bugs) | missing: CONTRIBUTING.md, CITATION.cff |
| `paper.md` (250–1000 words): statement of need, state of the field, references | missing |
| Tagged release archived on Zenodo (DOI) | at acceptance |
| Policy on AI-assisted code | check JOSS's current rules and disclose as they require |

**Honest weak spots a reviewer will poke at**
- The BifurcationKit cross-check has never run on a real machine. Either verify it or mark it experimental.
- Cycles (and the fold of cycles) are planar (2-D) only. State it plainly in the scope.
- The "Share" feature (email to maintainer) has no maintainer address yet.
- The local-LLM assistant is a nice extra but not the scientific core. Describe it briefly.

**State of the field to position against:** AUTO-07p, MatCont, BifurcationKit.jl, PyDSTool (continuation);
PySINDy, torchdiffeq (learning models); dysts (benchmark of chaotic systems for data-driven models).
The gap NLD-Lab fills: one tool that goes from equations to verified bifurcation truth to trained models,
and then scores the *models' own* bifurcation diagrams against that truth.

**Steps (about 2–4 weeks of work)**
1. `git init`, `.gitignore` (`runs/`, `tools/auto-07p/`, `*.egg-info`, secrets, user settings), first commit.
2. Cross-platform start script (`nldlab` command / `.sh`), Linux build path for AUTO-07p.
3. GitHub Actions: fast tests on Ubuntu and Windows.
4. Docs: README rewrite with screenshots, user guide, CONTRIBUTING.md, CITATION.cff.
5. Verify or label BifurcationKit; fix the flaky export/import test.
6. Write `paper.md` + `paper.bib`; release v0.1.0; submit.

---

## Paper B — research paper: do learned models get the bifurcations right?

**Main risk, novelty:** Kuptsov, Panyushev & Stankevich, *Chaos* 36, 053138 (2026) already train
neural-network maps on 2-D flows and compare their bistability and codimension-2 bifurcations with the
truth. B must be clearly broader than that. It should reproduce their setting as one baseline, and a
literature search must come first.

**Candidate question (one clear claim):**
> Low prediction error does not imply a correct bifurcation diagram. Across N systems and M model classes,
> which bifurcations do learned models miss (subcritical vs supercritical Hopf, fold of cycles,
> near Bautin / Bogdanov–Takens points), how much and which data fixes it, and do knowledge losses
> (BifNet) help?

First evidence already exists: on the Bautin system the neural models get everything except a fold-of-cycles
point next to the Bautin point.

**Design (to be sized after measuring time per run)**
- Systems: the 12 planar library systems plus `td_check_2` and a few more with exact answers (cusp,
  Selkov, a predator–prey model), each with AUTO-07p ground truth.
- Models: SINDy, Euler map, MLP map, Neural ODE, ESN, BifNet (and BifNet without knowledge losses).
- Factors: data size and noise level on a few core systems. Baseline only on the rest. 5 seeds each.
- Output: scorecard per run → one results table → statistics and figures from one script.
- Rough size: 12 systems × 6 models × 5 seeds ≈ 360 baseline runs, plus the sweeps. On one RTX 4060 this
  only fits if a run takes minutes, not hours, so measure first and cut the design to fit.

**Steps**
1. Literature search: what exists, what we must cite and beat.
2. Fix the question and design; measure the time per run.
3. Batch runner: a study config → queue of jobs → one results table (unattended, resumable).
4. Run the study (weeks of GPU time, in the background).
5. Analysis script and figures; write; target *Chaos* (natural home, same readers as Kuptsov et al.),
   else *Physica D* or *Nonlinear Dynamics*.

---

## Decisions needed from the user
- OK to create the git repository and make the first commit?
- Authors and affiliations (supervisor? co-authors?) for both papers.
- Paper B's main question: the one above, or a different emphasis (for example BifNet as the method).
