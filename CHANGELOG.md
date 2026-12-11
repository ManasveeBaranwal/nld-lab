# Changelog

All notable changes to NLD-Lab are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-10

First public version.

### Added
- Tests run automatically on Linux, Windows and macOS (GitHub Actions).
- `CONTRIBUTING.md`, `SECURITY.md`, issue templates, and this changelog.
- Install instructions that work without the Windows batch files.
- `CITATION.cff` (citation metadata, read by GitHub and Zenodo).
- **Analysis engine:** equilibria (numerical and exact symbolic), stability, one-parameter continuation with fold,
  branch-point and Hopf detection and the first Lyapunov coefficient; two-parameter fold, Hopf and branch-point
  curves with Bautin, Bogdanov–Takens and cusp points; planar limit cycles and the fold of cycles; basins of
  attraction; 13 benchmark systems with known answers.
- **Independent ground truth:** AUTO-07p as the reference, cross-checked against BifurcationKit.jl and NLD-Lab's
  own engine, reconciled point by point (`nldlab/truth.py`).
- **Models and training:** Euler map (Kuptsov et al. 2026), MLP map, Neural ODE, SINDy and BifNet (with optional
  knowledge losses); GPU trainer with multi-step loss and early stopping; uniform and balanced parameter sampling;
  a local SQLite registry.
- **Scoring:** each trained model is analysed with the same engine and scored on whether it reproduces the true
  bifurcations (Hopf curve, criticality, Bautin point, fold of cycles, cycle ends, stability, spurious fixed
  points); identical models detected; models scored in parallel.
- **Web portal** (`NLD-Lab.bat` / `python -m web.server`): System, Analyse, Train, Compare, Library, Projects and
  Share pages; all mathematics typeset; downloadable figures and data; project export and import.
- **Assistant:** a local or API language model that reads the computed results and proposes runs as checked
  one-click cards (training, comparison, ground truth, cross-checks, ranges, stopping jobs, studies), with one
  automatic correction round.
- **Studies:** a one-command publishing checklist (`nldlab.experiments`) and a reproduction of Kuptsov,
  Panyushev & Stankevich, Chaos 36, 053138 (2026) (`nldlab.repro_kuptsov`).
- **Security:** the local server answers only its own page on this computer (DNS-rebinding and cross-site
  request protection); safe project import; API keys in memory only.

[Unreleased]: https://github.com/ManasveeBaranwal/nld-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ManasveeBaranwal/nld-lab/releases/tag/v0.1.0
