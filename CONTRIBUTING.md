# Contributing to NLD-Lab

Thank you for your interest. NLD-Lab is research software; contributions of every size are welcome — bug
reports, new benchmark systems with known answers, new model families, fixes, and documentation.

## Getting help

- **Questions and usage help:** open a [GitHub issue](https://github.com/ManasveeBaranwal/nld-lab/issues) with
  the label *question*. Please say which system you are working on (paste its equations), what you ran, and what
  you expected.
- Answers are given on a best-effort basis by the maintainer; NLD-Lab is developed alongside research work, so a
  reply can take a few days.

## Reporting a bug

Open an issue using the *Bug report* template and include:

1. Your operating system, Python version, and whether PyTorch sees a GPU (`python scripts/check_env.py`).
2. The system definition (states, equations, parameters, ranges) or the library system's name.
3. The steps to reproduce it, and the full error message or the job's `log.txt` from `runs/jobs/<job>/`.
4. For a wrong *result* (for example a Hopf point in the wrong place), the value NLD-Lab gives and the value you
   expect, with its source (exact formula, AUTO-07p, a paper).

**Security problems:** please do not open a public issue. Report them privately as described in
[SECURITY.md](SECURITY.md).

## Contributing code

1. Fork the repository and create a branch from `main` (`git checkout -b fix-short-name`).
2. Set up the environment (see *Install* in the README) and install the development extras:
   `pip install -e ".[dev,web,libs]"`.
3. Make your change, with a test. NLD-Lab's tests check methods against exact or published results; a new
   analysis method or model should come with a test against a case whose answer is known.
4. Run the fast test suite: `python -m pytest -q -m "not slow"` (about 5 minutes; AUTO-07p and BifurcationKit
   tests skip when those tools are not installed).
5. Open a pull request against `main`, describing what changed and why. The tests run automatically on Linux,
   Windows and macOS.

### Conventions worth knowing

- **Ground truth:** AUTO-07p is the reference; NLD-Lab's own engine and BifurcationKit.jl are cross-checked against
  it (`nldlab/truth.py`). A change to the analysis engine should keep the cross-checks agreeing.
- **Web interface:** all mathematics in the UI is typeset with KaTeX; plots use Plotly on a white background and
  must be downloadable. Every request that changes something must send the `X-NLDLab` header (use the `api.*`
  helpers in `web/static/js/util.js`); the server refuses others (see `tests/test_security.py`). Do not add CORS
  middleware.
- **Safety:** never load pickles from other people's files (`torch.load(..., weights_only=True)`,
  `np.load(..., allow_pickle=False)`); recompute analyses on import. API keys stay in memory only.
- After adding Tailwind classes, rebuild the CSS from `web/build` (see `CLAUDE.md`).

## Adding a benchmark system

Benchmark systems live in `nldlab/systems/library.py`. A new one is most useful with its known bifurcation
structure (exact formulas or a published reference) and a test in `tests/` that checks NLD-Lab finds it.

## Code of conduct

Be respectful and constructive. Harassment or personal attacks are not accepted in issues, pull requests or any
other project space; the maintainer may remove such content and block those responsible.
