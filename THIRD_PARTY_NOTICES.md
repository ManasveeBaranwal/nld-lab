# Third-party notices

NLD-Lab itself is released under the MIT License (see `LICENSE`). To work fully offline, the web portal
bundles a small number of third-party JavaScript libraries and fonts under `web/static/vendor/`. Those files
remain under their own licenses, listed below. This file is provided to satisfy the attribution requirements of
those licenses; it does not change NLD-Lab's own license.

Python and Julia dependencies (NumPy, SciPy, SymPy, Matplotlib, PyTorch, PySINDy, torchdiffeq, FastAPI,
Uvicorn, BifurcationKit.jl, etc.) are installed from their own distributions by `environment.yml` and the
commands in the README; they are not redistributed in this repository and keep their respective licenses.

## Bundled JavaScript

| Component | Version | License | Copyright / upstream |
| --- | --- | --- | --- |
| Plotly.js | 4.3.1 | MIT | Copyright (c) 2012–2026 Plotly, Inc. — https://github.com/plotly/plotly.js |
| KaTeX (JS + CSS) | 0.19.1 | MIT | Copyright (c) 2013–2020 Khan Academy and other contributors — https://github.com/KaTeX/KaTeX |

## Bundled fonts

| Component | License | Copyright / upstream |
| --- | --- | --- |
| KaTeX fonts (`web/static/vendor/katex/fonts/`) | SIL Open Font License 1.1 | Part of the KaTeX project — https://github.com/KaTeX/KaTeX |
| Inter (`inter-latin-*.woff2`) | SIL Open Font License 1.1 | Copyright The Inter Project Authors — https://github.com/rsms/inter |
| JetBrains Mono (`jetbrains-mono-latin-*.woff2`) | SIL Open Font License 1.1 | Copyright The JetBrains Mono Project Authors — https://github.com/JetBrains/JetBrainsMono |
| Material Symbols (`material-symbols-outlined.woff2`) | Apache License 2.0 | Copyright Google LLC — https://github.com/google/material-design-icons |

## License texts

- **MIT**: see `LICENSE` in this repository for the MIT text; the same terms apply to the MIT-licensed
  components above, under their respective copyrights.
- **SIL Open Font License 1.1**: https://openfontlicense.org (also distributed with each font upstream).
- **Apache License 2.0**: https://www.apache.org/licenses/LICENSE-2.0

Versions are those vendored at the time of writing; if a vendored file is updated, update its row here.
