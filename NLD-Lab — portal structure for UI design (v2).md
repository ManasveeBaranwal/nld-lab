# NLD-Lab — portal structure for UI design (v2)

Dec 1, 2026 · @MNANASVEE BARANWAL

## What NLD-Lab is, and what changes in v2

NLD-Lab is a local research tool: the user enters an ODE system, the tool analyses its bifurcations exactly and numerically, trains machine-learning models on simulated data, and scores whether each model reproduces the true bifurcations. It runs on the user's own computer (Windows, one GPU) and is used by researchers in nonlinear dynamics and data-driven control.

The core idea every screen serves: **a model is judged by whether it gets the bifurcation diagram right, not only by its training error.**

The five changes in this version:

| # | Change | Where it lands |
| --- | --- | --- |
| 1 | Start another training run directly from the assistant chat: the assistant proposes a run as an editable card, the user starts it with one click | Assistant column, Train |
| 2 | Interactive phase portrait and trajectories of the system on page 1, with downloads of models, trajectories and diagrams in interactive and static formats | System, Library, Compare |
| 3 | A train / validation / test split setting for the data | Train |
| 4 | Model settings as proper form fields (size, layers, activation, learning rate and so on) with recommended defaults shown next to each field, replacing raw JSON boxes | Train |
| 5 | A compact, calm assistant column with a chat that works reliably | Every page |

Out of scope for the UI: the analysis engine, the first look, training, scoring and projects already work and stay as they are; the redesign is about layout, controls and clarity.

## Global layout

Every screen uses the same frame, modelled on Google Colab: tabs on top, the system on the left, the work in the middle, the assistant on the right. Designed for a desktop window of 1440–1920 px; the middle column always gets the most space.

| Area | Width | Contents | Behaviour |
| --- | --- | --- | --- |
| Top bar | full, 56 px high | Product name "NLD-Lab" at left; project switcher (dropdown with the project name, like a notebook title) and a "+ New system" button; page tabs: System · Analyse · Train · Compare · Share · Projects · Library; at right: GPU status chip (e.g. "GPU · RTX 4060"), running-jobs indicator (count + spinner, opens a jobs drawer), day/night toggle | Tabs show a small status dot: grey = not done, green = done, amber = out of date |
| Left panel: the system | 280 px, collapsible to a 48 px rail | Equations (monospace, one per line); parameter table (name, value, range or "fixed"); state region; first-look summary (5–8 one-line facts); a small thumbnail of the parameter plane; progress list (Analysis · Models · Scorecards with counts) | Always describes the current project; collapsing it gives the middle more room |
| Middle: the page | flexible, min 720 px | The active page (screens below) | Scrolls on its own; each page starts with a one-line purpose, "needs" and "produces" chips |
| Right: assistant | 360 px, collapsible to a 48 px rail with a chat icon | See the assistant section | Chat input pinned to the bottom; history scrolls above it |

Design tone: calm, scientific, light paper-like background in day mode (#F6F4EF) and warm dark in night mode (#171614); teal as the single accent (#0F766E day, #5ED0C2 night). Plots always sit on a light card, even in night mode. Font: Inter for text, JetBrains Mono for equations and numbers.

## Screen 1 — System

The System page is where a project starts: define the equations, see what they imply before choosing any values, and explore trajectories interactively.

**Header:** title "System", one-line purpose, chips: Needs "nothing" · Produces "a system with values, ranges and a state region".

**Section A — Source** (segmented control): Benchmark library · My projects · Write a new system · Paste JSON.

- Benchmark library: a searchable list of 8 built-in systems (name, one-line description, dimension), "Use this system" button.
- Write a new system:
  1. "Describe it in words" box with an "Ask AI to write the equations" button (optional).
  2. Equations editor: a large monospace text area, one equation per line, e.g. `x' = y` / `y' = mu - x^2 + y (nu - x - x^3)`. Accepts x', dx/dt, ẋ, x'' and LaTeX. Live preview under it: "Read as: states x, y · parameters mu, nu" plus the equations rendered as maths.
  3. Parameter table, one row per parameter: name · value · vary (checkbox) · min · max · "why this range" (text with a source badge). Above it: buttons "Use the suggested ranges and region" and "Use the suggested values".
  4. State region table: state · min · max, with a "Suggest" button.
  5. Project name field and a primary button "Save as a project".

**Section B — First look** (appears automatically a few seconds after the equations are read; shows a progress line while it runs):

- Suggested set-up card: table of parameters (value now, suggested value, suggested range, why), state region, time step dt; two action buttons; warning rows when the user's own ranges miss an organising point or a region is very thin.
- The parameter plane: a 2D map of regions (coloured by number and stability of equilibria) with fold lines (solid) and Hopf lines (dashed), organising points as labelled dots (BT, GH, CP, ZH), current values as an open circle, current ranges as a dotted box; legend at right with each region's share of the box. Next to it, a list of the organising points with coordinates and a one-line reason.
- Tabs of facts: Equilibria and stability · Bifurcation conditions · Structure and scaling · Bounded? Timescales. Each fact is one line with a bold label and a source badge (exact / normal form / numerical).
- "From the AI · please confirm" card: recognised model name, meaning, sign and typical value of each parameter; buttons "Use these signs" and "Use the typical values". When the language model is unavailable: one short grey line and a "Try again" button.

**Section C — Explore trajectories (new, interactive)**

- 2D systems: an interactive phase portrait. Vector field arrows (streamlines) in the background, equilibria marked by type (filled = stable, open = unstable, cross = saddle), nullclines optional. Clicking anywhere starts a trajectory from that point and draws it forward (and optionally backward) in time. Sliders for the varied parameters move the picture live. Controls: time span, "clear trajectories", "show nullclines", "show vector field".
- 1D systems: phase line plus x(t) curves from several starts.
- 3D systems: rotatable 3D trajectory view plus 2D projections (x–y, x–z, y–z).
- Under the plot: a time-series panel x(t), y(t) for the last trajectory.
- Download menu: interactive HTML (plot stays zoomable and clickable offline), PNG, SVG, PDF, and the trajectories as CSV.

**States:** empty (no system yet: big friendly prompt to pick or write one), reading (equations being parsed), first look running, ready, error (one red line + "Details" expander + "Try again").

## Screen 2 — Analyse

The Analyse page computes the complete ground truth once (minutes) and keeps it with the project; every later page reuses it.

**Header chips:** Needs "a system with at least one varied parameter" · Produces "bifurcation diagrams, limit cycles, two-parameter diagram, basins".

**Top action bar:** primary button "Analyse everything" (with an estimated duration), status line "Done · saved 12:40" or "Out of date: the system changed", progress bar with the current step while running (exact analysis → equilibria → one-parameter diagrams → limit cycles → two-parameter diagram → fold of cycles → basins).

**Two tabs:**

1. Saved results (default), as cards in reading order:
   - Exact analysis: closed-form equilibria and conditions (collapsible text).
   - Critical parameter values: table (parameter, value, bifurcation, condition, source).
   - Equilibria at the current values: table (state values, type, eigenvalues).
   - One-parameter diagram per varied parameter: plot (stable solid, unstable dashed, cycles as max/min bands, special points labelled LP, BP, H sub/super), the y-axis named by the state (x, y…), a state selector, and a table of special points.
   - Two-parameter diagram: fold and Hopf curves, fold of cycles, codimension-2 points.
   - Basins of attraction (systems with up to 3 states): coloured map, attractor list with share of area.
2. Explore (manual): run one diagram, a cycle continuation or a basin map with custom settings.

**Downloads on every card:** PNG · PDF · SVG · interactive HTML · data (CSV); plus one "Download all results (zip)" button at the top.

**States:** never run (explanation + the button), running (progress, partial results appear as each step finishes), done, out of date (amber banner + "Analyse again"), partly failed (each failed part shows its own error line, the rest stays).

## Screen 3 — Train

The Train page turns the system into data and trains a set of models on it; every setting shows a recommended default and a one-line reason, so a new user can press Train without changing anything.

**Header chips:** Needs "a system; the first look (for balanced sampling)" · Produces "trained models in the Library".

**Step 1 — Parameters to vary:** chips of the varied parameters with their ranges (edit link back to System).

**Step 2 — Data** (each field shows its default and an info icon):

| Field | Default | What it means (tooltip) |
| --- | --- | --- |
| Trajectory chunks | 100,000 (quick test: 10,000) | number of short simulations, each with its own parameter value and start |
| Steps per chunk | 10 | length of each simulation, in time steps |
| Time step dt | from the first look, e.g. 0.01 | time between saved points |
| Starting points | uniform | uniform · exclude a box (test generalisation) · from the boundary (transients) |
| Parameter values | balanced across regions when the first look found a thin region, else uniform | how parameter values are drawn |
| **Train / validation / test split (new)** | 70 / 15 / 15 % | a three-part slider with three number fields; split by whole chunks so validation and test trajectories are never seen in training; test is used only for the final score |

A live summary line under the fields: "10,000 chunks × 10 steps = 100,000 examples · 70,000 train · 15,000 validation · 15,000 test · about 6 MB".

**Step 3 — Models:** one card per recommended model, sorted by recommendation score, each with a checkbox, name, type chip, score (0–1), a two-line reason, and a warning when slow. Card types: SINDy, BifNet, BifNet (no knowledge), Euler map, MLP map, Neural ODE, Reservoir (ESN). "+ Add another model" adds a card with a type dropdown.

**Model settings (new: form fields, no JSON).** Each card expands to a settings grid. Every field shows the recommended value as a greyed "Recommended: 64" hint and a "Reset to recommended" link per card.

| Setting | Applies to | Recommended | Control |
| --- | --- | --- | --- |
| Hidden units per layer (size) | networks | 64 | number stepper (8–512) |
| Number of layers (depth) | networks | 2 (BifNet: 3) | stepper (1–8) |
| Activation | MLP, Euler, Neural ODE | tanh | dropdown: tanh, relu, silu |
| Symmetric (odd) model | BifNet | off; on when the first look finds a symmetry | toggle |
| Epochs | networks | 300 (quick test: 100) | stepper |
| Batch size | networks | 1000 | stepper |
| Learning rate | networks | 0.001, cosine decay to 0.00001 | number field |
| Early stopping patience | networks | 40 epochs | stepper |
| Steps per training window (rollout) | networks | 1 | stepper (1 – steps per chunk) |
| Loss | networks | MSE | dropdown: MSE, MAE |
| Knowledge weights: equilibria / Jacobian / far field | BifNet | 1.0 / 0.1 / 0.01 | three number fields |
| Polynomial degree | SINDy | degree of the equations, e.g. 2 | stepper (1–6) |
| Sparsity threshold | SINDy | 0.001 | number field |
| Reservoir size | ESN | 100 | stepper |
| Seeds | all | 0 (for papers: 0, 1, 2) | tag input |

Below the cards: estimated total time ("about 14 min on the GPU"), an experiment tag field, and the primary button "Train 4 models".

**Step 4 — Running and recent jobs:** a list of job rows (name, progress bar, current step, elapsed time, Stop button); finished rows link to Compare and Library.

**States:** no system · ready · running · finished · failed (error line + log expander).

## Screen 4 — Compare

The Compare page answers one question per model: does it reproduce the true bifurcations? The verdict leads; the evidence follows.

**Header chips:** Needs "trained models of this system" · Produces "scorecards and comparison figures".

**Section A — New comparison:** a model picker (table of the system's models with checkboxes: ID, type, seed, training error, date), options (quick / full, include fold of cycles, include basin probabilities), button "Compare 6 models", progress row while running.

**Section B — Scorecard** (the latest comparison by default; a dropdown picks older ones):

- Verdict strip: one tile per model type with "3 of 3 seeds replicate" in green, or "0 of 3" in red with the main reason ("extra fold at r = −0.19").
- Scorecard table: model ID and type, then one column per check with a pass/fail colour and the number: point error, found, extra points, type ok, stability ok, extra equilibria, replicates (yes/no with the failing reasons). "–" where a check does not apply, with a footnote.
- Comparison figure: small multiples, the true diagram first, then each model with the truth as a faint grey line underneath; failing panels outlined in red.
- Learning curves: validation error per epoch on a log axis, one line per model, colour by model type, seeds as thinner lines of the same colour; a caption reminding that low training error does not imply correct bifurcations.
- For SINDy models: the discovered equations next to the true ones, coefficients compared.

**Downloads:** each figure as PNG · PDF · SVG · interactive HTML; the scorecard as CSV and JSON; "Download everything for this comparison (zip)".

**States:** no models yet (link to Train) · ready · running · done · failed.

## Screens 5–7 — Share, Projects, Library

These three pages handle what leaves or stays on the computer: sharing with the author, whole projects, and the store of models and data.

**Screen 5 — Share (opt-in contribution for publication).** A stepper of four steps: 1. choose what to share (checkbox tree: system definition, analysis, datasets, models, scorecards); 2. consent (each item a checkbox in plain language, licence choice CC-BY-4.0 or CC0, credit name for the dataset citation); 3. review (a summary of the files and sizes; private systems are renamed x1/p1); 4. send (creates a zip and opens an email to the maintainer; shows a receipt and a withdrawal key). A note at the top: nothing is ever sent automatically.

**Screen 6 — Projects.** A table of projects (name, analysis status, models, datasets, scorecards, assistant messages, last updated, origin: this computer or imported). Selecting a row opens a detail panel: equations, values and ranges, contents, buttons Open · Analyse again · Export (checkboxes: training data, figures, assistant chat; size estimate) · Delete (type the name to confirm). Below: "Import a project" drop zone with a preview card before importing.

**Screen 7 — Library (with bulk downloads, new).** Two tabs, Models and Datasets, each a filterable table (by system, type, tag, date) with checkboxes.

- Models table: ID, system, type, seed, size (parameters), training error, replicates (from the latest scorecard), date. Row action: "Simulate" opens a panel that runs the model from a chosen start and draws its trajectory over the true one (interactive).
- Datasets table: ID, system, chunks, steps, dt, varied parameters, sampling, size.
- Bulk action bar when rows are ticked: "Download selected" with a format menu: models (PyTorch weights + settings JSON), trajectories (CSV or NumPy), predicted vs true trajectories (CSV), phase portraits and diagrams (interactive HTML, PNG, PDF), or "everything as one zip". Also "Delete selected" with confirmation.

## The assistant column (redesigned)

The assistant becomes a chat first: one compact context strip at the top, the conversation filling the column, the input pinned at the bottom. Today it stacks five tall cards above the chat, so the chat is pushed out of view.

**Layout, top to bottom (360 px wide):**

1. Header row (40 px): "Assistant", model chip (e.g. "qwen3 · local" with a green/red dot for available/unavailable), settings gear, collapse button.
2. Context strip (one line, expandable): "On this page: Train · 4 models selected · 2 warnings". Expanding shows at most 5 short bullets: what the page is doing, what a model must reproduce (e.g. "fold at r = 0"), and warnings. Collapsed by default after the first visit.
3. Suggested prompts: 3 small pill buttons that change with the page ("Explain this page", "Which models should I train?", "Why did model 23 fail?"). They hide once the conversation has started.
4. Conversation: chat bubbles (user right, assistant left), markdown, maths and code rendered; long answers fold after 12 lines with "Show more". Streaming answer with a stop button.
5. Action cards inside the chat (new for training): when the user asks for a run ("train a BifNet with 128 units and 3 seeds"), the assistant replies with a card, not a JSON block: title "Proposed training run", the same fields as a Train model card (models, size, layers, epochs, seeds, data, split), all editable in place, estimated time, and two buttons: "Start training" and "Open in Train page". After starting, the card turns into a live progress row with a link to the job. Analysis and comparison runs use the same card pattern.
6. Input (pinned): a multi-line box (grows to 6 lines), send button, Enter to send and Shift+Enter for a new line, a paperclip to attach the current figure or table to the question.

**Reliability rules (the chat must always respond):**

- If the language model is unreachable, the header dot turns red and the chat says so in one line with the fix ("Ollama is not running: start it, or pick another model in settings"); the input stays usable once it is fixed, with no page reload.
- Every message is saved with the project, so the conversation survives a restart.
- Each answer is grounded in the page's computed facts; the assistant never does the algebra itself.

**Settings panel (gear):** backend (Ollama local · Claude API · OpenAI-compatible), model dropdown with "fits on GPU / fits in RAM / too big" labels, API key (kept for this session only), temperature, and the toggle "Explain each new system automatically".

## Shared components and visual rules

The same few components repeat on every page, so they should be designed once and reused.

| Component | Look and behaviour |
| --- | --- |
| Page header | Title, one-line purpose, three chips: Needs · Produces · Next (the next tab as a link) |
| Fact row | Bold label, source badge (exact = green, normal form = blue, numerical = amber), one line of text with maths in monospace |
| Result card | White card, 8 px radius, title row with a download menu at right (PNG, PDF, SVG, interactive HTML, CSV) |
| Warning row | Amber icon + one sentence + optional action link; errors are red with a "Details" expander and "Try again" |
| Job row | Name, progress bar, current step, elapsed time, Stop; becomes a link when done |
| Download menu | One button with a caret; groups: Figures · Data · Models · Everything (zip) |
| Settings field | Label, control, grey "Recommended: …" hint, info tooltip with one sentence |
| Status dot | grey = not done, green = done, amber = out of date, red = failed |

**Charts and plots:**

- Always on a light card (#FFFFFF), also in night mode, so figures can go into papers unchanged.
- Equilibria: stable = solid teal line, unstable = dashed; cycles in amber; special points as small black markers with labels (LP, BP, H, BT, GH, CP, ZH).
- Regions of the parameter plane: soft categorical fills from one validated palette (blue, orange, aqua, yellow, pink, green, violet, red), legend with each region's share.
- Axes named by the real parameter and state names, never "state 0".
- Every chart has a hover tooltip with exact values; interactive plots support zoom, pan and reset.

**Empty states:** every page explains what it needs in one sentence and links to the page that provides it, instead of an empty table.

## Google Stitch prompts

Paste the base prompt first, then one screen prompt at a time; ask Stitch for both a day and a night version of each.

**Base prompt (paste first):**

> Desktop web app "NLD-Lab" for researchers in nonlinear dynamics, 1600 px wide. Calm scientific look: warm paper background #F6F4EF, white cards with 8 px radius and thin #DDD8CC borders, single teal accent #0F766E, Inter for text and JetBrains Mono for equations and numbers. Three-column layout like Google Colab: a 56 px top bar with the product name, a project dropdown, a "+ New system" button, page tabs (System, Analyse, Train, Compare, Share, Projects, Library) each with a small status dot, and at right a GPU chip, a running-jobs indicator and a day/night toggle. Left panel 280 px: the current system's equations in monospace, a compact parameter table, the state region, 5 one-line facts and a small thumbnail plot, and a progress list. Middle column flexible: the page. Right column 360 px: an AI assistant chat with a one-line context strip at the top, chat bubbles, and a multi-line input pinned at the bottom. Plots always sit on white cards. Make the night version with background #171614 and accent #5ED0C2, keeping plot cards white.

**Screen 1, System:** "Page System. Header with a purpose line and chips Needs / Produces. A segmented control: Benchmark library, My projects, Write a new system, Paste JSON (selected: Write a new system). A large monospace equation editor with two lines: x' = y and y' = mu - x^2 + y (nu - x - x^3), and under it a rendered-maths preview reading 'states x, y, parameters mu, nu'. A parameter table with columns name, value, vary checkbox, min, max, why this range (with small green 'exact' badges). Then a 'First look' section: a suggested set-up card with two buttons, a parameter-plane plot with soft coloured regions, a solid fold curve, a dashed Hopf curve and two labelled points BT and GH, and tabs of one-line facts. Then 'Explore trajectories': an interactive phase portrait with streamlines, stable and unstable equilibria, three coloured trajectories, parameter sliders for mu and nu, and a download menu."

**Screen 2, Analyse:** "Page Analyse. A top action bar with a primary button 'Analyse everything', a status line 'Done, saved 12:40' and a step progress bar. Cards in a column: critical parameter values table; equilibria table; a bifurcation diagram with solid stable and dashed unstable branches, amber limit-cycle bands and labels LP and H; a two-parameter diagram; a basins-of-attraction map. Each card has a download menu at top right."

**Screen 3, Train:** "Page Train. Step 1: parameter chips. Step 2 Data: a grid of fields (trajectory chunks, steps per chunk, time step, starting points, parameter values as a two-option radio 'uniform / balanced across regions') and a three-part slider for train / validation / test split 70 / 15 / 15 with a live summary line. Step 3 Models: four model cards with checkboxes, a score badge, a two-line reason; one card expanded showing a settings grid of steppers and dropdowns (hidden units 64, layers 3, activation tanh, epochs 300, batch 1000, learning rate 0.001, knowledge weights) each with a grey 'Recommended' hint. Footer: estimated time and a primary button 'Train 4 models'. Step 4: job rows with progress bars."

**Screen 4, Compare:** "Page Compare. A model picker table with checkboxes and a 'Compare 6 models' button. A verdict strip of tiles per model type, green '3 of 3 replicate' or red '0 of 3, extra fold'. A scorecard table with pass/fail coloured cells. A grid of small bifurcation diagrams, the true one first, failing panels outlined in red. A learning-curve chart on a log axis. Download menus on each card."

**Screen 6, Projects:** "Page Projects. A table of projects with status dots and counts; a detail panel on the right with equations, contents and buttons Open, Analyse again, Export, Delete; below, an import drop zone."

**Screen 7, Library:** "Page Library. Tabs Models and Datasets. A filterable table with checkboxes; when rows are selected a sticky action bar appears with 'Download selected' (format menu) and 'Delete selected'. A side panel 'Simulate model' showing a model trajectory over the true one."

**Assistant close-up:** "The 360 px assistant column in detail: header with a model chip and green dot, a one-line context strip, three suggestion pills, a conversation where the assistant replies with an editable 'Proposed training run' card (fields for models, hidden units, layers, epochs, seeds, split, estimated time, buttons 'Start training' and 'Open in Train page'), and a multi-line input pinned at the bottom."
