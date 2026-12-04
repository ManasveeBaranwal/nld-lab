# Plan: let the assistant do more (draft for discussion, 4 Dec 2026)

Nothing here is built yet. Every new action stays a **card that only starts when you click it** (agreed rule).

## Where things stand

- The assistant can propose 4 cards: `train`, `analyse` (score models), `system`, `finding`
  (`nldlab/assistant/actions.py` checks them; `web/server.py` `/api/chat/action` runs them;
  `web/static/js/assistant.js` draws them).
- The portal itself already has working buttons (server endpoints) for much more: ground-truth analysis
  (`/api/analysis/run`), BifurcationKit (`/api/crosscheck/run`), AUTO-07p (`/api/autocheck/run`), changing values,
  ranges and region (`/api/system/update`), the range suggestion (`/api/range_suggestion`), stopping a job
  (`/api/jobs/{id}/stop`). The assistant just has no card for them.
- The experiments script and the Kuptsov reproduction exist only as `.bat` scripts, not as portal jobs.

## Phase 1: fix what is already there — DONE 4 Dec 2026

Done as below, plus: "sampling: balanced" (what qwen3.5:9b writes) is read as balanced parameter sampling with a note; repeated identical models are flagged. Tested with the real local model: comparison card exactly right; training card right after the checker's correction.

1. **Allow the settings the code supports but the checker rejects:** `param_sampling` (uniform / balanced) in
   `data`; for scoring cards, `slices`, `score_against`, and whether to use your findings.
2. **Tell the AI about every setting, generated from the code** so the list can never go out of date: all
   training settings (loss mse/mae, lr_min, weight_decay, patience, rollout, max_minutes, w_eq/w_jac/w_far), every
   model's architecture options (read from the model classes: BifNet `film_hidden`, `odd`; Neural ODE `solver`,
   `act`; ...), data options, value limits.
3. **Show why a card was refused** in plain words on the card (today some errors only disable the button).
4. Tests for each newly allowed setting.

## Phase 2: new cards for things the portal already does — DONE 4 Dec 2026

Decisions: `ranges` applies on click (old → new shown first); `stop` only when asked, one named job; busy
machine = warning. Added during the live test: no second analysis of the same system while one runs, no
cross-check without an analysis (warning if out of date), the AI is told not to touch values it was not
asked to change. Tested with qwen3.5:9b: all four cards right, and clicked through the real server code.

Each reuses an existing, tested server function, so little new logic:

| New card | Does | Reuses |
|---|---|---|
| `groundtruth` | run Analyse on the current system (truth + AUTO-07p vote) | `/api/analysis/run` |
| `crosscheck` | run BifurcationKit or AUTO-07p | `/api/crosscheck/run`, `/api/autocheck/run` |
| `ranges` | change parameter values, ranges or region of the current system; or "use the suggested ranges" | `/api/system/update`, `/api/range_suggestion` |
| `stop` | stop a running job (named on the card) | `/api/jobs/{id}/stop` |

The card shows exactly what will change (for `ranges`: old → new) before you click.

## Phase 3: long studies from the chat — DONE 4 Dec 2026

You decided the chat may start them. Built as portal jobs with live progress; refused while a GPU job runs;
time estimate on the card; the assistant's own Ollama model is unloaded from the GPU before the start.

| New card | Does | Needs |
|---|---|---|
| `experiment` | the publishing checklist for the current system (tiny / quick / full, seeds) | new job kind `experiment` in `cli.py`/`jobs.py` calling `experiments.run`, a server endpoint, progress in the Jobs list |
| `kuptsov` | the Kuptsov reproduction (quick / full, samples, seeds) | new job kind `kuptsov`, same pattern |

Safety for these: the card states the estimated time (from earlier runs) and refuses to start while another
GPU job is running.

## Phase 4: make the small local AI more reliable — DONE 4 Dec 2026

Built: one automatic correction round for fixable errors (`actions.correction_request/apply_corrections`,
`server._correct_once`), a correction must keep the request (`IDENTITY`), duplicate cards merged, the
mistakes seen before listed in the instructions. Live test: three typical broken cards all fixed in 3-7 s.

- If a proposed card fails the check, the error is sent back to the AI once, automatically, so it can correct
  its own JSON (you still click to start; the correction itself starts nothing).
- A few worked examples of each card in the instructions.

## What stays out, on purpose

- **No free commands.** The assistant will never run arbitrary shell commands or Python, edit files, or delete
  data. Everything goes through a named card with a fixed, checked set of fields.
- **New methods are code changes.** A new loss, model type, sampling rule or scoring rule is written in the code
  (with Claude Code, with tests). Once it exists, Phase 1's generated settings list makes it available to the
  assistant automatically.
- API keys stay in memory only; nothing is sent anywhere automatically.

## Decisions for you

1. Which phases: 1 only, 1+2, 1+2+3, or all four?
2. May the chat start multi-hour GPU studies (Phase 3), or should those stay as `.bat` scripts?
3. May a `ranges` card change the current system (it marks the analysis as out of date), or should it only
   suggest new ranges for you to apply on the System page?
4. Phase 4's automatic one-time correction: yes or no?

Suggested order: Phase 1 first (it fixes real refusals, such as balanced sampling), then decide on the rest.
