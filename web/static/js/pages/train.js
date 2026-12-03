// Page 3 — Train: data, split, model cards with settings and recommended defaults, jobs.
import { $, $$, api, debounce, emptyState, esc, icon, info, N, num, pageHeader, sectionTitle, statusDot, texNum, toast, typeset, warnRow } from "../util.js";
import { ctx, onState, refresh, jobRow, bindJobRows } from "../app.js";

let off = null, timer = null;
let S = null;   // the form state, kept while the page is open

export function leave() { if (off) off(); clearTimeout(timer); }

export async function render(main) {
  const setup = await api.get("/api/train/setup");
  const s = ctx.state.system;
  if (!S || S.system !== s.name) {
    S = { system: s.name, vary: [...setup.vary], data: { n_chunks: 100000, chunk_len: 10, dt: setup.dt, sampling: "uniform", param_sampling: setup.balanced ? "balanced" : "uniform" },
      split: { train: 70, val: 15, test: 15 }, seeds: "0", tag: "", use_findings: setup.findings > 0, findings_weight: 1.0,
      models: setup.models.map((m) => ({ ...m, enabled: m.selected, open: false, arch: { ...m.arch }, train: { ...m.train }, rec: { arch: { ...m.arch }, train: { ...m.train } } })) };
    if (S.models.length) S.models[0].open = true;
  }
  const names = setup.names;
  main.innerHTML = pageHeader({ crumb: "03 / Training", title: "Train", purpose: "Generate trajectory data and train models with recommended defaults.",
    needs: "a system; the first look", produces: "trained models in the Library", next: ["compare", "Compare"] }).replace('<div class="flex flex-wrap items-center gap-2">',
    `<div class="flex"><span class="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-border-subtle bg-surface-card font-mono text-mono-data">${statusDot("done")}${esc(s.name)} · ${s.n}D ODE</span></div><div class="flex flex-wrap items-center gap-2">`) + `
  <section class="mb-10">${sectionTitle("01", "Parameters to vary", `<a href="#/system" class="btn-ghost">Edit in System ${icon("arrow_outward", "text-[16px]")}</a>`)}
    <div class="card p-5 flex flex-wrap items-center gap-3" id="vary"></div></section>
  <section class="mb-10">${sectionTitle("02", "Data")}<div class="card p-5 flex flex-col gap-6" id="data"></div></section>
  <section class="mb-10">${sectionTitle("03", "Models")}<div class="flex flex-col gap-4" id="models"></div>
    <div class="rounded-xl bg-surface-container-low p-5 mt-4" id="go"></div></section>
  <section class="mb-10">${sectionTitle("04", "Running and recent jobs")}<div class="flex flex-col gap-2" id="jobs"></div></section>`;
  if (!setup.vary.length) {
    $("#vary", main).innerHTML = `<div class="w-full">${warnRow('No parameter has a range yet. Give one a range on the System page (the first look suggests ranges), then come back.', '<a class="btn-ghost" href="#/system">System</a>')}</div>`;
  }
  renderVary(main, setup);
  renderData(main, setup);
  renderModels(main, setup);
  renderGo(main, setup);
  renderJobs(main);
  if (off) off();
  off = onState((st, changed) => { if (!changed) renderJobs(main); });
}

function renderVary(main, setup) {
  const box = $("#vary", main);
  if (!setup.vary.length) return;
  const s = ctx.state.system;
  box.innerHTML = Object.keys(s.param_ranges).map((p) => `<label class="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-lg ${S.vary.includes(p) ? "bg-primary-fixed/60" : "bg-surface-container-low"} cursor-pointer">
      <input type="checkbox" data-v="${esc(p)}" ${S.vary.includes(p) ? "checked" : ""}><span data-tex="${esc(`${N(setup.names, p)} \\in [${texNum(s.param_ranges[p][0])},\\, ${texNum(s.param_ranges[p][1])}]`)}"></span></label>`).join("") +
    `<span class="hint">${S.vary.length} varied parameter${S.vary.length === 1 ? "" : "s"}, sampled across their ranges (at most two).</span>`;
  typeset(box);
  $$("[data-v]", box).forEach((cb) => (cb.onchange = () => {
    const p = cb.dataset.v;
    S.vary = cb.checked ? [...S.vary, p].slice(-2) : S.vary.filter((x) => x !== p);
    renderVary(main, setup);
    renderGo(main, setup);
  }));
}

function field(label, tip, input) {
  return `<div class="flex flex-col gap-1.5"><div class="flex items-center gap-1.5"><span class="label">${label}</span>${info(tip)}</div>${input}</div>`;
}

function renderData(main, setup) {
  const box = $("#data", main);
  const d = S.data;
  box.innerHTML = `<div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
      ${field("Trajectory chunks", "Number of short simulations, each with its own parameter value and starting point. 100,000 for real runs, 10,000 for a quick test.", `<input class="field" type="number" min="100" step="1000" data-d="n_chunks" value="${d.n_chunks}">`)}
      ${field("Steps per chunk", "Length of each simulation in time steps. Each chunk gives this many training examples.", `<input class="field" type="number" min="2" step="1" data-d="chunk_len" value="${d.chunk_len}">`)}
      ${field("Time step dt", "Time between saved points (suggested by the first look).", `<input class="field" type="number" min="0.00001" step="any" data-d="dt" value="${d.dt}">`)}
      ${field("Starting points", "uniform: anywhere in the state region. exclude a box: never start inside a box (tests generalisation). boundary: start on the edge after a transient.",
        `<select class="field !font-sans" data-d="sampling">${[["uniform", "uniform"], ["exclude_box", "exclude a box"], ["boundary", "from the boundary"]].map(([v, l]) => `<option value="${v}" ${d.sampling === v ? "selected" : ""}>${l}</option>`).join("")}</select>`)}
    </div>
    <div class="flex flex-col gap-2"><div class="flex items-center gap-1.5"><span class="label">Parameter values</span>${info("Balanced: the ranges are split into regions by the number and stability of equilibria, and every region gets a fair share of the data (half equally, half by area).")}</div>
      <div class="flex flex-wrap gap-3">${[["uniform", "uniform over the ranges"], ["balanced", "balanced across regions"]].map(([v, l]) => `<label class="inline-flex items-center gap-2.5 px-3.5 py-2 rounded-lg ${d.param_sampling === v ? "bg-primary-fixed/60" : "bg-surface-container-low"} cursor-pointer">
        <input type="radio" name="ps" value="${v}" ${d.param_sampling === v ? "checked" : ""}><span class="text-body-sm">${l}</span></label>`).join("")}</div>
      ${setup.thin.length ? `<p class="hint">The first look found thin regions (${setup.thin.map(esc).join(", ")}): balanced sampling gives them enough data.</p>` : ""}</div>
    <div class="bg-surface-container-low rounded-xl p-5 flex flex-col gap-4">
      <div class="flex flex-wrap items-center justify-between gap-3"><div class="flex items-center gap-1.5"><span class="label">Train / validation / test split</span>${info("Split by whole chunks, so validation and test trajectories are never seen in training. Validation picks the best epoch; test is used only for the final score.")}</div>
        <div class="flex items-center gap-3">${[["train", "Train", "bg-primary"], ["val", "Validation", "bg-status-amber"], ["test", "Test", "bg-source-blue"]].map(([k, l, c]) =>
          `<div class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-full ${c}"></span><span class="text-label-sm text-on-surface-variant">${l}</span>
          <input class="field !w-16 !py-1 text-right" type="number" min="0" max="95" data-split="${k}" value="${S.split[k]}"><span class="text-mono-data text-on-surface-variant">%</span></div>`).join("")}</div></div>
      <div class="w-full h-3 rounded-full overflow-hidden flex bg-surface-container-high">
        <div class="h-full bg-primary" style="width:${S.split.train}%"></div><div class="h-full bg-status-amber" style="width:${S.split.val}%"></div><div class="h-full bg-source-blue" style="width:${S.split.test}%"></div></div>
      <div class="font-mono text-mono-data text-on-surface-variant" id="summary"></div></div>
    ${setup.findings ? `<div class="flex flex-wrap items-center gap-4 p-4 rounded-xl border border-border-subtle">
      <label class="inline-flex items-center gap-2 text-body-sm"><input type="checkbox" id="use-f" ${S.use_findings ? "checked" : ""}> Use my analysis (${setup.findings} finding${setup.findings === 1 ? "" : "s"})</label>
      <div class="flex items-center gap-2"><span class="label">Weight</span><input class="field !w-20" type="number" step="0.1" min="0" id="fw" value="${S.findings_weight}"></div>
      <span class="hint">Equilibria and bifurcation points become extra BifNet targets; limit cycles add trajectories for every model. <a class="text-primary" href="#/analyse?tab=yours">See the list</a></span></div>` : ""}`;
  const upd = () => {
    const ex = S.data.n_chunks * S.data.chunk_len;
    const f = (x) => Math.round(ex * x / 100).toLocaleString();
    const sum = S.split.train + S.split.val + S.split.test;
    $("#summary", box).innerHTML = `${(+S.data.n_chunks).toLocaleString()} chunks × ${S.data.chunk_len} steps = ${ex.toLocaleString()} examples · ${f(S.split.train)} train · ${f(S.split.val)} validation · ${f(S.split.test)} test · about ${Math.max(1, Math.round(ex * ctx.state.system.n * 8 / 1e6))} MB` +
      (sum !== 100 ? ` <span class="text-status-coral">· the split adds up to ${sum}%</span>` : "");
  };
  $$("[data-d]", box).forEach((i) => (i.oninput = () => { S.data[i.dataset.d] = i.type === "number" ? +i.value : i.value; upd(); renderGo(main, setup); }));
  $$("input[name=ps]", box).forEach((i) => (i.onchange = () => { S.data.param_sampling = i.value; renderData(main, setup); }));
  $$("[data-split]", box).forEach((i) => (i.onchange = () => {
    S.split[i.dataset.split] = Math.max(0, Math.min(95, +i.value || 0));
    if (i.dataset.split !== "test") S.split.test = Math.max(0, 100 - S.split.train - S.split.val);
    renderData(main, setup);
  }));
  const uf = $("#use-f", box), fw = $("#fw", box);
  if (uf) uf.onchange = () => (S.use_findings = uf.checked);
  if (fw) fw.oninput = () => (S.findings_weight = +fw.value);
  upd();
}

const SHORT = { sindy: "Sparse polynomial", bifnet: "Knowledge-guided", bifnet_plain: "Plain network", euler_map: "Euler stepper",
  mlp_map: "Baseline stepper", neural_ode: "Continuous-time", esn: "Reservoir" };

function renderModels(main, setup) {
  const box = $("#models", main);
  if (!S.models.length) { box.innerHTML = emptyState("model_training", "No recommendations", "Choose parameters to vary first."); return; }
  if (S.focus == null || S.focus >= S.models.length) S.focus = 0;
  const MF = setup.model_fields, TF = setup.train_fields;
  const big = (m, i) => {
    const archKeys = Object.keys(MF).filter((k) => MF[k][1].includes(m.kind));
    const trainKeys = m.kind === "sindy" ? [] : Object.keys(TF).filter((k) => (k.startsWith("w_") ? m.kind === "bifnet" : true));
    const ctl = (spec, key, val, rec, group) => {
      const [label, , , type, lo, hi, tip] = group === "arch" ? spec : [spec[0], null, spec[1], spec[2], spec[3], spec[4], spec[5]];
      let input;
      if (Array.isArray(type)) input = `<select class="field !font-sans" data-g="${group}" data-k="${key}">${type.map((o) => `<option ${o === val ? "selected" : ""}>${o}</option>`).join("")}</select>`;
      else if (type === "bool") input = `<label class="inline-flex items-center gap-2 h-[38px]"><input type="checkbox" data-g="${group}" data-k="${key}" ${val ? "checked" : ""}><span class="text-body-sm">${val ? "on" : "off"}</span></label>`;
      else input = `<input class="field" type="number" step="${type === "int" ? 1 : "any"}" ${lo != null ? `min="${lo}"` : ""} ${hi != null ? `max="${hi}"` : ""} data-g="${group}" data-k="${key}" value="${val}">`;
      const changed = rec !== undefined && String(val) !== String(rec);
      return `<div class="flex flex-col gap-1"><div class="flex items-center gap-1"><span class="label normal-case">${label}</span>${info(tip)}</div>${input}
        <span class="text-[11px] ${changed ? "text-status-amber" : "text-on-surface-variant"}">Recommended: ${rec === undefined ? "–" : esc(String(rec))}</span></div>`;
    };
    const archDefault = (k) => (k in m.rec.arch ? m.rec.arch[k] : MF[k][2]);
    const trainDefault = (k) => (k in m.rec.train ? m.rec.train[k] : TF[k][1]);
    const arch = archKeys.map((k) => ctl(MF[k], k, k in m.arch ? m.arch[k] : archDefault(k), archDefault(k), "arch")).join("");
    const train = trainKeys.map((k) => ctl(TF[k], k, k in m.train ? m.train[k] : trainDefault(k), trainDefault(k), "train")).join("");
    return `<div class="card p-5 flex flex-col gap-4" data-m="${i}">
      <div class="flex flex-wrap items-center gap-3">
        <input type="checkbox" class="w-4 h-4" data-en ${m.enabled ? "checked" : ""}>
        <b class="text-headline-sm">${esc(m.label)}</b>
        ${m.score >= 0.85 ? `<span class="badge bg-primary-fixed text-on-primary-fixed">Recommended</span>` : ""}
        <span class="ml-auto font-mono text-mono-data text-primary bg-primary-fixed/40 px-2 py-1 rounded">Score ${(+m.score).toFixed(2)}</span>
        <button class="btn-ghost !px-1 text-primary" data-reset>Reset to recommended</button></div>
      <p class="text-body-sm text-on-surface-variant">${esc(m.reason)}</p>
      ${m.warning ? `<p class="text-label-sm text-status-amber flex items-center gap-1">${icon("warning", "text-[15px]")} ${esc(m.warning)}</p>` : ""}
      ${arch ? `<div class="grid grid-cols-2 lg:grid-cols-4 gap-4">${arch}</div>` : ""}
      ${train ? `<div class="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-3 border-t border-border-subtle">${train}</div>`
        : `<p class="hint">SINDy is fitted by sparse regression on its own fine-step data: no epochs or batches.</p>`}</div>`;
  };
  const tile = (m, i) => `<div class="card p-4 flex items-start gap-3 cursor-pointer hover:border-primary/50 ${m.enabled ? "" : "opacity-80"}" data-m="${i}" data-tile>
      <input type="checkbox" class="w-4 h-4 mt-1" data-en ${m.enabled ? "checked" : ""}>
      <div class="flex-1 min-w-0"><div class="text-title-md">${esc(m.label)}</div><div class="text-body-sm text-on-surface-variant">${esc(SHORT[m.kind] || m.kind)}</div>
        <div class="text-[11px] text-primary mt-1">Settings ›</div></div>
      <span class="font-mono text-mono-data text-primary bg-primary-fixed/40 px-2 py-0.5 rounded">${(+m.score).toFixed(2)}</span></div>`;
  box.innerHTML = big(S.models[S.focus], S.focus) +
    `<div class="grid grid-cols-1 md:grid-cols-3 gap-3">${S.models.map((m, i) => (i === S.focus ? "" : tile(m, i))).join("")}</div>
    <div class="flex items-center gap-3"><select class="field !w-auto !font-sans" id="add-kind">${Object.entries(setup.kind_label).filter(([k]) => k !== "esn").map(([k, l]) => `<option value="${k}">${l}</option>`).join("")}</select>
    <button class="btn-ghost" id="add-model">${icon("add", "text-[16px]")} Add another model</button></div>`;
  $$("[data-m]", box).forEach((card) => {
    const m = S.models[+card.dataset.m];
    const en = $("[data-en]", card);
    en.onclick = (e) => e.stopPropagation();
    en.onchange = (e) => { m.enabled = e.target.checked; renderGo(main, setup); };
    if (card.hasAttribute("data-tile")) { card.onclick = () => { S.focus = +card.dataset.m; renderModels(main, setup); }; return; }
    $("[data-reset]", card).onclick = () => { m.arch = { ...m.rec.arch }; m.train = { ...m.rec.train }; renderModels(main, setup); };
    $$("[data-g]", card).forEach((inp) => (inp.onchange = () => {
      const v = inp.type === "checkbox" ? inp.checked : inp.type === "number" ? +inp.value : inp.value;
      m[inp.dataset.g][inp.dataset.k] = v;
      renderModels(main, setup);
      renderGo(main, setup);
    }));
  });
  $("#add-model", box).onclick = () => {
    const k = $("#add-kind", box).value;
    S.models.push({ name: k + (S.models.filter((m) => m.kind === k).length ? `_${S.models.length}` : ""), kind: k, label: setup.kind_label[k], score: 0, reason: "Added by you.", warning: "",
      enabled: true, arch: {}, train: k === "bifnet" ? { w_eq: 1.0, w_jac: 0.1, w_far: 0.01 } : {}, rec: { arch: {}, train: k === "bifnet" ? { w_eq: 1.0, w_jac: 0.1, w_far: 0.01 } : {} } });
    S.focus = S.models.length - 1;
    renderModels(main, setup);
    renderGo(main, setup);
  };
}

function payload() {
  return { vary: S.vary, data: { ...S.data }, split: { train: S.split.train / 100, val: S.split.val / 100, test: S.split.test / 100 },
    models: S.models.filter((m) => m.enabled).map((m) => ({ name: m.name, kind: m.kind, arch: m.arch, train: m.train })),
    seeds: S.seeds.split(",").map((x) => parseInt(x.trim(), 10)).filter((x) => !Number.isNaN(x)), tag: S.tag, use_findings: S.use_findings, findings_weight: S.findings_weight };
}

const estimate = debounce(async (main) => {
  const el = $("#est", main);
  if (!el) return;
  try {
    const p = payload();
    const r = await api.post("/api/train/estimate", { ...p, models: p.models.map((m) => ({ ...m, kind: m.kind === "bifnet_plain" ? "bifnet" : m.kind })) });
    el.textContent = r.minutes ? `Estimated time: about ${Math.max(1, Math.round(r.minutes))} min${ctx.state.gpu.startsWith("CPU") ? " (CPU only)" : " on the GPU"}` : "Estimated time: unknown until a first run";
  } catch { el.textContent = ""; }
}, 500);

// Training again with a seed that was already used (same data and settings) gives an exact copy of the earlier
// model: it adds nothing to a replicate study. Warn, and offer the next unused seeds.
async function seedCheck(main, setup) {
  const box = $("#seed-warn", main);
  if (!box) return;
  let used = {};
  try { used = await api.get("/api/train/used_seeds"); } catch { return; }
  const seeds = payload().seeds.length ? payload().seeds : [0];
  const names = S.models.filter((m) => m.enabled).map((m) => m.name);
  const clash = names.map((n) => [n, seeds.filter((x) => (used[n] || []).includes(x))]).filter(([, xs]) => xs.length);
  if (!clash.length) { box.innerHTML = ""; return; }
  const taken = new Set(names.flatMap((n) => used[n] || []));
  const free = [];
  for (let k = 0; free.length < seeds.length; k++) if (!taken.has(k)) free.push(k);
  box.innerHTML = `<div class="mt-1 flex flex-col gap-2">${warnRow(`Already trained with ${clash.map(([n, xs]) => `${n} (seed ${xs.join(", ")})`).join(", ")}. With unchanged data and settings, the same seed gives an exact copy of that model, which adds nothing to a comparison of seeds.`)}
    <div><button class="btn-secondary !py-1.5" id="seed-free">Use unused seeds: ${free.join(", ")}</button></div></div>`;
  $("#seed-free", box).onclick = () => { S.seeds = free.join(", "); renderGo(main, setup); };
}

function renderGo(main, setup) {
  const box = $("#go", main);
  const n = S.models.filter((m) => m.enabled).length;
  const seeds = payload().seeds.length || 1;
  box.innerHTML = `<div class="w-full flex flex-col gap-4">
    <span class="flex items-center gap-2 text-mono-data font-mono text-on-surface-variant">${icon("schedule", "text-[18px]")}<span id="est">Estimated time: …</span></span>
    <div class="flex flex-wrap items-center gap-3">
      <input class="field !w-64 !font-sans !bg-surface-card" id="tag" placeholder="Experiment tag (e.g. tb-sweep-v1)" value="${esc(S.tag)}">
      <div class="flex items-center gap-2"><span class="label">Seeds</span>${info("Each model is trained once per seed. Several seeds (0, 1, 2) show whether a result is reliable.")}<input class="field !w-24 !bg-surface-card" id="seeds" value="${esc(S.seeds)}"></div>
      <button class="btn-primary" id="train-go" ${!n || !S.vary.length ? "disabled" : ""}>${icon("play_arrow", "text-[18px]")} Train ${n * seeds} model${n * seeds === 1 ? "" : "s"}</button></div>
    <div id="seed-warn"></div></div>`;
  $("#seeds", box).onchange = (e) => { S.seeds = e.target.value; renderGo(main, setup); };
  seedCheck(main, setup);
  $("#tag", box).oninput = (e) => (S.tag = e.target.value);
  $("#train-go", box).onclick = async () => {
    try {
      await api.post("/api/train", payload());
      toast("Training started", "ok");
      await refresh(false);
      renderJobs(main);
    } catch (e) { toast(e.message, "error"); }
  };
  estimate(main);
}

async function renderJobs(main) {
  const box = $("#jobs", main);
  if (!box) return;
  const rows = (await api.get("/api/jobs?kind=train")).filter((j) => (j.label || "").endsWith(ctx.state.system.name) || j.id.endsWith(ctx.state.system.name)).slice(0, 6);
  const open = $$("details[open] [data-log]", box).map((p) => p.dataset.log);
  box.innerHTML = rows.map((j) => jobRow(j)).join("") || `<p class="hint">No training jobs for this system yet.</p>`;
  bindJobRows(box);
  open.forEach((id) => { const d = $(`[data-log="${id}"]`, box)?.closest("details"); if (d) d.open = true; });
}
