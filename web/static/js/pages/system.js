// Page 1 — System: choose or write a system, the first look, interactive phase portrait.
import { $, $$, api, bindMenu, csv, debounce, downloadBlob, emptyState, errorRow, esc, icon, info, menuButton, N, num,
  figureItems, pageHeader, plotDownloads, sectionTitle, systemContext, tex, texEq, texNum, texRange, toast, typeset, baseLayout, plotConfig, COLORS } from "../util.js";
import { ctx, loadLook, onState, refresh } from "../app.js";
import { renderLook } from "../lookview.js";

let off = null;
let mode = "current";
const EXAMPLE = "x' = y\ny' = mu - x^2 + y (nu - x - x^3)";
const draft = { text: "", read: null, values: {}, vary: {}, ranges: {}, why: {}, region: {}, name: "", look: null, poll: null };

export function leave() { if (off) off(); off = null; clearTimeout(draft.poll); }

export async function render(main) {
  if (ctx.query.new) mode = "write";
  main.innerHTML = pageHeader({ crumb: "01 / Model definition", title: "System", purpose: "Define the ODE system, see its first-look structure before choosing values, and explore trajectories interactively.",
    needs: "nothing", produces: "a system with values, ranges and a state region", next: ["analyse", "Analyse"] }) + `
    <section class="mb-10">${sectionTitle("A", "Source")}
      <div class="flex flex-wrap gap-1 p-1 rounded-xl bg-surface-container-low w-fit mb-4" id="src">
        ${[["current", "Current system"], ["library", "Benchmark library"], ["projects", "My projects"], ["write", "Write a new system"], ["json", "Paste JSON"]]
          .map(([k, l]) => `<button class="px-3.5 py-1.5 rounded-lg text-label-md ${mode === k ? "bg-surface-card text-on-surface shadow-sm" : "text-on-surface-variant hover:text-on-surface"}" data-src="${k}">${l}</button>`).join("")}</div>
      <div id="src-body"></div></section>
    <section class="mb-10" id="look-sec">${sectionTitle("B", "First look", "", "worked out automatically from the equations")}<div id="look"></div></section>
    <section class="mb-10" id="explore-sec">${sectionTitle("C", "Explore trajectories", menuButton("ex-dl"), "click in the phase portrait to start a trajectory")}<div id="explore"></div></section>`;
  $$("[data-src]", main).forEach((b) => (b.onclick = () => { mode = b.dataset.src; render(main); typeset(main); }));
  const body = $("#src-body", main);
  ({ current: renderCurrent, library: renderLibrary, projects: renderProjects, write: renderWriter, json: renderJson })[mode](body);
  const showLook = mode !== "write";
  $("#look-sec", main).classList.toggle("hidden", !showLook);
  $("#explore-sec", main).classList.toggle("hidden", !showLook);
  if (showLook) {
    drawLook();
    renderExplore($("#explore", main));
  }
  if (off) off();
  off = onState((st, changed, what) => { if (what === "look" && showLook) drawLook(); });
}

// ------------------------------------------------------------------ current system: values, ranges, region
function renderCurrent(box) {
  const s = ctx.state.system, names = s.names;
  const why = ((ctx.look && ctx.look.look && ctx.look.look.plane) || {}).reason || {};
  box.innerHTML = `<div class="card p-5 flex flex-col gap-5">
    <div class="flex items-start justify-between gap-4"><div class="eq-list flex flex-col gap-1 text-[15px]">${s.equations_tex.map((e) => `<div data-tex="${esc(e)}" data-display></div>`).join("")}</div>
      <span class="font-mono text-mono-data text-on-surface-variant whitespace-nowrap">${esc(s.name)} · ${s.n}D autonomous ODE</span></div>
    <div><div class="label mb-2">Parameters ${info("Vary: the parameter is sampled over its range in training and analysed over it. Ranges come from the first look; change them freely.")}</div>
    <table class="tbl"><thead><tr><th>Name</th><th>Value</th><th>Vary</th><th>Min</th><th>Max</th><th>Why this range</th></tr></thead><tbody>
      ${Object.entries(s.params).map(([p, v]) => { const r = s.param_ranges[p]; return `<tr data-p="${esc(p)}"><td data-tex="${esc(N(names, p))}"></td>
        <td><input class="field w-28" type="number" step="any" value="${v}" data-k="value"></td>
        <td><input type="checkbox" class="accent-[rgb(var(--c-primary))] w-4 h-4" data-k="vary" ${r ? "checked" : ""}></td>
        <td><input class="field w-28" type="number" step="any" value="${r ? r[0] : ""}" data-k="min" ${r ? "" : "disabled"}></td>
        <td><input class="field w-28" type="number" step="any" value="${r ? r[1] : ""}" data-k="max" ${r ? "" : "disabled"}></td>
        <td class="text-label-sm text-on-surface-variant max-w-[300px]">${why[p] ? `<div class="flex items-start gap-2"><span class="badge-exact shrink-0">first look</span><span>${esc(why[p])}</span></div>` : ""}</td></tr>`; }).join("")}</tbody></table></div>
    <div><div class="label mb-2">State region ${info("Where trajectories start and where the analysis looks.")}</div>
      <div class="flex flex-wrap gap-4">${s.states.map((k) => { const r = (s.region || {})[k] || ["", ""]; return `<div class="flex items-center gap-2" data-r="${esc(k)}">
        <span data-tex="${esc(N(names, k))}"></span><input class="field w-24" type="number" step="any" value="${r[0]}" data-k="lo"><span class="text-on-surface-variant">to</span>
        <input class="field w-24" type="number" step="any" value="${r[1]}" data-k="hi"></div>`; }).join("")}</div></div>
    <div class="flex items-center gap-3"><button class="btn-primary" id="save-cur">${icon("save", "text-[16px]")} Save changes</button>
      <span class="hint" id="cur-msg">${s.library ? "A benchmark system: saving keeps your changes in its project." : ""}</span></div></div>`;
  $$("[data-k=vary]", box).forEach((cb) => (cb.onchange = () => {
    const tr = cb.closest("tr");
    $$("[data-k=min],[data-k=max]", tr).forEach((i) => { i.disabled = !cb.checked; if (cb.checked && i.value === "") { const v = +$("[data-k=value]", tr).value; i.value = i.dataset.k === "min" ? v - Math.max(1, Math.abs(v)) : v + Math.max(1, Math.abs(v)); } });
  }));
  $("#save-cur", box).onclick = async () => {
    const params = {}, ranges = {}, region = {};
    for (const tr of $$("tr[data-p]", box)) {
      const p = tr.dataset.p;
      params[p] = +$("[data-k=value]", tr).value;
      if ($("[data-k=vary]", tr).checked) ranges[p] = [+$("[data-k=min]", tr).value, +$("[data-k=max]", tr).value];
    }
    for (const d of $$("[data-r]", box)) {
      const lo = $("[data-k=lo]", d).value, hi = $("[data-k=hi]", d).value;
      if (lo !== "" && hi !== "") region[d.dataset.r] = [+lo, +hi];
    }
    try {
      await api.post("/api/system/update", { params, param_ranges: ranges, replace_ranges: true, region });
      toast("Saved", "ok");
      await refresh(true);
    } catch (e) { toast(e.message, "error"); }
  };
}

function drawLook() {
  const box = $("#look");
  if (!box) return;
  const s = ctx.state.system;
  renderLook(box, ctx.look, s, {
    where: "cur",
    onApplyBox: async (sug) => {
      await api.post("/api/system/update", { param_ranges: sug.box, region: sug.region });
      toast("Ranges and region applied", "ok");
      await refresh(true);
    },
    onApplyValues: async (sug) => {
      await api.post("/api/system/update", { params: sug.values });
      toast("Values applied", "ok");
      await refresh(true);
    },
    onRetry: () => loadLook(true),
    onChanged: () => refresh(true),
  });
}

// ------------------------------------------------------------------ library and projects
async function renderLibrary(box) {
  box.innerHTML = `<div class="text-body-sm text-on-surface-variant">Loading…</div>`;
  const lib = await api.get("/api/library");
  box.innerHTML = `<div class="grid grid-cols-1 lg:grid-cols-2 gap-3">${lib.map((x) => `<div class="card p-4 flex flex-col gap-2">
    <div class="flex items-center justify-between"><b class="text-title-md">${esc(x.name)}</b><span class="chip">${x.n}D · ${x.params.length} parameters</span></div>
    <div class="eq-list flex flex-col gap-0.5 overflow-x-auto scroll-quiet">${x.equations_tex.map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}</div>
    <p class="text-body-sm text-on-surface-variant">${esc(x.description)}</p>
    <div><button class="btn-secondary" data-use="${esc(x.name)}">Use this system</button></div></div>`).join("")}</div>`;
  typeset(box);
  $$("[data-use]", box).forEach((b) => (b.onclick = async () => {
    await api.post("/api/system/use", { name: b.dataset.use });
    mode = "current";
    await refresh(true);
  }));
}

async function renderProjects(box) {
  const rows = await api.get("/api/projects");
  if (!rows.length) { box.innerHTML = emptyState("folder_open", "No projects yet", "Write a system or pick one from the library."); return; }
  box.innerHTML = `<div class="card overflow-hidden"><table class="tbl"><thead><tr><th>Project</th><th>Equations</th><th>Analysis</th><th>Models</th><th></th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td class="font-medium">${esc(r.name)}</td><td class="eq-list">${r.equations_tex.slice(0, 3).map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}</td>
      <td>${esc({ none: "not run", current: "done", outdated: "out of date" }[r.analysis])}</td><td>${r.models}</td>
      <td><button class="btn-secondary" data-open="${esc(r.name)}">Open</button></td></tr>`).join("")}</tbody></table></div>`;
  typeset(box);
  $$("[data-open]", box).forEach((b) => (b.onclick = async () => {
    await api.post("/api/projects/open", { name: b.dataset.open });
    mode = "current";
    await refresh(true);
  }));
}

function renderJson(box) {
  box.innerHTML = `<div class="card p-5 flex flex-col gap-3"><p class="text-body-sm text-on-surface-variant">A system as JSON: name, states, params, equations, param_ranges, region.</p>
    <textarea id="json-in" class="field font-mono h-56" placeholder='{"name": "my_system", "states": ["x", "y"], "params": {"mu": 0.5}, "equations": {"x": "y", "y": "mu - x**2"}}'></textarea>
    <div><button class="btn-primary" id="json-use">Use this system</button></div></div>`;
  $("#json-use", box).onclick = async () => {
    try {
      const d = JSON.parse($("#json-in", box).value);
      await api.post("/api/system/save", d);
      mode = "current";
      await refresh(true);
    } catch (e) { toast(e.message, "error"); }
  };
}

// ------------------------------------------------------------------ writer
function renderWriter(box) {
  if (!draft.text) draft.text = EXAMPLE;
  box.innerHTML = `<div class="flex flex-col gap-4">
    <div class="card p-5 flex flex-col gap-3">
      <div class="label">Describe it in words (optional) ${info("The assistant writes the equations for you; you check them before using them.")}</div>
      <div class="flex gap-2"><input id="describe" class="field flex-1 !font-sans !text-body-sm" placeholder="e.g. a predator-prey model with logistic prey growth and a Holling type II response">
        <button class="btn-secondary whitespace-nowrap" id="ask-ai">${icon("auto_awesome", "text-[16px]")} Ask the assistant</button></div></div>
    <div class="card p-5 flex flex-col gap-4">
      <div class="flex items-center justify-between"><div class="label">Differential equations ${info("One per line. Accepts x' = …, dx/dt = …, ẋ = …, x'' = … (second order), and LaTeX such as \\dot{x} = -\\mu x. Greek names are fine: mu, nu, lambda… Powers: ^ or **. Functions: sin, cos, exp, tanh…")}</div>
        <span class="font-mono text-mono-data text-on-surface-variant" id="eq-kind"></span></div>
      <div class="flex rounded-lg bg-surface-container-low overflow-hidden border border-transparent focus-within:border-primary">
        <pre id="gutter" class="select-none text-right font-mono text-[13px] leading-6 py-3 pl-4 pr-3 text-on-surface-variant/60"></pre>
        <textarea id="eqs" class="flex-1 bg-transparent outline-none resize-none font-mono text-[13px] leading-6 py-3 pr-4 h-40" spellcheck="false">${esc(draft.text)}</textarea></div>
      <div class="flex flex-col gap-2" id="preview"></div></div>
    <div class="card p-5 flex flex-col gap-4" id="draft-params"></div>
    <div id="draft-look"></div>
    <div class="card p-5 flex flex-wrap items-end gap-4">
      <div class="flex flex-col gap-1.5"><label class="label" for="dname">Project name</label><input id="dname" class="field w-64 !font-sans" value="${esc(draft.name || "my_system")}"></div>
      <button class="btn-primary" id="save-draft">${icon("save", "text-[16px]")} Save as a project</button>
      <span class="hint">Saving makes it the current system; analysis, models and the chat are kept with it.</span></div></div>`;
  const eqs = $("#eqs", box);
  const reread = debounce(() => readDraft(box), 500);
  const gutter = () => { $("#gutter", box).textContent = Array.from({ length: Math.max(1, eqs.value.split("\n").length) }, (_, i) => i + 1).join("\n"); };
  gutter();
  eqs.oninput = () => { draft.text = eqs.value; gutter(); reread(); };
  $("#dname", box).oninput = (e) => (draft.name = e.target.value);
  $("#ask-ai", box).onclick = () => {
    const t = $("#describe", box).value.trim();
    if (!t) return toast("Describe the system first", "error");
    import("../assistant.js").then((a) => a.ask(`Write this system as a system proposal (equations, parameters with values and ranges, state region): ${t}`));
  };
  $("#save-draft", box).onclick = () => saveDraft(box);
  readDraft(box);
}

async function readDraft(box) {
  const pv = $("#preview", box);
  if (!pv) return;
  const r = await api.post("/api/system/read", { text: draft.text, values: draft.values });
  draft.read = r;
  if (!r.ok) {
    pv.innerHTML = `<div class="text-body-sm text-status-coral">Not readable yet: ${esc(r.error)}</div>${(r.notes || []).map((n) => `<p class="hint">${esc(n)}</p>`).join("")}`;
    return;
  }
  for (const p of r.params) {
    if (!(p in draft.values)) draft.values[p] = 1.0;
    if (!(p in draft.vary)) draft.vary[p] = false;
  }
  const kind = $("#eq-kind", box);
  if (kind) kind.textContent = `${r.states.length}D ${r.autonomous === false ? "non-autonomous" : "autonomous"} ODE`;
  const chip = (t) => `<span class="px-2 py-0.5 rounded-md bg-surface-container-low" data-tex="${esc(t)}"></span>`;
  pv.innerHTML = `<div class="flex flex-wrap items-center gap-2 text-body-sm text-on-surface-variant">Read as: <span>states</span>${r.states.map((k) => chip(N(r.names, k))).join("")}
      <span class="ml-2">parameters</span>${r.params.map((k) => chip(N(r.names, k))).join("") || "<span>none</span>"}</div>
    <div class="rounded-lg bg-primary-fixed/25 border border-primary/15 px-4 py-2.5 eq-list flex flex-col gap-0.5">${r.equations_tex.map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}</div>` +
    (r.notes || []).map((n) => `<p class="hint">${esc(n)}</p>`).join("");
  typeset(pv);
  renderDraftParams(box);
  draftLook(box);
}

function draftSystem() {
  const r = draft.read;
  if (!r || !r.ok) return null;
  const ranges = {};
  for (const p of r.params) if (draft.vary[p] && draft.ranges[p]) ranges[p] = draft.ranges[p];
  return { name: draft.name || "draft", states: r.states, params: Object.fromEntries(r.params.map((p) => [p, +draft.values[p]])),
    equations: r.equations, param_ranges: ranges, region: draft.region };
}

function renderDraftParams(box) {
  const r = draft.read, el = $("#draft-params", box);
  if (!el || !r || !r.ok) return;
  const regTex = r.states.filter((k) => draft.region[k]).map((k) => `${N(r.names, k)} \\in [${texNum(draft.region[k][0])},\\, ${texNum(draft.region[k][1])}]`).join(",\\ ");
  el.innerHTML = `<div class="flex items-center justify-between"><div class="label">Parameters &amp; ranges ${info("Values: where the system sits. Vary: parameters swept in analysis and training, over [min, max]. The first look below suggests both, with reasons.")}</div>
    ${regTex ? `<span class="text-label-sm text-on-surface-variant">State region: <span data-tex="${esc(regTex)}"></span></span>` : ""}</div>
    ${r.params.length ? `<table class="tbl"><thead><tr><th>Name</th><th>Value</th><th>Vary</th><th>Min</th><th>Max</th><th>Why this range</th></tr></thead><tbody>
    ${r.params.map((p) => { const rg = draft.ranges[p] || ["", ""]; return `<tr data-p="${esc(p)}"><td data-tex="${esc(N(r.names, p))}"></td>
      <td><input class="field w-24" type="number" step="any" value="${draft.values[p]}" data-k="value"></td>
      <td><input type="checkbox" class="w-4 h-4" data-k="vary" ${draft.vary[p] ? "checked" : ""}></td>
      <td><input class="field w-24" type="number" step="any" value="${rg[0]}" data-k="min"></td>
      <td><input class="field w-24" type="number" step="any" value="${rg[1]}" data-k="max"></td>
      <td class="text-label-sm text-on-surface-variant max-w-[300px]">${draft.why[p] ? `<div class="flex items-start gap-2"><span class="badge-exact shrink-0">first look</span><span>${esc(draft.why[p].replace(/^first look: /, ""))}</span></div>` : ""}</td></tr>`; }).join("")}</tbody></table>` : `<p class="hint">No parameters.</p>`}
    <div><div class="label mb-2">State region</div><div class="flex flex-wrap gap-4">${r.states.map((k) => { const g = draft.region[k] || ["", ""]; return `<div class="flex items-center gap-2" data-r="${esc(k)}">
      <span data-tex="${esc(N(r.names, k))}"></span><input class="field w-24" type="number" step="any" value="${g[0]}" data-k="lo"><span class="text-on-surface-variant">to</span>
      <input class="field w-24" type="number" step="any" value="${g[1]}" data-k="hi"></div>`; }).join("")}</div></div>`;
  typeset(el);
  const changed = debounce(() => draftLook(box), 700);
  $$("tr[data-p]", el).forEach((tr) => {
    const p = tr.dataset.p;
    $("[data-k=value]", tr).oninput = (e) => { draft.values[p] = +e.target.value; changed(); };
    $("[data-k=vary]", tr).onchange = (e) => { draft.vary[p] = e.target.checked; };
    const setR = () => { const a = $("[data-k=min]", tr).value, b = $("[data-k=max]", tr).value; if (a !== "" && b !== "") { draft.ranges[p] = [+a, +b]; draft.vary[p] = true; $("[data-k=vary]", tr).checked = true; } };
    $("[data-k=min]", tr).oninput = setR;
    $("[data-k=max]", tr).oninput = setR;
  });
  $$("[data-r]", el).forEach((d) => {
    const setG = () => { const a = $("[data-k=lo]", d).value, b = $("[data-k=hi]", d).value; if (a !== "" && b !== "") draft.region[d.dataset.r] = [+a, +b]; };
    $("[data-k=lo]", d).oninput = setG;
    $("[data-k=hi]", d).oninput = setG;
  });
}

async function draftLook(box) {
  const el = $("#draft-look", box);
  const sys = draftSystem();
  if (!el || !sys) return;
  clearTimeout(draft.poll);
  const shown = { ...sys, names: draft.read.names, states: sys.states };
  let r;
  try { r = await api.post("/api/look", { system: { ...sys, param_ranges: {}, region: {} } }); } catch (e) { r = { status: "invalid", error: e.message }; }
  el.innerHTML = `<div class="mb-3 flex items-center gap-2"><span class="text-headline-sm">First look</span><span class="hint">from the equations as you write them</span></div><div id="dl"></div>`;
  renderLook($("#dl", el), r, shown, {
    where: "draft", draft: true,
    onApplyBox: (sug) => {
      for (const [p, rg] of Object.entries(sug.box)) { draft.ranges[p] = rg; draft.vary[p] = true; draft.why[p] = "first look: " + (sug.reason[p] || ""); }
      for (const p of draft.read.params) if (!(p in sug.box)) draft.vary[p] = false;
      if (Object.keys(sug.region).length) draft.region = { ...sug.region };
      renderDraftParams(box);
      toast("Suggested ranges and region filled in", "ok");
    },
    onApplyValues: (sug) => { Object.assign(draft.values, sug.values); renderDraftParams(box); draftLook(box); },
  });
  if (r.status === "running") draft.poll = setTimeout(() => draftLook(box), 2000);
}

async function saveDraft(box) {
  const sys = draftSystem();
  if (!sys) return toast("The equations are not readable yet", "error");
  if (!Object.keys(sys.param_ranges).length && Object.keys(sys.params).length) {
    if (!confirm("No parameter has a range yet, so nothing can be analysed or trained over a range. Save anyway?")) return;
  }
  try {
    await api.post("/api/system/save", { ...sys, name: draft.name || "my_system" });
    toast(`Saved ${draft.name || "my_system"}`, "ok");
    mode = "current";
    Object.assign(draft, { text: "", read: null, values: {}, vary: {}, ranges: {}, why: {}, region: {}, name: "" });
    location.hash = "#/system";
    await refresh(true);
  } catch (e) { toast(e.message, "error"); }
}

// ------------------------------------------------------------------ explore: interactive phase portrait
const ex = { trajs: [], params: null, tEnd: 20, backward: false, field: true, nullclines: false, phase: null };

async function renderExplore(box) {
  const s = ctx.state.system, names = s.names;
  if (!ex.params || ex.sys !== s.name) { ex.params = { ...s.params }; ex.trajs = []; ex.sys = s.name; }
  const sliders = Object.keys(s.params).map((p) => {
    const r = s.param_ranges[p] || [s.params[p] - Math.max(1, Math.abs(s.params[p])), s.params[p] + Math.max(1, Math.abs(s.params[p]))];
    return `<div class="flex flex-col gap-1"><div class="flex items-center justify-between"><span data-tex="${esc(N(names, p))}"></span><span class="font-mono text-mono-data text-primary" data-val="${esc(p)}">${num(ex.params[p])}</span></div>
      <input type="range" class="w-full accent-[rgb(var(--c-primary))]" min="${r[0]}" max="${r[1]}" step="${(r[1] - r[0]) / 200}" value="${ex.params[p]}" data-param="${esc(p)}">
      <div class="flex justify-between font-mono text-[11px] text-on-surface-variant"><span>${num(r[0])}</span><span>${num(r[1])}</span></div></div>`;
  }).join("");
  const kindTitle = s.n === 2 ? `Phase portrait <span data-tex="${esc(`(${s.states.map((k) => N(names, k)).join(",\\,")})`)}"></span>` : s.n === 1 ? "Phase line" : "Trajectories";
  box.innerHTML = `<div class="flex flex-col gap-4">
    <div class="plot-card rounded-xl border border-border-subtle p-4 grid grid-cols-1 xl:grid-cols-[1fr_230px] gap-4">
      <div class="flex flex-col gap-2 min-w-0">
        <div class="flex flex-wrap items-center gap-4"><span class="text-title-md">${kindTitle}</span>
          ${s.n === 2 ? `<span class="flex items-center gap-3 text-label-sm text-on-surface-variant"><span>● stable</span><span>○ unstable</span><span>× saddle</span></span>` : ""}</div>
        <div id="ex-plot" style="height:460px"></div></div>
      <div class="flex flex-col gap-4">
        <div class="rounded-xl bg-surface-container-low p-4 flex flex-col gap-4">
          <span class="label">Live parameters</span>${sliders || `<p class="hint">No parameters.</p>`}</div>
        <div class="flex flex-col gap-2.5 text-body-sm">
          <label class="flex items-center justify-between gap-2"><span class="label">Time span</span><input class="field !w-24 !py-1" type="number" step="any" id="ex-t" value="${ex.tEnd}"></label>
          <label class="flex items-center gap-2"><input type="checkbox" id="ex-back" ${ex.backward ? "checked" : ""}> backward in time too</label>
          ${s.n === 2 ? `<label class="flex items-center gap-2"><input type="checkbox" id="ex-field" ${ex.field ? "checked" : ""}> vector field</label>
          <label class="flex items-center gap-2"><input type="checkbox" id="ex-null" ${ex.nullclines ? "checked" : ""}> nullclines</label>` : ""}
          <div class="flex gap-2 mt-1"><button class="btn-secondary flex-1 justify-center !px-2" id="ex-rand">${icon("shuffle", "text-[16px]")} Random</button><button class="btn-secondary flex-1 justify-center !px-2" id="ex-clear">Clear</button></div></div></div></div>
    <div class="plot-card rounded-xl border border-border-subtle p-4 flex flex-col gap-2">
      <div class="flex items-center justify-between"><span class="text-title-md">Time series <span data-tex="${esc(s.states.map((k) => `${N(names, k)}(t)`).join(",\\ "))}"></span></span>
        <span class="text-label-sm text-on-surface-variant">of the last trajectory</span></div>
      <div id="ex-ts" style="height:210px"></div></div></div>`;
  typeset(box);
  const redraw = debounce(() => drawExplore(box, true), 250);
  $$("[data-param]", box).forEach((sl) => (sl.oninput = () => {
    ex.params[sl.dataset.param] = +sl.value;
    $(`[data-val="${sl.dataset.param}"]`, box).textContent = num(+sl.value);
    redraw();
  }));
  $("#ex-t", box).onchange = (e) => { ex.tEnd = +e.target.value || 20; drawExplore(box, true); };
  $("#ex-back", box).onchange = (e) => { ex.backward = e.target.checked; drawExplore(box, true); };
  const f = $("#ex-field", box), nl = $("#ex-null", box);
  if (f) f.onchange = (e) => { ex.field = e.target.checked; drawExplore(box, false); };
  if (nl) nl.onchange = (e) => { ex.nullclines = e.target.checked; drawExplore(box, false); };
  $("#ex-clear", box).onclick = () => { ex.trajs = []; drawExplore(box, false); };
  $("#ex-rand", box).onclick = () => {
    const reg = s.region || {};
    for (let i = 0; i < 4; i++) ex.trajs.push({ x0: s.states.map((k) => { const r = reg[k] || [-2, 2]; return r[0] + Math.random() * (r[1] - r[0]); }) });
    drawExplore(box, "traj");
  };
  bindMenu(document.getElementById("explore-sec") || box, "ex-dl", [
    { group: "Figure" },
    ...figureItems(() => $("#ex-plot", box), `${s.name}_phase`, `${s.name} phase portrait`),
    { group: "Data" },
    { label: "Trajectories (CSV)", run: () => {
      const rows = [];
      ex.trajs.forEach((t, i) => (t.data || []).forEach((x, k) => rows.push({ trajectory: i, t: t.t[k], ...Object.fromEntries(s.states.map((st, j) => [st, x[j]])) })));
      downloadBlob(new Blob([csv(rows)], { type: "text/csv" }), `${s.name}_trajectories.csv`);
    } },
  ]);
  if (!ex.trajs.length) {
    const reg = s.region || {};
    ex.trajs.push({ x0: s.states.map((k) => { const r = reg[k] || [-2, 2]; return r[0] + 0.62 * (r[1] - r[0]); }) });
    drawExplore(box, true);
  }
  else drawExplore(box, true);
}

async function drawExplore(box, recompute) {
  const s = ctx.state.system;
  const div = $("#ex-plot", box), ts = $("#ex-ts", box);
  if (!div) return;
  const body = { params: ex.params };
  if (recompute || !ex.phase) {
    if (recompute !== "traj" || !ex.phase) {
      try { ex.phase = await api.post("/api/phase", body); } catch (e) { div.innerHTML = errorRow(e.message); return; }
    }
    if (ex.trajs.length) {
      const r = await api.post("/api/simulate", { ...body, x0: ex.trajs.map((t) => t.x0), t_end: ex.tEnd, backward: ex.backward, dt: Math.min(0.01, ex.tEnd / 2000) });
      ex.trajs.forEach((t, i) => { t.data = r.forward[i]; t.back = r.backward ? r.backward[i] : null; t.t = r.t; });
    }
  }
  const ph = ex.phase;
  const traces = [];
  const C = COLORS.series;
  if (s.n === 1) {
    traces.push({ type: "scatter", mode: "lines", x: ph.line.x, y: ph.line.f, line: { color: COLORS.ink, width: 2 }, name: "f(x)" });
    traces.push({ type: "scatter", mode: "markers", x: ph.equilibria.map((e) => e.x[0]), y: ph.equilibria.map(() => 0),
      marker: { size: 11, color: ph.equilibria.map((e) => (e.stable ? COLORS.stable : "#fff")), line: { color: COLORS.stable, width: 2 } }, name: "equilibria" });
    Plotly.react(div, traces, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: s.plain[s.states[0]] } }, yaxis: { ...baseLayout().yaxis, title: { text: "dx/dt" }, zeroline: true, zerolinecolor: "#999" }, showlegend: false }), plotConfig);
  } else if (s.n === 2) {
    const [a0, a1] = ph.axes;
    if (ex.field) {
      const xs = [], ys = [];
      for (const ln of ph.streamlines) { for (const p of ln) { xs.push(p[0]); ys.push(p[1]); } xs.push(null); ys.push(null); }
      traces.push({ type: "scatter", mode: "lines", x: xs, y: ys, line: { color: "#cfc9bc", width: 0.9 }, hoverinfo: "skip", name: "flow", showlegend: false });
      const lim0 = (s.region || {})[a0] || [-1, 1], lim1 = (s.region || {})[a1] || [-1, 1];
      const ends = ph.streamlines.filter((l) => l.length > 2).map((l) => { const a = l[l.length - 2], b = l[l.length - 1];
        return [b[0], b[1], (Math.atan2((b[0] - a[0]) / (lim0[1] - lim0[0]), (b[1] - a[1]) / (lim1[1] - lim1[0])) * 180) / Math.PI]; });
      traces.push({ type: "scatter", mode: "markers", x: ends.map((e) => e[0]), y: ends.map((e) => e[1]), hoverinfo: "skip", showlegend: false,
        marker: { symbol: "triangle-up", size: 5, angle: ends.map((e) => e[2]), color: "#cfc9bc" } });
    }
    if (ex.nullclines && ph.grid) {
      traces.push({ type: "contour", x: ph.grid.x, y: ph.grid.y, z: ph.grid.u, contours: { start: 0, end: 0, size: 1, coloring: "none" }, line: { color: COLORS.series[2], width: 1.6 }, showscale: false, hoverinfo: "skip", name: `${s.plain[a0]}-nullcline` });
      traces.push({ type: "contour", x: ph.grid.x, y: ph.grid.y, z: ph.grid.v, contours: { start: 0, end: 0, size: 1, coloring: "none" }, line: { color: COLORS.series[1], width: 1.6 }, showscale: false, hoverinfo: "skip", name: `${s.plain[a1]}-nullcline` });
    }
    ex.trajs.forEach((t, i) => {
      if (t.data) traces.push({ type: "scatter", mode: "lines", x: t.data.map((p) => p[0]), y: t.data.map((p) => p[1]), line: { color: C[i % C.length], width: 2 }, name: `trajectory ${i + 1}`, showlegend: false });
      if (t.back) traces.push({ type: "scatter", mode: "lines", x: t.back.map((p) => p[0]), y: t.back.map((p) => p[1]), line: { color: C[i % C.length], width: 1.3, dash: "dot" }, showlegend: false, hoverinfo: "skip" });
      traces.push({ type: "scatter", mode: "markers", x: [t.x0[0]], y: [t.x0[1]], marker: { size: 6, color: C[i % C.length] }, showlegend: false, hoverinfo: "skip" });
    });
    const eq = ph.equilibria;
    traces.push({ type: "scatter", mode: "markers", x: eq.map((e) => e.x[0]), y: eq.map((e) => e.x[1]), name: "equilibria",
      marker: { size: 12, symbol: eq.map((e) => (e.kind.includes("saddle") ? "x-thin" : "circle")), color: eq.map((e) => (e.stable ? COLORS.ink : "#fff")), line: { color: COLORS.ink, width: 2 } },
      hovertemplate: eq.map((e) => `${e.kind}<br>(${e.x.map((v) => (+v).toPrecision(4)).join(", ")})<extra></extra>`) });
    const lim = s.region || {};
    const layout = baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: s.plain[a0] }, range: lim[a0] }, yaxis: { ...baseLayout().yaxis, title: { text: s.plain[a1] }, range: lim[a1] },
      showlegend: false, dragmode: "pan" });
    await Plotly.react(div, traces, layout, { ...plotConfig, scrollZoom: true });
    if (!div._clickBound) {
      div._clickBound = true;
      let down = null;
      div.addEventListener("mousedown", (e) => (down = [e.clientX, e.clientY]), true);
      window.addEventListener("mouseup", (e) => {
        if (!document.body.contains(div)) return;
        const d0 = down; down = null;
        if (!d0 || Math.hypot(e.clientX - d0[0], e.clientY - d0[1]) > 4) return;
        const fl = div._fullLayout, rect = div.getBoundingClientRect();
        const px = e.clientX - rect.left - fl.margin.l, py = e.clientY - rect.top - fl.margin.t;
        if (px < 0 || py < 0 || px > fl.width - fl.margin.l - fl.margin.r || py > fl.height - fl.margin.t - fl.margin.b) return;
        const x = fl.xaxis.p2l(px), y = fl.yaxis.p2l(py);
        const x0 = s.states.map((k, j) => (j === 0 ? x : j === 1 ? y : 0));
        ex.trajs.push({ x0 });
        drawExplore(box, "traj");
      }, true);
    }
  } else {
    ex.trajs.forEach((t, i) => t.data && traces.push({ type: "scatter3d", mode: "lines", x: t.data.map((p) => p[0]), y: t.data.map((p) => p[1]), z: t.data.map((p) => p[2]), line: { color: C[i % C.length], width: 4 }, name: `trajectory ${i + 1}` }));
    Plotly.react(div, traces, baseLayout({ scene: { xaxis: { title: s.plain[s.states[0]] }, yaxis: { title: s.plain[s.states[1]] }, zaxis: { title: s.plain[s.states[2]] } }, margin: { l: 0, r: 0, t: 0, b: 0 } }), plotConfig);
  }
  // time series of the last trajectory
  const last = ex.trajs.filter((t) => t.data).at(-1);
  if (last) {
    Plotly.react(ts, s.states.map((st, j) => ({ type: "scatter", mode: "lines", x: last.t, y: last.data.map((p) => p[j]), name: s.plain[st], line: { color: C[j % C.length], width: 1.8 } })),
      baseLayout({ margin: { l: 58, r: 18, t: 10, b: 36 }, xaxis: { ...baseLayout().xaxis, title: { text: "t" } }, legend: { orientation: "h", y: 1.15 } }), plotConfig);
  } else ts.innerHTML = `<p class="hint p-4">${s.n === 2 ? "Click in the phase portrait to start a trajectory; its time series appears here." : ""}</p>`;
}
