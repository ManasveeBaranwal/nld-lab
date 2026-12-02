// Page 2 — Analyse: the full ground truth, and the user's own findings.
import { $, $$, api, badge, baseLayout, bindMenu, downloadUrl, emptyState, errorRow, esc, icon, info, menuButton, N, num, pageHeader,
  plotConfig, plotDownloads, sectionTitle, statusDot, systemContext, tex, texEq, texNum, texRange, toast, typeset, warnRow } from "../util.js";
import { bindJobRows, ctx, jobRow, onState, refresh } from "../app.js";
import { basinsPlot, diagramPlot, regionColor, twoParamPlot } from "../plots.js";

let off = null, tab = "results", timer = null, exTimer = null;
export function leave() { if (off) off(); clearTimeout(timer); clearTimeout(exTimer); }

export async function render(main) {
  if (ctx.query.tab) tab = ctx.query.tab;
  main.innerHTML = pageHeader({ crumb: "02 / Ground truth", title: "Analyse", context: systemContext(ctx.state.system),
    purpose: "Compute the exact and numerical ground truth once: bifurcations, limit cycles and basins. Every later page reuses it.",
    needs: "a system with at least one varied parameter", produces: "bifurcation diagrams, limit cycles, two-parameter diagram, basins",
    next: ["train", "Train"] }) + `<div id="an-bar" class="mb-6"></div><div id="an-sug"></div>
    <div class="flex gap-1 p-1 rounded-xl bg-surface-container-low w-fit mb-5" id="an-tabs">
      ${[["results", "Saved results"], ["explore", "Explore (manual)"], ["yours", "Your analysis"]].map(([k, l]) => `<button class="px-3.5 py-1.5 rounded-lg text-label-md ${tab === k ? "bg-surface-card text-on-surface shadow-sm" : "text-on-surface-variant"}" data-t="${k}">${l}</button>`).join("")}</div>
    <div id="an-body"></div><section class="mt-10" id="xc3"></section><section class="mt-8" id="xc"></section><section class="mt-8" id="xa"></section>`;
  typeset(main);
  $$("[data-t]", main).forEach((b) => (b.onclick = () => { tab = b.dataset.t; render(main); }));
  await load(main);
  renderChecks(main);
  if (off) off();
  off = onState((st, changed) => { if (!changed) poll(main); });
}

let last = null;
async function poll(main) {
  if (!last || !last.running) return;
  const r = await api.get("/api/analysis");
  if (!r.running || r.running.progress !== last.running?.progress || r.status !== last.status) load(main);
}

async function load(main) {
  const r = await api.get("/api/analysis");
  const wasRunning = last && last.running;
  last = r;
  bar($("#an-bar", main), r, main);
  if (!r.running) renderSuggestion($("#an-sug", main), main);
  const body = $("#an-body", main);
  if (tab === "yours") { if (!wasRunning || !r.running) renderFindings(body); return; }
  if (tab === "explore") { if (!$("#ex-form", body)) renderExplore(body); return; }
  renderResults(body, r);
}

// When part of a range has no equilibrium, offer narrower ranges that keep every fold, Hopf point and limit cycle.
async function renderSuggestion(box, main) {
  if (!box) return;
  let r;
  try { r = await api.get("/api/range_suggestion"); } catch { box.innerHTML = ""; return; }
  const sug = r.suggestion;
  if (!sug) { box.innerHTML = ""; return; }
  const names = ctx.state.system.names || {};
  const rows = Object.entries(sug.ranges).map(([p, nr]) => {
    const cur = r.current[p] || [];
    return `<div class="flex flex-col gap-1">
      <div class="text-body-md flex flex-wrap items-center gap-2"><span class="text-on-surface-variant" data-tex="${esc(texRange(names, p, cur))}"></span>
        ${icon("arrow_forward", "text-[16px]")} <b data-tex="${esc(texRange(names, p, nr))}"></b></div>
      <div class="text-body-sm text-on-surface-variant">No equilibrium for ${(sug.empty[p] || []).map((g) => `<span data-tex="${esc(texRange(names, p, g))}"></span>`).join(" and ")}
        (${sug.share[p]}% of the range). Everything found lies in <span data-tex="${esc(texRange(names, p, sug.found[p]))}"></span>.</div></div>`;
  }).join("");
  box.innerHTML = `<div class="card p-5 mb-6 flex flex-col gap-3 border-l-4 border-l-primary">
    <div class="flex items-center gap-2 text-headline-sm">${icon("tune", "text-[20px] text-primary")} Suggested parameter ranges</div>
    <div class="text-body-sm text-on-surface-variant">Part of the current range has no equilibrium, so nothing can happen there. The suggested range keeps every limit point (fold), Hopf point, limit cycle and codimension-2 point that was found, with a small margin.</div>
    ${rows}
    <div class="flex gap-2"><button class="btn-primary" id="sug-use">${icon("check", "text-[18px]")} Use these ranges</button>
      <button class="btn-secondary" id="sug-hide">Keep the current ranges</button></div></div>`;
  typeset(box);
  $("#sug-hide", box).onclick = () => { box.innerHTML = ""; };
  $("#sug-use", box).onclick = async () => {
    try {
      const ranges = { ...r.current, ...sug.ranges };
      await api.post("/api/system/update", { param_ranges: ranges });
      toast("Ranges updated. Press Analyse again to recompute with them.", "ok");
      await refresh(true);
      load(main);
    } catch (e) { toast(e.message, "error"); }
  };
}

const STEP_CLS = { done: "bg-status-sage", running: "bg-primary animate-pulse", failed: "bg-status-coral", waiting: "bg-surface-container-highest",
  missing: "bg-surface-container-highest", skip: "bg-surface-container-high opacity-50" };

function bar(box, r, main) {
  const s = ctx.state.system;
  const ranged = Object.keys(s.param_ranges || {});
  const state = r.running ? "running" : r.status;
  const text = r.running ? `Running · ${r.running.step || ""}` : { none: "Not run yet", current: `Done${r.saved ? ` · saved ${String(r.saved).slice(11, 16)}` : ""}`, outdated: "Out of date: the system changed since" }[r.status];
  const steps = r.steps || [];
  box.innerHTML = `<div class="card p-5 flex flex-col gap-4">
    <div class="flex flex-wrap items-center gap-4">
      <button class="btn-primary" id="an-run" ${r.running || !ranged.length ? "disabled" : ""}>${icon("play_arrow", "text-[18px]")} ${r.status === "none" ? "Analyse everything" : "Analyse again"} <span class="opacity-80 font-normal">(1–5 min)</span></button>
      <div class="flex items-center gap-2 text-body-sm">${statusDot(state)}<span>${esc(text)}</span></div>
      ${!ranged.length ? `<span class="hint">Give a parameter a range on the System page first.</span>` : ""}</div>
    ${r.status !== "none" ? `<div><button class="btn-secondary !py-1.5" id="an-zip">${icon("folder_zip", "text-[16px]")} Download all results (zip)</button></div>` : ""}
    <div class="grid gap-2" style="grid-template-columns:repeat(${steps.length || 7},minmax(0,1fr))">
      ${steps.map((st, i) => `<div class="flex flex-col gap-1.5 min-w-0" title="${esc(st.label)}: ${esc(st.state)}">
        <div class="h-1.5 rounded-full ${STEP_CLS[st.state] || STEP_CLS.waiting}"></div>
        <span class="text-label-sm truncate ${st.state === "skip" ? "text-on-surface-variant/50 line-through" : st.state === "running" ? "text-primary" : "text-on-surface-variant"}">${i + 1}. ${esc(st.label)}</span></div>`).join("")}</div></div>
    ${r.status === "outdated" && !r.running ? `<div class="mt-3">${warnRow("These results belong to an earlier version of the system. Press Analyse again to update them.")}</div>` : ""}`;
  const run = $("#an-run", box), zip = $("#an-zip", box);
  if (run) run.onclick = async () => { try { await api.post("/api/analysis/run"); toast("Analysis started", "ok"); await refresh(false); load(main); } catch (e) { toast(e.message, "error"); } };
  if (zip) zip.onclick = () => downloadUrl("/api/analysis/download");
  clearTimeout(timer);
  if (r.running) timer = setTimeout(() => load(main), 3000);
}

function card(id, title, sub, body, menu = true) {
  return `<div class="plot-card rounded-xl border border-border-subtle p-5 flex flex-col gap-3">
    <div class="flex items-start justify-between gap-3"><div class="flex flex-col gap-0.5"><span class="text-headline-sm">${title}</span>
      ${sub ? `<span class="text-body-sm text-on-surface-variant">${sub}</span>` : ""}</div>${menu ? menuButton(id) : ""}</div>${body}</div>`;
}

const DOT = (kind, stable) => {
  const c = stable ? "bg-status-sage" : /saddle/.test(kind) ? "bg-status-coral" : "bg-status-amber";
  return `<span class="inline-flex items-center gap-2"><span class="w-2 h-2 rounded-full ${c}"></span>${esc(kind)}</span>`;
};

function eigTex(eig) {
  return eig.map(([a, b]) => (Math.abs(b) < 1e-9 ? texNum(a, 4) : `${texNum(a, 4)} ${b < 0 ? "-" : "+"} ${texNum(Math.abs(b), 4)}\\,i`)).join(",\\quad ");
}

function renderResults(body, r) {
  const s = ctx.state.system, names = r.names;
  if (r.status === "none" && !r.running) {
    body.innerHTML = emptyState("insights", "No analysis yet", "Analyse everything computes the exact conditions, the bifurcation diagram of every varied parameter, limit cycles, the two-parameter diagram and basins of attraction, and saves them with the project.");
    return;
  }
  if (!r.figures) { body.innerHTML = `<p class="hint">Results appear here as each step finishes.</p>`; return; }
  const f = r.figures;
  const vals = Object.keys(s.params).map((p) => texEq(names, p, s.params[p])).join(",\\ ");
  const parts = [];
  if ((r.critical || []).length) parts.push(card("crit", "Critical parameter values", "Codimension-1 and codimension-2 thresholds, from the exact analysis where possible",
    `<div class="overflow-x-auto"><table class="tbl"><thead><tr><th>Parameter</th><th>Value</th><th>Bifurcation</th><th>Condition</th><th>Source</th></tr></thead><tbody>
    ${r.critical.map((c) => `<tr><td data-tex="${esc(N(names, c.param))}"></td><td data-tex="${esc(texNum(c.value, 4))}"></td><td>${esc(c.kind)}</td>
      <td class="text-body-sm text-on-surface-variant max-w-[320px]">${c.tex ? `<span data-tex="${esc(c.tex)}"></span>` : esc(c.condition)}</td><td>${badge(c.source)}</td></tr>`).join("")}</tbody></table></div>`));
  if ((r.equilibria || []).length) parts.push(card("eqs", "Equilibria at the current values", `Evaluated at <span data-tex="${esc(vals)}"></span>`,
    `<div class="overflow-x-auto"><table class="tbl"><thead><tr><th>State values <span data-tex="${esc(`(${s.states.map((k) => N(names, k) + "^*").join(",\\,")})`)}"></span></th><th>Type</th><th>Eigenvalues</th></tr></thead><tbody>
    ${r.equilibria.map((e) => `<tr><td class="font-mono">(${e.x.map((v) => num(v)).join(", ")})</td><td>${DOT(e.kind, e.stable)}</td><td data-tex="${esc(eigTex(e.eig))}"></td></tr>`).join("")}</tbody></table></div>`));
  for (const p of Object.keys(f.one_param || {})) {
    const d = f.one_param[p];
    parts.push(card(`d-${p}`, `One-parameter bifurcation diagram (<span data-tex="${esc(N(names, p))}"></span>)`,
      `Solid: stable equilibria · dashed: unstable · rings: limit-cycle max/min${s.n > 1 ? ` · state shown <select class="field !w-auto !py-0.5 !px-2 inline-block" data-coord="${esc(p)}">${s.states.map((k, i) => `<option value="${i}">${esc(s.plain[k])}</option>`).join("")}</select>` : ""}`,
      `<div id="d-${p}" style="height:440px"></div>
      ${d.special.length ? `<div class="overflow-x-auto"><table class="tbl"><thead><tr><th>Point</th><th>Parameter</th><th>State</th><th>Detail</th></tr></thead><tbody>${d.special.map((sp) => `<tr><td>${esc(sp.kind)}</td><td data-tex="${esc(texEq(names, p, sp.p))}"></td><td class="font-mono">(${sp.x.map((v) => num(v)).join(", ")})</td><td class="text-body-sm">${sp.type ? esc(sp.type) : ""}${sp.l1 != null ? ` <span data-tex="${esc(`\\ell_1 = ${texNum(sp.l1, 3)}`)}"></span>` : ""}</td></tr>`).join("")}</tbody></table></div>` : ""}`));
  }
  if (f.two_param) parts.push(card("two", `Two-parameter diagram (<span data-tex="${esc(`${N(names, f.two_param.p1)},\\ ${N(names, f.two_param.p2)}`)}"></span>)`,
    "Fold, Hopf and fold-of-cycles curves with the codimension-2 points", `<div id="two" style="height:440px"></div>`));
  if (f.basins) {
    const b = f.basins;
    const fr = b.fractions || {};
    const keys = Object.keys(fr);
    const rows = b.attractors.map((a, i) => ({ label: `A${i + 1} · ${a.kind === "cycle" ? "limit cycle" : "stable " + (a.kind || "equilibrium")}`, at: `(${a.x.map((v) => num(v, 3)).join(", ")})`, share: fr[keys[i]] ?? fr[String(i)] ?? 0, color: regionColor(i, 0.75) }));
    const other = fr["other (e.g. cycle)"], esc_ = fr["escaped"];
    if (other > 0.001) rows.push({ label: `A${rows.length + 1} · limit cycle or other`, at: "", share: other, color: "#bfe3dc" });
    if (esc_ > 0.001) rows.push({ label: `Divergent`, at: "→ ∞", share: esc_, color: "#f1ddd2" });
    parts.push(card("bas", "Basins of attraction", `Phase-plane partition at <span data-tex="${esc(vals)}"></span>`,
      `<div class="grid grid-cols-1 xl:grid-cols-[1fr_260px] gap-4 items-start"><div id="bas" style="height:400px"></div>
        <div class="flex flex-col gap-2"><span class="label">Attractors and area share</span>
          ${rows.map((x) => `<div class="rounded-lg bg-surface-container-low px-3 py-2.5 flex items-center gap-3"><span class="w-3 h-3 rounded-full shrink-0" style="background:${x.color}"></span>
            <div class="flex-1 min-w-0"><div class="text-body-sm">${esc(x.label)}</div><div class="font-mono text-[11px] text-on-surface-variant">${esc(x.at)}</div></div>
            <span class="font-mono text-mono-data">${(100 * x.share).toFixed(1)}%</span></div>`).join("")}</div></div>`));
  }
  const errs = Object.entries(r.errors || {});
  body.innerHTML = `<div class="flex flex-col gap-5">${errs.map(([k, v]) => errorRow(`${k}: ${v}`)).join("")}${parts.join("")}</div>`;
  typeset(body);
  const sdl = (id, rowsFn) => (div) => plotDownloads(div, `${s.name}_${id}`, rowsFn).then((it) => bindMenu(body, id, it));
  const table = (id, rows) => [{ group: "Table" }, { label: "CSV", run: () => import("../util.js").then((u) => u.downloadBlob(new Blob([u.csv(rows())], { type: "text/csv" }), `${s.name}_${id}.csv`)) }];
  if ($("[data-menu=crit]", body)) bindMenu(body, "crit", table("critical", () => r.critical.map((c) => ({ parameter: c.param, value: c.value, bifurcation: c.kind, condition: c.condition, source: c.source }))));
  if ($("[data-menu=eqs]", body)) bindMenu(body, "eqs", table("equilibria", () => r.equilibria.map((e) => ({ ...Object.fromEntries(s.states.map((k, j) => [k, e.x[j]])), type: e.kind, stable: e.stable, eigenvalues: e.eig.map(([a, b]) => `${a}${b >= 0 ? "+" : ""}${b}i`).join(" ") }))));
  for (const p of Object.keys(f.one_param || {})) {
    const div = $(`#d-${p}`, body);
    diagramPlot(div, f.one_param[p], s, 0);
    const sel = $(`[data-coord="${p}"]`, body);
    if (sel) sel.onchange = (e) => diagramPlot(div, f.one_param[p], s, +e.target.value);
    sdl(`d-${p}`, () => f.one_param[p].branches.flatMap((b, bi) => b.p.map((v, i) => ({ branch: bi, [p]: v, ...Object.fromEntries(s.states.map((k, j) => [k, b.x[i][j]])), stable: b.stable[i] }))))(div);
  }
  if (f.two_param) { const div = $("#two", body); twoParamPlot(div, f.two_param, s); sdl("two")(div); }
  if (f.basins) { const div = $("#bas", body); basinsPlot(div, f.basins, s); sdl("bas")(div); }
}

// ------------------------------------------------------------------ explore (manual)
let ex = { what: "diagram" }, exShown = null;
const EX_WHAT = [["diagram", "One-parameter diagram"], ["cycles", "Limit-cycle scan"], ["basins", "Basin map"]];

function renderExplore(body) {
  const s = ctx.state.system, names = s.names || {};
  const params = Object.keys(s.params);
  if ((ex.what === "cycles" && s.n !== 2) || (ex.what === "basins" && s.n > 3)) ex.what = "diagram";
  const what = ex.what;
  const p = ex.param && params.includes(ex.param) ? ex.param : (Object.keys(s.param_ranges || {})[0] || params[0]);
  const rg = (s.param_ranges || {})[p] || [s.params[p] - 1, s.params[p] + 1];
  const region = s.region || {};
  const axes = ex.axes || s.states.slice(0, 2);
  const fld = (id, label, value, tip = "", attrs = "") => `<label class="flex flex-col gap-1"><span class="label">${label} ${tip ? info(tip) : ""}</span>
    <input class="field" id="${id}" value="${esc(value ?? "")}" ${attrs}></label>`;
  const pfield = (q) => `<label class="flex flex-col gap-1"><span class="label" data-tex="${esc(N(names, q))}"></span>
    <input class="field" type="number" step="any" data-xp="${esc(q)}" value="${esc(s.params[q])}"></label>`;
  const seg = (on) => `px-3 py-1.5 rounded-md text-label-md ${on ? "bg-surface-card shadow-sm text-on-surface" : "text-on-surface-variant"}`;
  let form = "";
  if (what === "diagram" || what === "cycles") {
    form = `<div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
      <label class="flex flex-col gap-1"><span class="label">Vary</span><select class="field" id="ex-p">${params.map((q) => `<option value="${esc(q)}" ${q === p ? "selected" : ""}>${esc(s.plain?.[q] || q)}</option>`).join("")}</select></label>
      ${fld("ex-lo", "From", rg[0], "", 'type="number" step="any"')}${fld("ex-hi", "To", rg[1], "", 'type="number" step="any"')}
      ${what === "diagram"
        ? fld("ex-starts", "Starting guesses", 120, "How many starting points are used to find equilibria at each seed value. More finds isolated branches more reliably.", 'type="number" min="10" max="2000"')
          + fld("ex-ds", "Largest step (blank = automatic)", "", "Largest continuation step in the parameter. Smaller gives finer curves near sharp turns.", 'type="number" step="any"')
          + (s.n === 2 ? `<label class="flex items-center gap-2 text-body-sm mt-5"><input type="checkbox" id="ex-cyc" checked> Limit cycles too</label>`
            + fld("ex-ncyc", "Cycle values", 15, "At how many parameter values the limit cycles are searched.", 'type="number" min="3" max="200"') : "")
        : fld("ex-ncyc", "Parameter values", 30, "At how many parameter values the limit cycles are searched.", 'type="number" min="3" max="300"')
          + fld("ex-grid", "Radii tried", 60, "Points along the section ray tested for a cycle crossing; more finds small or close-together cycles.", 'type="number" min="20" max="400"')}
    </div>
    <div class="label mt-2">Other parameters held at</div>
    <div class="grid grid-cols-2 lg:grid-cols-6 gap-3">${params.filter((q) => q !== p).map(pfield).join("") || `<span class="hint">none</span>`}</div>`;
  } else {
    const axSel = (i) => `<select class="field" data-ax="${i}">${s.states.map((k) => `<option value="${esc(k)}" ${axes[i] === k ? "selected" : ""}>${esc(s.plain?.[k] || k)}</option>`).join("")}</select>`;
    form = `<div class="label">Parameter values</div><div class="grid grid-cols-2 lg:grid-cols-6 gap-3">${params.map(pfield).join("")}</div>
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-2">
      ${s.n === 3 ? `<label class="flex flex-col gap-1"><span class="label">Horizontal axis</span>${axSel(0)}</label><label class="flex flex-col gap-1"><span class="label">Vertical axis</span>${axSel(1)}</label>` : ""}
      ${axes.slice(0, Math.min(2, s.n)).map((k) => { const r = region[k] || [-3, 3]; return fld(`ex-lo-${k}`, `<span data-tex="${esc(N(names, k))}"></span> from`, r[0], "", 'type="number" step="any"') + fld(`ex-hi-${k}`, "to", r[1], "", 'type="number" step="any"'); }).join("")}
      ${fld("ex-res", "Resolution", 120, "Grid points per side. 120 takes about a minute; 250 gives sharper boundaries but takes about 4× longer.", 'type="number" min="20" max="400"')}
      ${fld("ex-t", "Time to settle", 40, "How long each start is integrated before it is classified by where it ends.", 'type="number" step="any" min="1"')}</div>`;
  }
  body.innerHTML = `<div class="flex flex-col gap-5"><div class="card p-5 flex flex-col gap-3" id="ex-form">
      <div class="flex flex-wrap items-center gap-3"><span class="text-title-md">Run one computation with your own settings</span>
        <div class="flex p-0.5 rounded-lg bg-surface-container-low ml-auto">${EX_WHAT.filter(([k]) => !(k === "cycles" && s.n !== 2) && !(k === "basins" && s.n > 3))
          .map(([k, l]) => `<button class="${seg(k === what)}" data-ex="${k}">${l}</button>`).join("")}</div></div>
      <p class="text-body-sm text-on-surface-variant">${what === "diagram" ? "Equilibrium branches and their bifurcation points over any range, e.g. to zoom into a region or look past the saved range."
        : what === "cycles" ? "Searches for limit cycles at evenly spaced parameter values and draws their size and period: useful near a fold of cycles or where a cycle disappears."
        : "Which attractor each starting point goes to, at any parameter values and window."} The result is kept here and is not added to the saved analysis.</p>
      ${form}
      <div><button class="btn-primary" id="ex-go">${icon("play_arrow", "text-[18px]")} Run</button></div></div>
    <div id="ex-jobs" class="flex flex-col gap-2"></div><div id="ex-out"></div></div>`;
  typeset(body);
  $$("[data-ex]", body).forEach((b) => (b.onclick = () => { ex.what = b.dataset.ex; renderExplore(body); }));
  const ps = $("#ex-p", body);
  if (ps) ps.onchange = () => { ex.param = ps.value; renderExplore(body); };
  $$("[data-ax]", body).forEach((sel) => (sel.onchange = () => { const a = [...axes]; a[+sel.dataset.ax] = sel.value; if (a[0] !== a[1]) ex.axes = a; renderExplore(body); }));
  $("#ex-go", body).onclick = async () => {
    const v = (id) => $(`#${id}`, body)?.value;
    const req = { what, params: Object.fromEntries($$("[data-xp]", body).map((i) => [i.dataset.xp, +i.value])) };
    if (what !== "basins") {
      Object.assign(req, { param: p, range: [+v("ex-lo"), +v("ex-hi")], cycle_values: +v("ex-ncyc") || undefined });
      if (what === "diagram") Object.assign(req, { n_starts: +v("ex-starts"), ds_max: v("ex-ds") ? +v("ex-ds") : null, cycles: !!$("#ex-cyc", body)?.checked });
      else req.n_grid = +v("ex-grid");
    } else {
      const ax = axes.slice(0, Math.min(2, s.n));
      Object.assign(req, { axes: ax, ranges: Object.fromEntries(ax.map((k) => [k, [+v(`ex-lo-${k}`), +v(`ex-hi-${k}`)]])), resolution: +v("ex-res"), t_end: +v("ex-t") });
    }
    try { await api.post("/api/analysis/explore", req); toast("Started", "ok"); exShown = null; loadExplore(body); refresh(false); } catch (e) { toast(e.message, "error"); }
  };
  loadExplore(body);
}

const exTitle = (e, s) => {
  const st = e.settings || {};
  if (e.what === "basins") return `Basin map at ${Object.entries(e.params).map(([k, v]) => `${s.plain?.[k] || k} = ${num(v)}`).join(", ")}`;
  return `${e.what === "cycles" ? "Limit cycles" : "Diagram"} in ${s.plain?.[st.param] || st.param} from ${num(st.range[0])} to ${num(st.range[1])}`;
};

async function loadExplore(body) {
  clearTimeout(exTimer);
  if (!body.isConnected || tab !== "explore") return;
  const jobs = await api.get("/api/analysis/explore");
  const s = ctx.state.system;
  const running = jobs.filter((j) => ["running", "starting"].includes(j.state));
  const list = $("#ex-jobs", body);
  if (!list) return;
  const done = jobs.filter((j) => j.explore || j.state === "failed");
  if (!exShown && done.find((j) => j.explore)) exShown = done.find((j) => j.explore).id;
  list.innerHTML = running.map((j) => jobRow(j)).join("") + (done.length ? `<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>Runs</th><th>Started</th><th></th></tr></thead><tbody>
    ${done.map((j) => `<tr><td>${j.explore ? esc(exTitle(j.explore, s)) : `<span class="text-status-coral">Failed</span> <span class="hint">${esc(j.error || "")}</span>`}</td>
      <td class="font-mono text-on-surface-variant">${esc(String(j.started || "").slice(5, 16).replace("T", " "))}</td>
      <td>${j.explore ? (exShown === j.id ? `<span class="hint">shown below</span>` : `<button class="btn-ghost !py-1" data-show="${esc(j.id)}">Show</button>`) : ""}</td></tr>`).join("")}</tbody></table></div>` : "");
  bindJobRows(list);
  $$("[data-show]", list).forEach((b) => (b.onclick = () => { exShown = b.dataset.show; loadExplore(body); }));
  const job = jobs.find((j) => j.id === exShown && j.explore);
  const out = $("#ex-out", body);
  if (job && out.dataset.job !== job.id) { out.dataset.job = job.id; drawExplore(out, job.explore, s); }
  if (running.length) exTimer = setTimeout(() => loadExplore(body), 2500);
}

function drawExplore(out, e, s) {
  const f = e.figure;
  const name = `${s.name}_explore_${e.what}`;
  const coordSel = s.n > 1 && e.what !== "basins" ? ` · state shown <select class="field !w-auto !py-0.5 !px-2 inline-block" id="ex-coord">${s.states.map((k, i) => `<option value="${i}">${esc(s.plain[k])}</option>`).join("")}</select>` : "";
  out.innerHTML = card("ex-fig", esc(exTitle(e, s)), (e.what === "basins" ? "Colours: which attractor each start ends on" : "Solid: stable · dashed: unstable · amber: limit-cycle max/min") + coordSel,
    `<div id="ex-plot" style="height:440px"></div>
    ${e.what === "cycles" ? (f.cycles.length ? `<div id="ex-period" style="height:260px"></div>` : `<p class="hint">No limit cycles were found in this range.</p>`) : ""}
    ${e.what === "diagram" && f.special.length ? `<div class="overflow-x-auto"><table class="tbl"><thead><tr><th>Point</th><th>Parameter</th><th>State</th><th>Detail</th></tr></thead><tbody>${f.special.map((sp) => `<tr><td>${esc(sp.kind)}</td><td data-tex="${esc(texEq(s.names, f.param, sp.p))}"></td><td class="font-mono">(${sp.x.map((v) => num(v)).join(", ")})</td><td class="text-body-sm">${sp.type ? esc(sp.type) : ""}${sp.l1 != null ? ` <span data-tex="${esc(`\\ell_1 = ${texNum(sp.l1, 3)}`)}"></span>` : ""}</td></tr>`).join("")}</tbody></table></div>` : ""}`);
  typeset(out);
  const div = $("#ex-plot", out);
  const rows = () => e.what === "basins"
    ? f.labels.flatMap((row, j) => row.map((v, i) => ({ [f.axes[0]]: f.x[i], ...(f.labels.length > 1 ? { [f.axes[1]]: f.y[j] } : {}), basin: v })))
    : [...f.branches.flatMap((b, bi) => b.p.map((v, i) => ({ curve: `branch ${bi}`, [f.param]: v, ...Object.fromEntries(s.states.map((k, j) => [k, b.x[i][j]])), stable: b.stable[i], period: "" }))),
      ...f.cycles.flatMap((c) => ["max", "min"].map((m) => ({ curve: `cycle ${m}`, [f.param]: c.p, ...Object.fromEntries(s.states.map((k, j) => [k, c[`x${m}`][j]])), stable: c.stable, period: c.period })))];
  if (e.what === "basins") basinsPlot(div, f, s);
  else {
    diagramPlot(div, f, s, 0);
    const cs = $("#ex-coord", out);
    if (cs) cs.onchange = () => diagramPlot(div, f, s, +cs.value);
  }
  const pd = $("#ex-period", out);
  if (pd) {
    const tr = [true, false].map((st) => { const c = f.cycles.filter((x) => x.stable === st); return { type: "scatter", mode: "markers+lines", x: c.map((x) => x.p), y: c.map((x) => x.period),
      name: `${st ? "stable" : "unstable"} cycle`, line: { color: "#B45309", dash: st ? "solid" : "dash", width: 1.6 }, marker: { size: 5, color: st ? "#B45309" : "#fff", line: { color: "#B45309", width: 1 } } }; }).filter((t) => t.x.length);
    // a nearly constant period (e.g. 2π for a rotation) would otherwise show only round-off noise
    const T = f.cycles.map((c) => c.period).filter((v) => v != null);
    const lo = Math.min(...T), hi = Math.max(...T), mid = (lo + hi) / 2;
    const yr = hi - lo < 0.01 * Math.abs(mid) ? { range: [mid * 0.95, mid * 1.05] } : {};
    Plotly.react(pd, tr, baseLayout({ xaxis: { ...baseLayout().xaxis, title: { text: s.plain[f.param] || f.param } }, yaxis: { ...baseLayout().yaxis, ...yr, title: { text: "period" } } }), plotConfig);
  }
  plotDownloads(div, name, rows).then((it) => bindMenu(out, "ex-fig", it));
}

// ------------------------------------------------------------------ your analysis
const KINDS = ["bifurcation", "equilibrium", "stability", "cycle", "conserved", "note"];
const BIF = ["fold", "hopf", "pitchfork", "transcritical", "bt", "bautin", "cusp"];
function claimTex(f, names) {
  const parts = [];
  const d = f.detail || {};
  if (f.kind === "bifurcation") parts.push(`\\text{${({ fold: "fold", hopf: "Hopf", pitchfork: "pitchfork", transcritical: "transcritical", bt: "Bogdanov–Takens", bautin: "Bautin", cusp: "cusp" })[d.type] || "bifurcation"}${d.criticality ? ` (${d.criticality}critical)` : ""}}`);
  if (f.kind === "stability") parts.push(`\\text{${d.stability || ""}}`);
  if (f.kind === "cycle") parts.push(`\\text{limit cycle${d.period ? "" : ""}}`);
  if (f.kind === "conserved" && d.expression) parts.push(`H = ${d.expression.replace(/\*\*/g, "^").replace(/\*/g, "\\,")}`);
  if (f.state) parts.push(`(${Object.entries(f.state).map(([k, v]) => texEq(names, k, v)).join(",\\ ")})`);
  if (Object.keys(f.params || {}).length) parts.push(Object.entries(f.params).map(([k, v]) => texEq(names, k, v)).join(",\\ "));
  if (d.period) parts.push(`T \\approx ${texNum(d.period)}`);
  return parts.join(",\\quad ");
}
function checkChip(c) {
  const st = (c || {}).status;
  const cls = st === "agrees" ? "badge-exact" : st === "disagrees" ? "badge bg-status-coral/15 text-status-coral" : "badge-grey";
  const label = st === "agrees" ? "agrees" : st === "disagrees" ? "disagrees" : "cannot check";
  return `<span class="${cls}" title="${esc((c || {}).detail || "")}">${label}</span>`;
}

async function renderFindings(body) {
  const { items, names } = await api.get("/api/findings");
  const s = ctx.state.system;
  body.innerHTML = `<div class="flex flex-col gap-4">
    <div class="card p-5 flex flex-col gap-3">
      <div class="text-title-md">Add what you know about the system</div>
      <p class="text-body-sm text-on-surface-variant">Write it in words, e.g. <i>subcritical Hopf at mu = 2 when nu = 1</i>, <i>stable equilibrium at x = 0, y = 0 for a = -1</i>,
        <i>limit cycle through x = 2, y = 0 at mu = 0.5</i>, <i>conserved: x^2 + y^2</i>. NLD-Lab reads it, checks it against its own analysis, and can use it in training and in testing.
        You can also tell the assistant.</p>
      <div class="flex gap-2"><input id="f-text" class="field flex-1 !font-sans !text-body-sm" placeholder="What you found or know…">
        <button class="btn-primary" id="f-add">${icon("add", "text-[16px]")} Add a finding</button></div>
      <details class="text-body-sm"><summary class="cursor-pointer text-primary">Or fill in a form</summary>
        <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-3">
          <label class="flex flex-col gap-1"><span class="label">Kind</span><select id="ff-kind" class="field">${KINDS.map((k) => `<option>${k}</option>`).join("")}</select></label>
          <label class="flex flex-col gap-1"><span class="label">Type (bifurcation)</span><select id="ff-type" class="field">${BIF.map((k) => `<option>${k}</option>`).join("")}</select></label>
          <label class="flex flex-col gap-1"><span class="label">Criticality (Hopf)</span><select id="ff-crit" class="field"><option value="">–</option><option value="sub">subcritical</option><option value="super">supercritical</option></select></label>
          <label class="flex flex-col gap-1"><span class="label">Stability</span><select id="ff-stab" class="field"><option value="">–</option><option>stable</option><option>unstable</option><option>saddle</option></select></label>
          ${Object.keys(s.params).map((p) => `<label class="flex flex-col gap-1"><span class="label" data-tex="${esc(N(names, p))}"></span><input class="field" type="number" step="any" data-fp="${esc(p)}" placeholder="(any)"></label>`).join("")}
          ${s.states.map((k) => `<label class="flex flex-col gap-1"><span class="label" data-tex="${esc(N(names, k))}"></span><input class="field" type="number" step="any" data-fs="${esc(k)}" placeholder="(state)"></label>`).join("")}
          <label class="flex flex-col gap-1"><span class="label">Period (cycle)</span><input class="field" type="number" step="any" id="ff-period"></label>
          <label class="flex flex-col gap-1 col-span-2"><span class="label">Conserved expression</span><input class="field" id="ff-expr" placeholder="x^2 + y^2"></label>
          <label class="flex flex-col gap-1 col-span-2"><span class="label">Source (optional)</span><input class="field !font-sans" id="ff-src" placeholder="paper, notes…"></label>
        </div><button class="btn-secondary mt-3" id="ff-add">Add from the form</button></details>
    </div>
    ${items.length ? `<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>What you know</th><th>Read as</th><th>Kind</th><th>Checked by NLD-Lab</th><th>Training</th><th>Testing</th><th></th></tr></thead><tbody>
      ${items.map((f) => `<tr data-id="${esc(f.id)}"><td class="max-w-[260px]">${esc(f.text || "")}${f.source ? `<div class="hint">${esc(f.source)}</div>` : ""}</td>
        <td data-tex="${esc(claimTex(f, names))}"></td><td>${esc(f.kind)}</td>
        <td class="max-w-[300px]"><div class="flex flex-col items-start gap-1">${checkChip(f.check)}<span class="text-label-sm text-on-surface-variant">${esc((f.check || {}).detail || "")}</span></div></td>
        <td><input type="checkbox" data-use="use_train" ${f.use_train ? "checked" : ""}></td><td><input type="checkbox" data-use="use_test" ${f.use_test ? "checked" : ""}></td>
        <td><button class="btn-ghost !px-2" data-del title="Delete">${icon("delete", "text-[18px]")}</button></td></tr>`).join("")}</tbody></table></div>
      <div class="flex items-start gap-3"><button class="btn-secondary whitespace-nowrap shrink-0" id="f-recheck">${icon("refresh", "text-[16px]")} Check all again</button>
        <span class="hint">A finding that disagrees is never deleted; you decide whether to keep it, edit it, or trust the engine. Disagreeing findings are left out of training.</span></div>`
      : emptyState("lightbulb", "No findings yet", "Add an equilibrium, a bifurcation point, a limit cycle or a conserved quantity you know. They become extra targets in training and extra checks on the scorecard.")}</div>`;
  typeset(body);
  const add = async (payload) => { try { const f = await api.post("/api/findings", payload); toast(`Added · ${f.check.status === "agrees" ? "agrees with NLD-Lab" : f.check.status === "disagrees" ? "disagrees with NLD-Lab" : "cannot be checked automatically"}`, f.check.status === "disagrees" ? "error" : "ok"); renderFindings(body); } catch (e) { toast(e.message, "error"); } };
  $("#f-add", body).onclick = () => { const t = $("#f-text", body).value.trim(); if (t) add({ text: t }); };
  $("#f-text", body).onkeydown = (e) => { if (e.key === "Enter") $("#f-add", body).click(); };
  $("#ff-add", body).onclick = () => {
    const params = {}, state = {};
    $$("[data-fp]", body).forEach((i) => i.value !== "" && (params[i.dataset.fp] = +i.value));
    $$("[data-fs]", body).forEach((i) => i.value !== "" && (state[i.dataset.fs] = +i.value));
    const kind = $("#ff-kind", body).value;
    const detail = { type: $("#ff-type", body).value, criticality: $("#ff-crit", body).value || undefined, stability: $("#ff-stab", body).value || undefined,
      period: $("#ff-period", body).value ? +$("#ff-period", body).value : undefined, expression: $("#ff-expr", body).value || undefined };
    add({ finding: { kind, params, state: Object.keys(state).length ? state : null, detail, source: $("#ff-src", body).value, text: `${kind}${kind === "bifurcation" ? " (" + detail.type + ")" : ""}` } });
  };
  $$("tr[data-id]", body).forEach((tr) => {
    $$("[data-use]", tr).forEach((cb) => (cb.onchange = () => api.patch(`/api/findings/${tr.dataset.id}`, { [cb.dataset.use]: cb.checked })));
    $("[data-del]", tr).onclick = async () => { if (confirm("Delete this finding?")) { await api.del(`/api/findings/${tr.dataset.id}`); renderFindings(body); } };
  });
  const rc = $("#f-recheck", body);
  if (rc) rc.onclick = async () => { await api.post("/api/findings/recheck"); renderFindings(body); };
}

// ------------------------------------------------------------------ independent checks: BifurcationKit.jl and AUTO-07p
const TOOLS = {
  bk: { api: "/api/crosscheck", name: "BifurcationKit", title: "Cross-check: BifurcationKit.jl", ver: (res) => res.bifurcationkit,
    desc: "An independent, established continuation package (Julia) computes the same bifurcations; any disagreement with NLD-Lab's own engine is listed.",
    install: `Not installed yet. Close NLD-Lab, double-click <span class="font-mono">scripts\\install_bifurcationkit.bat</span> once (it downloads Julia and BifurcationKit, about 1 GB, 10–20 minutes), then start NLD-Lab again.`,
    first: "The first run downloads Julia and BifurcationKit and can take 10–20 minutes; later runs take about a minute." },
  auto: { api: "/api/autocheck", name: "AUTO-07p", title: "Reference: AUTO-07p (the ground truth)", ver: (res) => res.auto,
    desc: "The classic Fortran continuation code (Doedel et al.), the reference used in most bifurcation papers, and NLD-Lab's ground truth. It runs by itself after every Analyse; this panel lists where NLD-Lab's own engine differs from it.",
    install: `Not installed yet. Double-click <span class="font-mono">scripts\\install_auto07p.bat</span> once (it installs a Fortran compiler and builds AUTO-07p, about 300 MB, 5–10 minutes). No restart needed.`,
    first: "Usually a few seconds." },
};
const xcTimers = {};
async function renderChecks(main) {
  const [bk, au, tr] = await Promise.all([renderCross($("#xc", main), "bk"), renderCross($("#xa", main), "auto"),
    api.get("/api/truth").catch(() => ({}))]);
  if (tr && tr.truth) renderTruth($("#xc3", main), tr.truth);
  else renderThreeWay($("#xc3", main), bk, au);
}

// the ground truth: AUTO-07p's values, each checked against NLD-Lab's engine and BifurcationKit.jl
const TRUTH_BADGE = {
  agree: ["all tools agree", "sage"], auto: ["AUTO-07p stands · 1 tool differs", "sage"],
  confirmed: ["confirmed on recheck", "sage"], corrected: ["corrected on recheck", "amber"],
  found: ["found on recheck", "amber"], unresolved: ["unresolved · check by hand", "coral"],
  recheck: ["needs a recheck", "coral"],
};
function renderTruth(box, t) {
  if (!box) return;
  const pts = t.points || [];
  const val = (r) => r.kind.includes("(curve)") ? "curve" : r.value == null ? "–" : fmtP(r.value);
  const sub = (s) => (s ? `<div class="text-[11px] text-on-surface-variant font-sans">${esc(s)}</div>` : "");
  const tool = (z, on) => !on ? `<td class="hint">not run</td>` : !z ? `<td class="hint">–</td>`
    : `<td class="font-mono ${z.agree ? "text-status-sage" : "text-status-coral"}">${z.v == null ? `<span class="font-sans text-body-sm">${z.agree ? "agrees" : "not found"}</span>` : fmtP(z.v)}${sub(z.type)}</td>`;
  const badge = (r) => { const [l, c] = TRUTH_BADGE[r.status] || [r.status, "amber"];
    return `<span class="badge bg-status-${c}/15 text-status-${c}">${esc(l)}</span>${r.recheck && r.recheck.note ? `<div class="text-[11px] text-on-surface-variant mt-0.5">${esc(r.recheck.note)}</div>` : ""}`; };
  const n = (k) => pts.filter((r) => r.status === k).length;
  const hard = n("unresolved") + n("recheck");
  box.innerHTML = `<div class="flex items-center gap-3 mb-1"><span class="section-num">≡</span><h2 class="text-headline-sm">Ground truth: ${esc(t.tool)}</h2></div>
    <p class="text-body-sm text-on-surface-variant max-w-[720px] mb-3">Models are scored against these values. Each one is AUTO-07p's, checked against NLD-Lab's own engine${t.with_bk ? " and BifurcationKit.jl" : " (BifurcationKit.jl not run for this analysis)"}. When one tool differs, AUTO-07p's value stands; when two differ, AUTO-07p is run again around that point with finer settings.
      <b>${pts.length - hard} of ${pts.length}</b> settled${hard ? `, <span class="text-status-coral">${hard} to check by hand</span>` : ""}. ${esc(String(t.computed || ""))}</p>
    <div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>Varied</th><th>Point</th><th>Ground truth</th><th>NLD-Lab</th><th>BifurcationKit</th><th></th></tr></thead><tbody>
    ${pts.map((r) => `<tr><td>${esc(r.where)}</td><td>${esc(r.kind)}</td><td class="font-mono font-semibold">${val(r)}${sub(r.type)}</td>
      ${tool(r.tools.nldlab, true)}${tool(r.tools.bk, t.with_bk)}<td>${badge(r)}</td></tr>`).join("") || `<tr><td colspan="6" class="hint">No bifurcation points in the ranges.</td></tr>`}</tbody></table></div>`;
}

// one row per bifurcation point: NLD-Lab against both outside tools
function renderThreeWay(box, bk, au) {
  if (!box) return;
  const have = { bk: !!(bk && bk.result), auto: !!(au && au.result) };
  if (!have.bk && !have.auto) { box.innerHTML = ""; return; }
  const close = (a, b) => a != null && b != null && [].concat(a).every((v, i) => Math.abs(v - [].concat(b)[i]) <= 1e-3 * (1 + Math.abs(v)));
  const rows = [];
  for (const [tool, r] of [["bk", bk], ["auto", au]]) {
    if (!have[tool]) continue;
    for (const x of r.result.comparison.rows || []) {
      // a whole curve is one row (each tool's row shows its own sample point of it); points match by value
      let row = rows.find((y) => y.where === x.where && y.kind === x.kind && (x.kind.includes("(curve)") ||
        (x.ours != null ? close(y.ours, x.ours) : y.ours == null && Object.values(y.tools).some((z) => close(z.v, x.bk)))));
      if (!row) rows.push((row = { where: x.where, kind: x.kind, ours: x.ours, ours_type: x.ours_type, tools: {} }));
      row.tools[tool] = { v: x.bk, agree: x.agree, type: x.bk_type };
    }
  }
  const sub = (s) => (s ? `<div class="text-[11px] text-on-surface-variant font-sans">${esc(s)}</div>` : "");
  const cell = (z, on) => !on ? `<td class="hint">not run</td>` : !z || z.v == null ? `<td class="text-status-coral text-body-sm">not found</td>`
    : `<td class="font-mono ${z.agree ? "text-status-sage" : "text-status-coral"}">${fmtP(z.v)}${sub(z.type)}</td>`;
  const runs = ["bk", "auto"].filter((k) => have[k]);
  const okCount = (row) => runs.filter((k) => row.tools[k] && row.tools[k].agree).length;
  const verdict = (row) => {
    if (row.ours == null) return `<span class="badge bg-status-amber/15 text-status-amber">NLD-Lab missed it</span>`;
    const ok = okCount(row);
    if (ok === runs.length) return `<span class="badge bg-status-sage/15 text-status-sage">${runs.length === 2 ? "all three agree" : "agrees"}</span>`;
    return ok ? `<span class="badge bg-status-amber/15 text-status-amber">${ok + 1} of ${runs.length + 1} agree</span>` : `<span class="badge bg-status-coral/15 text-status-coral">only NLD-Lab</span>`;
  };
  const all = rows.filter((r) => r.ours != null && okCount(r) === runs.length).length;
  box.innerHTML = `<div class="flex items-center gap-3 mb-1"><span class="section-num">≡</span><h2 class="text-headline-sm">Three tools side by side</h2></div>
    <p class="text-body-sm text-on-surface-variant max-w-[680px] mb-3">Every bifurcation point found in the parameter ranges by NLD-Lab's engine, BifurcationKit.jl or AUTO-07p. Green: the tool agrees with NLD-Lab; red: it differs or did not find the point. <b>${all} of ${rows.length}</b> points are confirmed by every tool that was run.</p>
    <div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>Varied</th><th>Point</th><th>NLD-Lab</th><th>BifurcationKit</th><th>AUTO-07p</th><th></th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td>${esc(r.where)}</td><td>${esc(r.kind)}</td><td class="font-mono">${r.ours == null ? "–" : fmtP(r.ours)}${sub(r.ours_type)}</td>
      ${cell(r.tools.bk, have.bk)}${cell(r.tools.auto, have.auto)}<td>${verdict(r)}</td></tr>`).join("") || `<tr><td colspan="6" class="hint">No bifurcation points in the ranges.</td></tr>`}</tbody></table></div>`;
}

const fmtP = (v) => (v == null ? "–" : Array.isArray(v) ? `(${v.map((x) => num(x, 4)).join(", ")})` : num(v, 5));
async function renderCross(box, tool = "bk") {
  if (!box) return null;
  const T = TOOLS[tool];
  clearTimeout(xcTimers[tool]);
  const r = await api.get(T.api);
  const res = r.result, c = res && res.comparison;
  const head = `<div class="flex items-start justify-between gap-3 mb-3"><div class="flex flex-col gap-1">
      <div class="flex items-center gap-3"><span class="section-num">✓</span><h2 class="text-headline-sm">${T.title}</h2></div>
      <p class="text-body-sm text-on-surface-variant max-w-[680px]">${T.desc} ${res ? `${T.name} ${esc(T.ver(res))} · ${esc(String(res.computed || "").slice(0, 16).replace("T", " "))}` : ""}</p></div>
    <div class="flex items-center gap-2">${r.running ? `<span class="text-body-sm flex items-center gap-2">${statusDot("running")}${esc(r.running.step || "running")}</span>` : ""}
      <button class="btn-secondary" data-xrun ${r.running || !r.analysis ? "disabled" : ""}>${icon("fact_check", "text-[17px]")} ${res ? "Check again" : "Run the cross-check"}</button></div></div>`;
  let body = "";
  if (!r.installed) body = `<div class="card p-4 text-body-sm text-on-surface-variant">${T.install}</div>`;
  else if (!r.analysis) body = `<p class="hint">Run Analyse first; the cross-check compares against it.</p>`;
  else if (r.failed && !res) body = errorRow(r.failed.error || "The cross-check failed.", "");
  else if (!res) body = `<p class="hint">${r.running ? T.first : "Not run yet for this system."}</p>`;
  else {
    const rows = c.rows || [];
    const cyc = c.cycles || [];
    const ok = (a) => a === true ? `<span class="badge bg-status-sage/15 text-status-sage">agrees</span>` : a === false ? `<span class="badge bg-status-coral/15 text-status-coral">differs</span>` : `<span class="badge-grey">–</span>`;
    body = `${r.outdated ? warnRow("The analysis changed since this check; press Check again.") : ""}
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3 my-3">
        <div class="card p-4"><div class="label">Bifurcation points</div><div class="text-headline-md mt-1 ${c.agree === c.total ? "text-status-sage" : "text-status-coral"}">${c.agree} / ${c.total}</div><div class="hint">agree</div></div>
        <div class="card p-4"><div class="label">Limit cycles</div><div class="text-headline-md mt-1 ${c.cycles_agree === c.cycles_total ? "text-status-sage" : "text-status-amber"}">${c.cycles_total ? `${c.cycles_agree} / ${c.cycles_total}` : "–"}</div><div class="hint">${c.cycles_total ? "stability and size agree" : "none to compare"}</div></div>
        <div class="card p-4"><div class="label">Messages</div><div class="text-headline-md mt-1">${(res.bk.errors || []).length}</div><div class="hint">from ${T.name}</div></div></div>
      <div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>Varied</th><th>Point</th><th>NLD-Lab</th><th>${T.name}</th><th>Difference</th><th>Type</th><th></th></tr></thead><tbody>
      ${rows.map((x) => `<tr class="${x.agree ? "" : "bg-status-coral/5"}"><td>${esc(x.where)}</td><td>${esc(x.kind)}</td><td class="font-mono">${fmtP(x.ours)}</td><td class="font-mono">${fmtP(x.bk)}</td>
        <td class="font-mono">${x.diff != null ? x.diff.toExponential(1) : ""}</td><td class="text-body-sm">${esc([x.ours_type, x.bk_type].filter(Boolean).join(" / "))}</td>
        <td>${ok(x.agree)}${x.note ? `<div class="text-[11px] text-on-surface-variant mt-0.5">${esc(x.note)}</div>` : ""}</td></tr>`).join("") || `<tr><td colspan="7" class="hint">No bifurcation points in the ranges on either side.</td></tr>`}</tbody></table></div>
      ${cyc.length ? `<details class="card p-4 mt-3" ${cyc.some((x) => x.agree === false) ? "open" : ""}><summary class="cursor-pointer text-title-md">Limit cycles, value by value</summary>
        <div class="overflow-x-auto mt-2"><table class="tbl"><thead><tr><th>Varied</th><th>Value</th><th>NLD-Lab: stable, max, period</th><th>${T.name}: stable, max, period</th><th></th></tr></thead><tbody>
        ${cyc.map((x) => `<tr><td>${esc(x.where)}</td><td class="font-mono">${num(x.p, 4)}</td><td class="font-mono">${x.ours_stable ? "stable" : "unstable"}, ${fmtP(x.ours_max)}, ${fmtP(x.ours_period)}</td>
          <td class="font-mono">${x.bk_stable == null ? "–" : `${x.bk_stable ? "stable" : "unstable"}, ${fmtP(x.bk_max)}, ${fmtP(x.bk_period)}`}</td><td>${ok(x.agree)}${x.note ? `<div class="text-[11px] text-on-surface-variant">${esc(x.note)}</div>` : ""}</td></tr>`).join("")}</tbody></table></div></details>` : ""}
      ${(res.bk.errors || []).length ? `<details class="mt-3 text-body-sm"><summary class="cursor-pointer text-on-surface-variant">Messages from ${T.name}</summary><ul class="mt-1 font-mono text-[11px] flex flex-col gap-1">${res.bk.errors.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></details>` : ""}`;
  }
  box.innerHTML = head + body;
  typeset(box);
  const run = $("[data-xrun]", box);
  if (run) run.onclick = async () => { try { await api.post(`${T.api}/run`); toast(`${T.name} check started`, "ok"); renderChecks(box.parentElement); } catch (e) { toast(e.message, "error"); } };
  if (r.running) xcTimers[tool] = setTimeout(() => box.isConnected && renderChecks(box.parentElement), 5000);
  return r;
}
