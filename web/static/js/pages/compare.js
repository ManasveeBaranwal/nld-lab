// Page 4 — Compare: do the trained models have the true bifurcation structure?
import { $, $$, api, baseLayout, bindMenu, COLORS, csv, downloadBlob, downloadUrl, emptyState, esc, icon, info, menuButton, N, num, pageHeader,
  plotConfig, plotDownloads, sectionTitle, systemContext, toast, typeset, warnRow } from "../util.js";
import { ctx, onState, refresh, jobRow, bindJobRows, kindName } from "../app.js";

let off = null, picked = null, opts = { quick: true, lpc: true, prob: false, score_against: "both", use_findings: true }, shown = null;
export function leave() { if (off) off(); }

const KIND_BADGE = { bifnet: "bg-primary-fixed/60 text-on-primary-fixed", bifnet_plain: "bg-primary-fixed/30 text-on-primary-fixed",
  sindy: "bg-source-blue/10 text-source-blue", neural_ode: "bg-status-coral/10 text-status-coral", mlp_map: "bg-status-amber/10 text-status-amber",
  euler_map: "bg-status-amber/10 text-status-amber", esn: "bg-surface-container-high text-on-surface-variant" };
const KIND_LINE = { bifnet: "#0F766E", bifnet_plain: "#5ED0C2", sindy: "#2563EB", neural_ode: "#C2410C", mlp_map: "#B45309", euler_map: "#8a6d3b", esn: "#6e7977" };
const kindBadge = (k) => `<span class="badge ${KIND_BADGE[k] || "badge-grey"} whitespace-nowrap">${esc(kindName(k))}</span>`;

const METRICS = [
  ["special_err_rel", "Point error", "rel", "Distance of matched bifurcation points, relative to the parameter range."],
  ["special_found", "Found", "pct", "Share of true bifurcation points the model has."],
  ["special_extra", "Extra points", "int", "Bifurcation points the model has and the true system does not."],
  ["hopf_err_rel", "Hopf error", "rel", "Mean distance of the Hopf curve, relative to the range."],
  ["hopf_found", "Hopf found", "pct", "Share of true Hopf points reproduced."],
  ["type_agree", "Type OK", "yes", "Super/subcritical type matches."],
  ["gh_err", "Bautin error", "rel", "Distance between Bautin points (in range units)."],
  ["lpc_err_rel", "Fold of cycles error", "rel", "Fold-of-cycles curve distance."],
  ["lpc_window_err", "Cycle window error", "rel", "Relative error of the cycle-window width: the distance from the Hopf curve to the fold of cycles, model vs truth."],
  ["lpc_found", "Fold of cycles found", "pct", "Share of fold-of-cycles points reproduced: the cycle window lies on the right side of the Hopf curve and its width is right within 50%."],
  ["cyc_end_err_rel", "Cycle end error", "rel", "Where the stable cycle ends at a homoclinic loop (it vanishes with no partner cycle; not a fold of cycles): distance between model and truth, as a share of the range."],
  ["cyc_end_found", "Cycle end found", "pct", "Share of the true cycle-end points that the model has on the same slice."],
  ["stability_agree", "Stability OK", "yes", "Share of a parameter grid where the equilibrium's stability matches."],
  ["extra_fixed", "Extra equilibria", "num", "Mean number of spurious fixed points per parameter value."],
];
const HIGHER = ["special_found", "hopf_found", "type_agree", "lpc_found", "cyc_end_found", "stability_agree"];
function passes(k, v, th) {
  if (v == null || th[k] == null) return null;
  return HIGHER.includes(k) ? v >= th[k] : v <= th[k];
}
function fmt(v, t, ok) {
  if (v == null || Number.isNaN(v) || v === Infinity) return "–";
  if (t === "yes") return ok === false ? `No <span class="text-on-surface-variant font-mono text-[11px]">${Math.round(100 * v)}%</span>` : "Yes";
  return t === "pct" ? `${Math.round(100 * v)}%` : t === "rel" ? v.toFixed(3) : t === "int" ? String(Math.round(v)) : num(v, 3);
}

export async function render(main) {
  const s = ctx.state.system;
  const rows = await api.get("/api/models");
  main.innerHTML = pageHeader({ crumb: "04 / Evaluation", title: "Compare", context: `${esc(s.name)} · ${rows.length} trained model${rows.length === 1 ? "" : "s"}`,
    purpose: "Judge each model by whether it reproduces the true bifurcations, not just by its training error.",
    needs: "trained models of this system", produces: "scorecards and comparison figures", next: ["library", "Library"] }) + `
    <section class="mb-10">${sectionTitle("01", "New comparison", "", "choose models to evaluate against the ground truth")}<div id="pick"></div></section>
    <section class="mb-10">${sectionTitle("02", "Scorecard", `<div id="sc-pick"></div>`, `<span id="sc-sub"></span>`)}<div id="cards"></div><div id="sc" class="mt-4"></div></section>`;
  renderPick(main, rows);
  await renderCards(main);
  if (off) off();
  off = onState((st, changed) => { if (!changed) renderCards(main, true); });
}

function renderPick(main, rows) {
  const box = $("#pick", main);
  if (!rows.length) { box.innerHTML = emptyState("model_training", "No trained models yet", "Train models on the Train page; they appear here.", `<a class="btn-primary" href="#/train">Train</a>`); return; }
  if (!picked) picked = new Set(rows.slice(0, 6).map((r) => r.id));
  const analysis = ctx.state.progress?.analysis;
  const seg = (on) => `px-3 py-1 rounded-md text-label-md ${on ? "bg-surface-card shadow-sm text-on-surface" : "text-on-surface-variant"}`;
  box.innerHTML = `${analysis !== "current" ? `<div class="mb-3">${warnRow("The analysis is not up to date; the comparison computes the truth itself, but running Analyse first shows the same figures.", `<a class="btn-ghost" href="#/analyse">Analyse</a>`)}</div>` : ""}
    <div class="card p-4 flex flex-col gap-4"><div class="overflow-x-auto"><table class="tbl"><thead><tr><th><input type="checkbox" id="all" ${picked.size === rows.length ? "checked" : ""}></th><th>ID</th><th>Type</th><th>Seed</th><th>Size</th>
      <th>Training error ${info("Mean squared error of one step on held-out test trajectories (validation if there is no test split).")}</th><th>10-step error</th><th>Date</th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td><input type="checkbox" data-id="${r.id}" ${picked.has(r.id) ? "checked" : ""}></td><td class="font-mono">${r.id}${r.name && r.name !== r.kind ? ` <span class="hint">${esc(r.name)}</span>` : ""}</td>
      <td>${kindBadge(r.kind)}</td><td class="font-mono">${r.seed ?? ""}</td><td class="font-mono">${r.n_params ? r.n_params.toLocaleString() : "–"}</td>
      <td class="font-mono">${r.test_1step != null ? r.test_1step.toExponential(1) : r.val_1step != null ? r.val_1step.toExponential(1) : "–"}</td>
      <td class="font-mono">${r.test_10step != null ? r.test_10step.toExponential(1) : "–"}</td><td class="font-mono text-on-surface-variant">${esc(String(r.created || "").slice(0, 10))}</td></tr>`).join("")}</tbody></table></div>
    <div class="rounded-lg bg-surface-container-low p-3 flex flex-wrap items-center gap-4">
      <div class="flex p-0.5 rounded-lg bg-surface-container-high"><button class="${seg(opts.quick)}" data-q="1">Quick</button><button class="${seg(!opts.quick)}" data-q="0">Full</button></div>
      <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-o="lpc" ${opts.lpc ? "checked" : ""}> Include fold of cycles</label>
      <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-o="prob" ${opts.prob ? "checked" : ""}> Include basin probabilities ${info("Slow: simulates many starts for each parameter value.")}</label>
      <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-o="use_findings" ${opts.use_findings ? "checked" : ""}> Check my findings</label>
      <select class="field !w-auto !font-sans !py-1 !bg-surface-card" id="against" title="What counts as replicating">
        ${[["both", "Replicates = engine and my findings"], ["engine", "Replicates = matches the engine"], ["yours", "Replicates = matches my findings"]].map(([v, l]) => `<option value="${v}" ${opts.score_against === v ? "selected" : ""}>${l}</option>`).join("")}</select>
      <button class="btn-primary ml-auto" id="cmp-go">Compare ${picked.size} model${picked.size === 1 ? "" : "s"}</button></div></div>`;
  $$("[data-id]", box).forEach((cb) => (cb.onchange = () => { cb.checked ? picked.add(+cb.dataset.id) : picked.delete(+cb.dataset.id); renderPick(main, rows); }));
  $("#all", box).onchange = (e) => { picked = new Set(e.target.checked ? rows.map((r) => r.id) : []); renderPick(main, rows); };
  $$("[data-q]", box).forEach((b) => (b.onclick = () => { opts.quick = b.dataset.q === "1"; renderPick(main, rows); }));
  $$("[data-o]", box).forEach((cb) => (cb.onchange = () => (opts[cb.dataset.o] = cb.checked)));
  $("#against", box).onchange = (e) => (opts.score_against = e.target.value);
  $("#cmp-go", box).onclick = async () => {
    if (!picked.size) return toast("Choose at least one model", "error");
    try { await api.post("/api/compare", { run_ids: [...picked], ...opts }); toast("Comparison started", "ok"); await refresh(false); renderCards(main); } catch (e) { toast(e.message, "error"); }
  };
}

async function renderCards(main, quiet = false) {
  const box = $("#cards", main);
  if (!box) return;
  const [cards, jobs] = await Promise.all([api.get("/api/scorecards"), api.get("/api/jobs?kind=analyse")]);
  const running = jobs.filter((j) => ["running", "starting"].includes(j.state)).slice(0, 3);
  box.innerHTML = running.map((j) => jobRow(j)).join("") || (cards.length ? "" : `<p class="hint">No comparisons yet. Choose models above and press Compare.</p>`);
  bindJobRows(box);
  const pick = $("#sc-pick", main);
  pick.innerHTML = cards.length > 1 ? `<select class="field !w-auto !py-1 !font-sans" id="sc-sel">${cards.map((c) => `<option value="${esc(c.id)}" ${c.id === shown ? "selected" : ""}>${esc(c.created)} · ${c.replicating} of ${c.models} replicate</option>`).join("")}</select>` : "";
  const sel = $("#sc-sel", pick);
  if (sel) sel.onchange = () => { shown = sel.value; showCard(main, shown); };
  if (!shown && cards.length) { shown = cards[0].id; showCard(main, shown); if (sel) sel.value = shown; }
  else if (!quiet && shown) showCard(main, shown);
  else if (shown && !cards.some((c) => c.id === shown) && cards.length) { shown = cards[0].id; showCard(main, shown); }
  if (running.length === 0 && cards.length && cards[0].id !== shown && quiet && !main._sawFirst) { main._sawFirst = true; }
}

function panelCard(id, title, chip, failing) {
  return `<div class="rounded-xl p-3 flex flex-col gap-2 ${failing ? "bg-status-coral/5 border border-status-coral/20" : "bg-surface-container-low"}">
    <div class="flex items-center justify-between gap-2"><span class="font-mono text-mono-data truncate">${esc(title)}</span>${chip}</div>
    <div id="${id}" class="bg-white rounded-lg" style="height:170px"></div></div>`;
}

async function showCard(main, id) {
  const box = $("#sc", main);
  const r = await api.get(`/api/scorecards/${id}`);
  const sc = r.scorecard, th = sc.thresholds || {};
  const kinds = sc.kinds || {};
  const kindOf = (name) => kinds[name] || (r.curves[name] || {}).kind || name.split(":")[1] || "";
  const models = Object.entries(sc.models || {});
  const cols = METRICS.filter(([k]) => models.some(([, m]) => m.metrics[k] != null));
  const hasF = models.some(([, m]) => m.metrics.findings_checked);
  $("#sc-sub", main).textContent = `evaluated against ${ctx.state.system.name}`;
  // summary per kind
  const byKind = {};
  for (const [name, m] of models) { if (m.metrics.identical_to) continue; const k = kindOf(name); (byKind[k] ||= []).push([name, m]); }
  const tiles = Object.entries(byKind).map(([k, list]) => {
    const ok = list.filter(([, m]) => m.metrics.replicates).length;
    const bad = ok === 0;
    const reason = bad ? (list[0][1].metrics.fails || [])[0] : "";
    return `<div class="rounded-xl p-4 flex flex-col gap-1 ${bad ? "bg-status-coral/10 border border-status-coral/20" : "card"}">
      <div class="flex items-center justify-between"><b class="text-title-md">${esc(kindName(k))}</b><span class="w-2.5 h-2.5 rounded-full ${bad ? "bg-status-coral" : ok === list.length ? "bg-status-sage" : "bg-status-amber"}"></span></div>
      <span class="text-body-sm ${bad ? "text-status-coral" : "text-primary"}">${ok} of ${list.length} ${list.length > 1 ? "seeds " : ""}replicate${reason ? ` · ${esc(reason)}` : ""}</span></div>`;
  }).join("");
  const table = `<div class="card p-5 flex flex-col gap-3"><div class="flex items-center justify-between"><span class="text-headline-sm">Model scorecard</span>${menuButton("sc-dl")}</div>
    <div class="overflow-x-auto"><table class="tbl"><thead><tr><th>Model ID</th><th>Type</th>${cols.map(([k, l, t, tip]) => `<th>${esc(l)} ${info(th[k] == null ? tip : `${tip} Pass: ${HIGHER.includes(k) ? "≥" : "≤"} ${t === "pct" || t === "yes" ? Math.round(100 * th[k]) + "%" : th[k]}`)}</th>`).join("")}
    ${hasF ? "<th>Your findings</th>" : ""}<th>Verdict</th></tr></thead><tbody>
    ${models.map(([name, m]) => { const bad = !m.metrics.replicates; return `<tr class="${bad ? "bg-status-coral/5" : ""}"><td class="font-mono whitespace-nowrap">${esc(name)}${m.metrics.identical_to ? `<div class="text-label-sm text-on-surface-variant font-sans">exact copy of ${esc(m.metrics.identical_to)}</div>` : ""}</td><td>${esc(kindName(kindOf(name)))}</td>
      ${cols.map(([k, , t]) => { const v = m.metrics[k], p = passes(k, v, th); return `<td class="font-mono ${p === false ? "text-status-coral" : ""}">${fmt(v, t, p)}</td>`; }).join("")}
      ${hasF ? `<td class="font-mono">${m.metrics.findings_passed ?? 0} / ${m.metrics.findings_checked ?? 0}</td>` : ""}
      <td title="${esc((m.metrics.fails || []).join("; "))}">${m.metrics.replicates ? `<span class="text-status-sage inline-flex items-center gap-1">${icon("check_circle", "text-[17px]")} Pass</span>` : `<span class="text-status-coral inline-flex items-center gap-1">${icon("cancel", "text-[17px]")} Fail</span>`}</td></tr>`; }).join("")}</tbody></table></div>
    ${models.some(([, m]) => m.metrics.lpc_near_hopf) ? `<p class="text-label-sm text-on-surface-variant">${Math.max(...models.map(([, m]) => m.metrics.lpc_near_hopf || 0))} fold-of-cycles point(s) have a cycle window thinner than 0.2% of the range (next to a Bautin point, where the fold of cycles is born); they are not scored in "Fold of cycles found". The share of fold-of-cycles points that have a model point on the same slice at all is ${models.map(([n, m]) => `${esc(n)} ${Math.round(100 * (m.metrics.lpc_found_all ?? m.metrics.lpc_found))}%`).join(", ")}.</p>` : ""}
    ${models.some(([, m]) => (m.metrics.fails || []).length) ? `<details class="text-body-sm"><summary class="cursor-pointer text-primary w-fit">Why models fail</summary><ul class="mt-2 flex flex-col gap-1">
      ${models.filter(([, m]) => (m.metrics.fails || []).length).map(([n, m]) => `<li><span class="font-mono">${esc(n)}</span>: <span class="text-on-surface-variant">${esc(m.metrics.fails.join("; "))}</span></li>`).join("")}</ul></details>` : ""}</div>`;
  const is1d = !!sc.diagrams || (sc.truth && sc.truth.points);
  const panels = [panelCard("pn-truth", "Ground truth", `<span class="badge-grey">Reference</span>`, false),
    ...models.map(([name, m], i) => panelCard(`pn-${i}`, name, m.metrics.replicates ? `<span class="badge bg-status-sage/15 text-status-sage">Pass</span>` : `<span class="badge bg-status-coral/15 text-status-coral">Fail</span>`, !m.metrics.replicates))];
  const curves = Object.keys(r.curves).length;
  const sindy = Object.entries(r.sindy);
  box.innerHTML = `<div class="flex flex-col gap-5">
    <div class="grid grid-cols-1 md:grid-cols-3 gap-3">${tiles}</div>${table}
    <div class="card p-5 flex flex-col gap-3"><div class="flex items-start justify-between gap-3"><div class="flex flex-col gap-0.5"><span class="text-headline-sm">Bifurcation diagram comparison</span>
      <span class="text-body-sm text-on-surface-variant">${is1d ? "Equilibrium branches over the varied parameter" : "Hopf (solid) and fold (dashed) curves in the parameter plane"}; the ground truth is the faint grey underlay in each model panel.</span></div>${menuButton("cmp-fig")}</div>
      <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">${panels.join("")}</div></div>
    ${curves ? `<div class="card p-5 flex flex-col gap-2"><div class="flex items-start justify-between"><div class="flex flex-col gap-1"><span class="text-headline-sm">Validation error per epoch (log scale)</span>
      <div class="flex flex-wrap gap-3 text-label-sm text-on-surface-variant">${[...new Set(Object.values(r.curves).map((c) => c.kind))].map((k) => `<span class="inline-flex items-center gap-1.5"><span class="w-4 h-0.5" style="background:${KIND_LINE[k] || "#6e7977"}"></span>${esc(kindName(k))}</span>`).join("")}</div></div>${menuButton("lc")}</div>
      <div id="lc" class="bg-white rounded-lg" style="height:300px"></div>
      <p class="text-body-sm text-on-surface-variant">Low training error does not imply correct bifurcations: the scorecard above is the test that matters.</p></div>` : ""}
    ${sindy.length ? `<div class="card p-5"><div class="text-headline-sm mb-3">Equations found by SINDy</div><div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="eq-list"><div class="label mb-1">True system</div>${r.true_tex.map((e) => `<div data-tex="${esc(e)}" data-display></div>`).join("")}</div>
      ${sindy.map(([n, eqs]) => `<div><div class="label mb-1">${esc(n)}</div><div class="overflow-x-auto scroll-quiet eq-list">${eqs.map((e) => `<div data-tex="${esc(e)}" data-display></div>`).join("")}</div></div>`).join("")}</div>
      ${coefTables(r.sindy_coef || {})}</div>` : ""}</div>`;
  typeset(box);
  const files = (re) => r.files.filter((f) => re.test(f)).map((f) => ({ label: f, run: () => downloadUrl(`/api/files/jobs/${id}/${f}?download=1`) }));
  bindMenu(box, "sc-dl", [{ group: "Table" }, ...files(/^scorecard\.(csv|json|txt)$/), { group: "Everything" }, { label: "All files (zip)", run: () => downloadUrl(`/api/scorecards/${id}/zip`) }]);
  bindMenu(box, "cmp-fig", [{ group: "Figure (all panels)" }, ...files(/^comparison\.(png|pdf)$/), { group: "Everything" }, { label: "All files (zip)", run: () => downloadUrl(`/api/scorecards/${id}/zip`) }]);
  drawPanels(box, sc, models, is1d);
  if (curves) {
    const div = $("#lc", box);
    Plotly.react(div, Object.entries(r.curves).map(([n, c]) => ({ type: "scatter", mode: "lines", x: c.epoch, y: c.val, name: n, line: { width: 1.8, color: KIND_LINE[c.kind] || "#6e7977" } })),
      baseLayout({ yaxis: { ...baseLayout().yaxis, type: "log", exponentformat: "power", title: { text: "validation loss" } }, xaxis: { ...baseLayout().xaxis, title: { text: "epoch" } }, showlegend: false }), plotConfig);
    plotDownloads(div, `learning_curves_${id}`, () => Object.entries(r.curves).flatMap(([n, c]) => c.val.map((v, i) => ({ model: n, epoch: c.epoch[i], val: v })))).then((it) => bindMenu(box, "lc", it));
  }
}

// SINDy: the coefficient of every term, true next to found
function coefTables(all) {
  const entries = Object.entries(all);
  if (!entries.length) return "";
  const cell = (row) => {
    if (row.true === 0 && row.found !== 0) return `<span class="badge bg-status-amber/15 text-status-amber">extra term</span>`;
    if (row.true !== 0 && row.found === 0) return `<span class="badge bg-status-coral/15 text-status-coral">missing</span>`;
    const rel = Math.abs(row.found - row.true) / Math.abs(row.true);
    return `<span class="font-mono ${rel > 0.1 ? "text-status-coral" : rel > 0.02 ? "text-status-amber" : "text-status-sage"}">${(100 * rel).toFixed(1)}%</span>`;
  };
  return `<details class="mt-4" open><summary class="cursor-pointer text-title-md">Coefficients, term by term</summary>
    <p class="text-body-sm text-on-surface-variant mt-1 mb-2">Each row is one term of the right-hand side. Parameters the model did not vary are set to their current values in the true equations. Error is relative to the true coefficient.</p>
    <div class="grid grid-cols-1 xl:grid-cols-2 gap-4">${entries.map(([n, rows]) => `<div class="overflow-x-auto"><div class="label mb-1">${esc(n)}</div>
      <table class="tbl"><thead><tr><th>Equation</th><th>Term</th><th>True</th><th>Found</th><th>Error</th></tr></thead><tbody>
      ${rows.map((x) => `<tr><td data-tex="${esc(`\\dot{${x.state_tex}}`)}"></td><td data-tex="${esc(x.term_tex)}"></td>
        <td class="font-mono">${num(x.true, 5)}</td><td class="font-mono">${num(x.found, 5)}</td><td>${cell(x)}</td></tr>`).join("")}</tbody></table></div>`).join("")}</div></details>`;
}

// small multiples: the truth in grey under each model
function drawPanels(box, sc, models, is1d) {
  const s = ctx.state.system;
  const small = (extra = {}) => baseLayout({ margin: { l: 34, r: 8, t: 6, b: 26 }, showlegend: false, ...extra,
    xaxis: { ...baseLayout().xaxis, tickfont: { size: 9 }, ...(extra.xaxis || {}) }, yaxis: { ...baseLayout().yaxis, tickfont: { size: 9 }, ...(extra.yaxis || {}) } });
  const cfg = { ...plotConfig, displayModeBar: false };
  if (is1d) {
    const D = sc.diagrams || {};
    const tr = (d, grey, col) => {
      if (!d) return [];
      const out = [];
      for (const b of d.branches) {
        let st = 0;
        for (let i = 1; i <= b.p.length; i++) if (i === b.p.length || b.stable[i] !== b.stable[st]) {
          const end = Math.min(i + 1, b.p.length);
          out.push({ type: "scatter", mode: "lines", x: b.p.slice(st, end), y: b.x.slice(st, end).map((r) => r[0]), hoverinfo: "skip",
            line: { color: grey ? "#d4d0c6" : col, width: grey ? 3 : 1.8, dash: b.stable[st] ? "solid" : "dash" } });
          st = i;
        }
      }
      for (const sp of d.special || []) out.push({ type: "scatter", mode: "markers", x: [sp.p], y: [sp.x[0]], hovertemplate: `${sp.kind}<extra></extra>`,
        marker: { size: grey ? 6 : 7, color: grey ? "#c9c4b9" : col, line: { color: "#fff", width: 1 } } });
      return out;
    };
    Plotly.react($("#pn-truth", box), tr(D.truth, false, COLORS.ink), small(), cfg);
    models.forEach(([name, m], i) => Plotly.react($(`#pn-${i}`, box), [...tr(D.truth, true), ...tr(D[name], false, m.metrics.replicates ? "#0F766E" : "#C2410C")], small(), cfg));
    return;
  }
  const T = sc.truth || {};
  const curve = (c, grey, col) => {
    const out = [];
    const hopf = (c.hopf || []).slice().sort((a, b) => a[0] - b[0]);
    if (hopf.length) out.push({ type: "scatter", mode: hopf.length > 1 ? "lines+markers" : "markers", x: hopf.map((h) => h[1]), y: hopf.map((h) => h[0]), hoverinfo: "skip",
      line: { color: grey ? "#d4d0c6" : col, width: grey ? 3.5 : 1.8 }, marker: { size: grey ? 0 : 4, color: col } });
    const lp = (c.lp || []).slice().sort((a, b) => a[0] - b[0]);
    if (lp.length) out.push({ type: "scatter", mode: "lines+markers", x: lp.map((h) => h[1]), y: lp.map((h) => h[0]), hoverinfo: "skip",
      line: { color: grey ? "#d4d0c6" : col, width: grey ? 3.5 : 1.6, dash: "dash" }, marker: { size: grey ? 0 : 3, color: col } });
    const lpc = (c.lpc || []).slice().sort((a, b) => a[0] - b[0]);
    if (lpc.length) out.push({ type: "scatter", mode: "lines", x: lpc.map((h) => h[1]), y: lpc.map((h) => h[0]), hoverinfo: "skip",
      line: { color: grey ? "#e2ded4" : "#B45309", width: grey ? 3 : 1.4, dash: "dot" } });
    const ce = (c.cyc_end || []).slice().sort((a, b) => a[0] - b[0]);
    if (ce.length) out.push({ type: "scatter", mode: "lines+markers", x: ce.map((h) => h[1]), y: ce.map((h) => h[0]), hoverinfo: "skip",
      line: { color: grey ? "#e2ded4" : "#7C3AED", width: grey ? 3 : 1.4, dash: "dashdot" }, marker: { size: grey ? 0 : 4, symbol: "x", color: "#7C3AED" } });
    for (const [lab, pts] of [["GH", c.gh || []], ["BT", c.bt || []]]) if (pts.length) out.push({ type: "scatter", mode: grey ? "markers" : "markers+text", x: pts.map((p) => p[0]), y: pts.map((p) => p[1]),
      text: pts.map(() => lab), textposition: "top right", textfont: { size: 9 }, hovertemplate: `${lab}<extra></extra>`, marker: { size: grey ? 7 : 8, symbol: "star", color: grey ? "#c9c4b9" : COLORS.ink } });
    return out;
  };
  const rg = s.param_ranges || {};
  const ax = { xaxis: { range: rg[T.p1], title: { text: s.plain[T.p1] || T.p1, font: { size: 10 }, standoff: 2 } }, yaxis: { range: rg[T.p2] } };
  Plotly.react($("#pn-truth", box), curve(T, false, COLORS.ink), small(ax), cfg);
  models.forEach(([name, m], i) => Plotly.react($(`#pn-${i}`, box), [...curve(T, true), ...curve(m.curves || {}, false, m.metrics.replicates ? "#0F766E" : "#C2410C")], small(ax), cfg));
}
