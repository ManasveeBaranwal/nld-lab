// Page 5 — Library: every trained model and dataset; search, bulk download, a model's trajectory against the truth.
import { OWN, $, $$, api, baseLayout, bindMenu, COLORS, downloadBlob, emptyState, esc, icon, info, menuButton, num, pageHeader,
  plotConfig, plotDownloads, toast } from "../util.js";
import { ctx, kindName } from "../app.js";

const F = { tab: "models", q: "", system: null, kind: "", tag: "", date: "" };
let sel = new Set(), dsel = new Set(), simId = null, models = [], datasets = [];
export function leave() {}

const KIND_CHIP = "px-2 py-0.5 rounded-md bg-surface-container-high text-label-sm whitespace-nowrap";

export async function render(main) {
  if (F.system === null) F.system = ctx.state.project;
  const [m, d, st] = await Promise.all([api.get("/api/models?all=1"), api.get("/api/datasets?all=1"), api.get("/api/library/stats")]);
  models = m; datasets = d;
  if (simId == null) simId = (models.find((r) => r.system === ctx.state.project && r.kind !== "sindy_raw") || {}).id ?? null;
  const gb = st.bytes / 1e9;
  main.innerHTML = pageHeader({ crumb: "05 / Repository & surrogates", title: "Library", purpose: "Browse, simulate and bulk-download trained models and datasets.",
    needs: "trained models or datasets", produces: "exported models, trajectories and figures", next: null }) + `
    <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
      <div class="flex gap-1 p-1 rounded-xl bg-surface-container-low">
        ${[["models", "Models", models.length], ["datasets", "Datasets", datasets.length]].map(([k, l, n]) => `<button class="px-4 py-1.5 rounded-lg text-label-md flex items-center gap-2 ${F.tab === k ? "bg-surface-card shadow-sm text-on-surface" : "text-on-surface-variant"}" data-tab="${k}">${l}<span class="px-1.5 rounded-full bg-surface-container-high text-[11px]">${n}</span></button>`).join("")}</div>
      <span class="flex items-center gap-2 font-mono text-mono-data text-on-surface-variant"><span class="w-2 h-2 rounded-full bg-status-sage"></span>Stored on this computer · ${gb >= 1 ? gb.toFixed(2) + " GB" : (st.bytes / 1e6).toFixed(1) + " MB"}</span></div>
    <div class="rounded-xl bg-surface-container-low p-3 flex flex-col gap-2 mb-4" id="filters"></div>
    <div class="grid grid-cols-1 2xl:grid-cols-[1fr_300px] xl:grid-cols-[1fr_280px] gap-4 items-start">
      <div class="flex flex-col gap-3 min-w-0"><div id="selbar"></div><div id="list"></div></div>
      <div id="sim" class="xl:sticky xl:top-4"></div></div>`;
  $$("[data-tab]", main).forEach((b) => (b.onclick = () => { F.tab = b.dataset.tab; render(main); }));
  renderFilters(main);
  renderList(main);
  renderSim(main);
}

function rowsNow() {
  const q = F.q.toLowerCase();
  const recent = { "7": 7, "30": 30, "365": 365 }[F.date];
  const ok = (r) => (!F.system || r.system === F.system) && (!q || `${r.id} ${r.system} ${r.tag || ""} ${r.kind || ""}`.toLowerCase().includes(q))
    && (!recent || Date.now() - Date.parse(r.created) < recent * 864e5);
  return F.tab === "models" ? models.filter((r) => ok(r) && (!F.kind || r.kind === F.kind) && (!F.tag || (r.tag || "").startsWith(F.tag))) : datasets.filter(ok);
}

function renderFilters(main) {
  const box = $("#filters", main);
  const systems = [...new Set([...models, ...datasets].map((r) => r.system))].sort();
  const kinds = [...new Set(models.map((r) => r.kind))];
  const tags = [...new Set(models.map((r) => (r.tag || "").split(":")[0]).filter(Boolean))].slice(0, 40);
  const selc = (id, label, opts, val) => `<select class="field !w-auto !py-1.5 !font-sans !bg-surface-card" id="${id}"><option value="">${label}: All</option>${opts.map(([v, l]) => `<option value="${esc(v)}" ${val === v ? "selected" : ""}>${label}: ${esc(l)}</option>`).join("")}</select>`;
  box.innerHTML = `<div class="flex items-center gap-2 rounded-lg bg-surface-card px-3 border border-transparent focus-within:border-primary">${icon("search", "text-[18px] text-on-surface-variant")}
      <input id="f-q" class="flex-1 bg-transparent outline-none py-2 text-body-sm" placeholder="Search by ID, system or tag…" value="${esc(F.q)}"></div>
    <div class="flex flex-wrap gap-2">${selc("f-sys", "System", systems.map((x) => [x, x]), F.system)}
      ${F.tab === "models" ? selc("f-kind", "Type", kinds.map((k) => [k, kindName(k)]), F.kind) + selc("f-tag", "Tag", tags.map((t) => [t, t]), F.tag) : ""}
      <select class="field !w-auto !py-1.5 !font-sans !bg-surface-card" id="f-date">${[["", "Date: Any"], ["7", "Date: last 7 days"], ["30", "Date: last 30 days"], ["365", "Date: last year"]].map(([v, l]) => `<option value="${v}" ${F.date === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>`;
  $("#f-q", box).oninput = (e) => { F.q = e.target.value; renderList(main); };
  $("#f-sys", box).onchange = (e) => { F.system = e.target.value; renderList(main); };
  if ($("#f-kind", box)) $("#f-kind", box).onchange = (e) => { F.kind = e.target.value; renderList(main); };
  if ($("#f-tag", box)) $("#f-tag", box).onchange = (e) => { F.tag = e.target.value; renderList(main); };
  $("#f-date", box).onchange = (e) => { F.date = e.target.value; renderList(main); };
}

function renderSelbar(main) {
  const box = $("#selbar", main);
  const set = F.tab === "models" ? sel : dsel;
  if (!set.size) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="rounded-xl bg-inverse-surface text-inverse-on-surface px-4 py-3 flex flex-wrap items-center gap-3">
    <span class="text-label-md">${set.size} selected</span><span class="w-px h-4 bg-white/25"></span>
    <button class="text-label-md text-primary-fixed-dim hover:underline" id="sb-clear">Clear</button>
    <div class="ml-auto flex items-center gap-2">
      ${F.tab === "models" ? `<label class="flex items-center gap-1.5 text-label-sm opacity-90"><input type="checkbox" id="sb-traj" checked> with trajectories</label>` : ""}
      <button class="btn-primary !py-1.5" id="sb-dl">${icon("download", "text-[16px]")} Download selected</button>
      ${F.tab === "models" ? `<button class="btn !py-1.5 px-3 rounded-lg bg-status-coral/25 text-[#ffd9c8] hover:bg-status-coral/40 inline-flex items-center gap-1.5 text-label-md" id="sb-del">${icon("delete", "text-[16px]")} Delete selected</button>` : ""}</div></div>`;
  $("#sb-clear", box).onclick = () => { set.clear(); renderList(main); };
  $("#sb-dl", box).onclick = async () => {
    const body = F.tab === "models" ? { model_ids: [...sel], trajectories: $("#sb-traj", box).checked } : { dataset_ids: [...dsel] };
    const r = await fetch("/api/library/download", { method: "POST", headers: { "Content-Type": "application/json", ...OWN }, body: JSON.stringify(body) });
    if (!r.ok) return toast("Download failed", "error");
    downloadBlob(await r.blob(), F.tab === "models" ? "nldlab_models.zip" : "nldlab_datasets.zip");
  };
  const del = $("#sb-del", box);
  if (del) del.onclick = async () => {
    if (!confirm(`Delete ${sel.size} model(s)? This cannot be undone.`)) return;
    await api.post("/api/library/delete", { model_ids: [...sel] });
    sel.clear(); toast("Deleted", "ok"); render(main.closest("#page") || main);
  };
}

function renderList(main) {
  const box = $("#list", main);
  const rows = rowsNow();
  renderSelbar(main);
  if (!rows.length) { box.innerHTML = emptyState(F.tab === "models" ? "inventory_2" : "dataset", `No ${F.tab} match`, "Change the filters, or train models on the Train page."); return; }
  if (F.tab === "models") {
    box.innerHTML = `<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th><input type="checkbox" id="m-all" ${rows.every((r) => sel.has(r.id)) ? "checked" : ""}></th><th>ID</th><th>System</th><th>Type</th><th>Seed</th><th>Size</th>
      <th class="whitespace-nowrap">Test error ${info("One-step mean squared error on held-out test trajectories.")}</th><th>Trained</th><th></th></tr></thead><tbody>
      ${rows.map((r) => `<tr class="${sel.has(r.id) ? "bg-primary-fixed/15" : ""} ${simId === r.id ? "outline outline-1 outline-primary/40" : ""}">
        <td><input type="checkbox" data-id="${r.id}" ${sel.has(r.id) ? "checked" : ""}></td>
        <td class="font-mono text-primary whitespace-nowrap">${r.id}${r.name && r.name !== r.kind ? `<div class="text-[11px] text-on-surface-variant">${esc(r.name)}</div>` : ""}</td>
        <td>${esc(r.system)}</td><td><span class="${KIND_CHIP}">${esc(kindName(r.kind))}</span></td><td class="font-mono">${r.seed ?? ""}</td>
        <td class="font-mono">${r.n_params ? (r.n_params >= 1000 ? (r.n_params / 1000).toFixed(1) + "k" : r.n_params) : "–"}</td>
        <td class="font-mono whitespace-nowrap">${r.test_1step != null ? r.test_1step.toExponential(1) : r.val_1step != null ? r.val_1step.toExponential(1) : "–"}</td>
        <td class="font-mono text-on-surface-variant whitespace-nowrap">${esc(String(r.created || "").slice(0, 10))}</td>
        <td>${r.system === ctx.state.project ? `<button class="btn-ghost !px-2" data-sim="${r.id}" title="Simulate against the truth">${icon("play_circle", "text-[19px]")}</button>` : ""}</td></tr>`).join("")}</tbody></table></div>`;
    $$("[data-id]", box).forEach((cb) => (cb.onchange = () => { cb.checked ? sel.add(+cb.dataset.id) : sel.delete(+cb.dataset.id); renderList(main); }));
    $("#m-all", box).onchange = (e) => { rows.forEach((r) => (e.target.checked ? sel.add(r.id) : sel.delete(r.id))); renderList(main); };
    $$("[data-sim]", box).forEach((b) => (b.onclick = () => { simId = +b.dataset.sim; renderList(main); renderSim(main); }));
  } else {
    box.innerHTML = `<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th><input type="checkbox" id="d-all"></th><th>ID</th><th>System</th><th>Chunks</th><th>Steps</th><th>dt</th><th>Varied</th><th>Sampling</th><th>Size</th><th>Created</th></tr></thead><tbody>
      ${rows.map((d) => `<tr class="${dsel.has(d.id) ? "bg-primary-fixed/15" : ""}"><td><input type="checkbox" data-d="${d.id}" ${dsel.has(d.id) ? "checked" : ""}></td><td class="font-mono text-primary">${d.id}</td><td>${esc(d.system)}</td>
        <td class="font-mono">${(d.n_chunks || 0).toLocaleString()}</td><td class="font-mono">${d.chunk_len}</td><td class="font-mono">${d.dt}</td><td>${esc((d.vary || []).join(", "))}</td>
        <td class="text-label-sm">${esc(typeof d.sampling === "object" && d.sampling ? d.sampling.kind || "uniform" : d.sampling || "")}</td><td class="font-mono">${d.mb != null ? d.mb + " MB" : "–"}</td>
        <td class="font-mono text-on-surface-variant">${esc(String(d.created || "").slice(0, 10))}</td></tr>`).join("")}</tbody></table></div>`;
    $$("[data-d]", box).forEach((cb) => (cb.onchange = () => { cb.checked ? dsel.add(+cb.dataset.d) : dsel.delete(+cb.dataset.d); renderList(main); }));
    $("#d-all", box).onchange = (e) => { rows.forEach((r) => (e.target.checked ? dsel.add(r.id) : dsel.delete(r.id))); renderList(main); };
  }
}

async function renderSim(main) {
  const box = $("#sim", main);
  const s = ctx.state.system;
  const r = models.find((x) => x.id === simId);
  if (!r) { box.innerHTML = `<div class="card p-5 text-body-sm text-on-surface-variant">Choose a model of the open system (${icon("play_circle", "text-[16px] align-middle")}) to simulate it against the true system.</div>`; return; }
  const reg = s.region || {};
  box.innerHTML = `<div class="card p-5 flex flex-col gap-3">
    <div class="flex items-start justify-between"><div><div class="label">Simulate model</div><div class="font-mono text-headline-sm text-on-surface mt-1">${r.id}${r.name && r.name !== r.kind ? ` · ${esc(r.name)}` : ""}</div>
      <div class="text-body-sm text-on-surface-variant">${esc(r.system)} · ${esc(kindName(r.kind))}</div></div>${menuButton("sim-dl", "", "download")}</div>
    <div class="flex items-center gap-3 text-label-sm text-on-surface-variant"><span>${s.n === 2 ? "Phase portrait" : "Time series"}</span>
      <span class="inline-flex items-center gap-1"><span class="w-4 border-t-2 border-dashed border-on-surface"></span>True</span>
      <span class="inline-flex items-center gap-1 text-primary"><span class="w-4 border-t-2 border-primary"></span>Model</span></div>
    <div id="sim-plot" class="bg-white rounded-lg border border-border-subtle" style="height:240px"></div>
    <div class="grid grid-cols-3 gap-2">
      ${s.states.slice(0, 3).map((k) => { const g = reg[k] || [-1, 1]; return `<label class="flex flex-col gap-0.5"><span class="text-[11px] text-on-surface-variant">${esc(s.plain[k])}₀</span><input class="field !px-2 !py-1" type="number" step="any" data-x0="${esc(k)}" value="${num((g[0] + g[1]) / 2 + 0.17 * (g[1] - g[0]), 3)}"></label>`; }).join("")}
      <label class="flex flex-col gap-0.5"><span class="text-[11px] text-on-surface-variant">steps</span><input class="field !px-2 !py-1" type="number" id="sim-steps" value="1500"></label></div>
    <details class="text-label-sm"><summary class="cursor-pointer text-on-surface-variant">Parameter values</summary><div class="grid grid-cols-2 gap-2 mt-2">
      ${Object.keys(s.params).map((p) => `<label class="flex flex-col gap-0.5"><span class="text-[11px] text-on-surface-variant">${esc(s.plain[p])}</span><input class="field !px-2 !py-1" type="number" step="any" data-pp="${esc(p)}" value="${s.params[p]}"></label>`).join("")}</div></details>
    <div class="flex items-center justify-between gap-3"><div class="font-mono text-mono-data"><span class="text-on-surface-variant">RMSE</span><div id="sim-rmse" class="text-on-surface">–</div></div>
      <button class="btn-primary" id="sim-go">${icon("play_arrow", "text-[18px]")} Run simulation</button></div></div>`;
  let last = null;
  const go = async () => {
    const x0 = s.states.map((k) => { const i = $(`[data-x0="${k}"]`, box); return i ? +i.value : 0; });
    const params = Object.fromEntries($$("[data-pp]", box).map((i) => [i.dataset.pp, +i.value]));
    try { last = await api.post(`/api/models/${simId}/simulate`, { x0, params, steps: +$("#sim-steps", box).value }); } catch (e) { return toast(e.message, "error"); }
    const d = last, div = $("#sim-plot", box);
    let se = 0, n = 0;
    d.model.forEach((p, i) => p.forEach((v, j) => { const e = v - d.true[i][j]; if (Number.isFinite(e)) { se += e * e; n++; } }));
    $("#sim-rmse", box).textContent = n ? Math.sqrt(se / n).toExponential(2) : "–";
    const lay = baseLayout({ margin: { l: 36, r: 8, t: 8, b: 28 }, showlegend: false });
    if (s.n >= 2) Plotly.react(div, [
      { type: "scatter", mode: "lines", x: d.true.map((p) => p[0]), y: d.true.map((p) => p[1]), line: { color: COLORS.ink, dash: "dash", width: 1.4 }, name: "true" },
      { type: "scatter", mode: "lines", x: d.model.map((p) => p[0]), y: d.model.map((p) => p[1]), line: { color: "#0F766E", width: 2 }, name: "model" },
      { type: "scatter", mode: "markers", x: [x0[0]], y: [x0[1]], marker: { size: 6, color: COLORS.ink }, hoverinfo: "skip" }], lay, { ...plotConfig, displayModeBar: false });
    else Plotly.react(div, [
      { type: "scatter", mode: "lines", x: d.t, y: d.true.map((p) => p[0]), line: { color: COLORS.ink, dash: "dash", width: 1.4 }, name: "true" },
      { type: "scatter", mode: "lines", x: d.t, y: d.model.map((p) => p[0]), line: { color: "#0F766E", width: 2 }, name: "model" }], lay, { ...plotConfig, displayModeBar: false });
    plotDownloads(div, `model_${simId}_trajectory`, () => d.t.map((t, i) => ({ t, ...Object.fromEntries(d.states.flatMap((st, j) => [[`${st}_model`, d.model[i][j]], [`${st}_true`, d.true[i][j]]])) })))
      .then((it) => bindMenu(box, "sim-dl", it));
  };
  $("#sim-go", box).onclick = go;
  go();
}
