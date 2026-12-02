// The first look, as shown on the System page and in the writer.
import { $, $$, api, badge, bindMenu, esc, icon, menuButton, num, plotDownloads, tex, texEq, texNum, texRange, N, typeset, warnRow, errorRow } from "./util.js";
import { CODIM2_LABEL, planePlot, regionColor } from "./plots.js";

const KIND_TEX = { "fold or branch point": "fold or branch point", Hopf: "Hopf" };

const TABCLS = (on) => `px-3 py-1.5 rounded-lg text-label-md ${on ? "bg-primary text-on-primary" : "bg-surface-container-low text-on-surface-variant hover:text-on-surface"}`;
function factRow(f, names) {
  const t = f.tex ? `<div class="math-block overflow-x-auto scroll-quiet" data-tex="${esc(f.tex)}" data-display></div>` : `<div class="text-body-sm text-on-surface">${esc(f.text)}</div>`;
  const solved = (f.tex_solved || []).length ? `<div class="flex flex-wrap gap-x-4 gap-y-1 text-body-sm text-on-surface-variant">that is
      ${f.tex_solved.map((s) => `<span data-tex="${esc(s)}"></span>`).join("<span>·</span>")}</div>` : "";
  const note = f.tex_note ? `<div class="text-label-sm text-on-surface-variant">${esc(f.tex_note)}</div>` : "";
  return `<div class="rounded-lg bg-surface-container-low px-4 py-2.5 mb-2 last:mb-0 flex items-start gap-3">
    <div class="flex-1 min-w-0 flex flex-col gap-1"><span class="text-label-sm text-on-surface-variant">${esc(f.label)}</span>${t}${solved}${note}</div>
    <div class="shrink-0 pt-0.5">${badge(f.source)}</div></div>`;
}

export function suggestion(look) {
  const pl = look.plane || {};
  return { pair: pl.pair || [], box: pl.box || {}, reason: pl.reason || {}, values: (pl.suggested || {}).values || {},
    valuesReason: (pl.suggested || {}).reason || "", region: look.region || {}, dt: look.dt };
}

// opts: {where, onApplyBox(sug), onApplyValues(sug), warnings: [], draft: bool}
export function renderLook(box, r, sys, opts = {}) {
  if (!r || r.status === "running") {
    box.innerHTML = `<div class="card p-5 flex items-center gap-3 text-body-sm text-on-surface-variant">${icon("progress_activity", "spin")}
      Working out the equilibria, the bifurcation conditions and the parameter plane… (a few seconds)</div>`;
    return;
  }
  if (r.status === "invalid") { box.innerHTML = errorRow(r.error || "Not a valid system yet."); return; }
  const look = r.look;
  if (look.error) {
    box.innerHTML = errorRow(look.error, (look.details || []).join("\n\n")) +
      `<button class="btn-secondary mt-2" data-retry>Try again</button>`;
    $("[data-retry]", box).onclick = () => opts.onRetry && opts.onRetry();
    return;
  }
  const names = look.names || sys.names || {};
  const sug = suggestion(look);
  const w = opts.where || "x";
  const warn = [...(r.warnings || []), ...((look.plane || {}).thin || []).map((t) => `Thin region: <b>${esc(t)}</b> covers less than 3% of the box, so few training samples land there; balanced sampling on the Train page fixes that.`),
    ...(look.defaults || []).map((f) => esc(f.text)), ...(look.notes || []).map((n) => esc(n))];
  const params = Object.keys(sys.params || {});
  const rows = params.map((p) => {
    const inPair = sug.pair.includes(p);
    const sv = inPair && p in sug.values ? sug.values[p] : null;
    return `<tr><td data-tex="${esc(N(names, p))}"></td><td class="font-mono" data-tex="${esc(texNum(sys.params[p]))}"></td>
      <td>${sv !== null ? `<span data-tex="${esc(texNum(sv))}"></span>` : `<span class="text-on-surface-variant">–</span>`}</td>
      <td>${inPair && sug.box[p] ? `<span data-tex="${esc(`[${texNum(sug.box[p][0])},\\, ${texNum(sug.box[p][1])}]`)}"></span>` : `<span class="text-on-surface-variant">fixed</span>`}</td>
      <td class="text-body-sm text-on-surface-variant max-w-[340px]">${esc(inPair ? sug.reason[p] || "" : "kept fixed: the plane uses the two parameters with the organising points")}</td></tr>`;
  }).join("");
  const pl = look.plane || {};
  const ai = opts.draft ? "" : `<div id="ai-${w}" class="mt-4"></div>`;
  const cd = pl.codim2 || [];
  const top = cd[0];
  const regionBox = Object.entries(sug.region).map(([k, v]) => `${N(names, k)} \\in [${texNum(v[0])},\\, ${texNum(v[1])}]`);
  const rangeBox = Object.entries(sug.box).map(([p, v]) => `${N(names, p)} \\in [${texNum(v[0])},\\, ${texNum(v[1])}]`);
  const mp = pl.map;
  const legend = mp ? mp.legend.map((lab, i) => `<span class="inline-flex items-center gap-1.5 text-label-sm text-on-surface-variant"><span class="w-3 h-3 rounded-sm" style="background:${regionColor(i, 0.55)}"></span>${esc(lab)} (${(100 * mp.fractions[i]).toFixed(1)}%)</span>`).join("") : "";
  box.innerHTML = `
  <div class="flex flex-col gap-4 fade-in">
    <div class="grid grid-cols-1 xl:grid-cols-[300px_1fr] gap-4">
      <div class="card p-5 flex flex-col gap-4">
        <div class="flex items-start justify-between gap-2"><span class="label">Suggested set-up</span>
          ${top ? `<span class="badge bg-primary-fixed/70 text-on-primary-fixed whitespace-nowrap">${esc(CODIM2_LABEL[top.kind] ? `Codim-2 ${CODIM2_LABEL[top.kind]}` : top.kind)}</span>` : ""}</div>
        <p class="text-body-sm text-on-surface-variant">${top ? `Recommended parameter box and state region, centred on the ${esc(top.kind)} point so every nearby bifurcation is inside.`
          : "Recommended parameter box and state region, set by the critical values of the parameters."}</p>
        ${regionBox.length || rangeBox.length ? `<div class="rounded-lg bg-surface-container-low px-4 py-3 flex flex-col gap-1.5 text-[14px]">
          ${[...regionBox, ...rangeBox].map((t) => `<div data-tex="${esc(t)}"></div>`).join("")}
          ${sug.dt ? `<div class="text-label-sm text-on-surface-variant mt-1">time step <span data-tex="${esc(`\\Delta t \\approx ${texNum(sug.dt)}`)}"></span></div>` : ""}</div>` : ""}
        <div class="flex flex-col gap-2 mt-auto">
          ${opts.onApplyBox && Object.keys(sug.box).length ? `<button class="btn-primary justify-center" data-apply-box>Use suggested ranges and region</button>` : ""}
          ${opts.onApplyValues && Object.keys(sug.values).length ? `<button class="btn-secondary justify-center" data-apply-values>Use suggested values</button>` : ""}</div>
      </div>
      ${mp ? `<div class="plot-card rounded-xl border border-border-subtle p-4 flex flex-col gap-2">
        <div class="flex items-start justify-between gap-3"><div class="flex flex-col gap-1">
          <span class="text-title-md">${pl.pair.length === 2 ? "2D parameter plane" : "Parameter line"} <span data-tex="${esc(`(${pl.pair.map((p) => N(names, p)).join(",\\,")})`)}"></span></span>
          <div class="flex flex-wrap items-center gap-4 text-label-sm text-on-surface-variant">
            <span class="inline-flex items-center gap-1.5"><svg width="18" height="6"><line x1="0" y1="3" x2="18" y2="3" stroke="#1b1c19" stroke-width="2"/></svg>Fold</span>
            <span class="inline-flex items-center gap-1.5"><svg width="18" height="6"><line x1="0" y1="3" x2="18" y2="3" stroke="#1b1c19" stroke-width="2" stroke-dasharray="4 3"/></svg>Hopf</span>
            <span class="inline-flex items-center gap-1.5"><svg width="10" height="10"><circle cx="5" cy="5" r="4" fill="#fff" stroke="#1b1c19" stroke-width="1.6"/></svg>Current values</span>
            <span class="inline-flex items-center gap-1.5"><svg width="16" height="10"><rect x="1" y="1" width="14" height="8" fill="none" stroke="#57606A" stroke-dasharray="2 2"/></svg>Current ranges</span></div></div>
          ${menuButton(`plane-${w}`)}</div>
        <div id="plane-${w}" style="height:${pl.pair.length === 2 ? 360 : 160}px"></div>
        <div class="flex flex-wrap gap-x-4 gap-y-1.5">${legend}</div>
        <div class="font-mono text-mono-data text-on-surface-variant">Current: (${pl.pair.map((p) => num(sys.params[p])).join(", ")})</div>
      </div>` : `<div class="card p-5 text-body-sm text-on-surface-variant">No parameter plane: the system has no parameter to vary.</div>`}
    </div>
    ${warn.length ? `<div class="flex flex-col gap-2">${warn.map((x) => warnRow(x)).join("")}</div>` : ""}
    <details class="card px-5 py-3"><summary class="cursor-pointer text-label-md text-primary">Each parameter: suggested value, range and why · organising points</summary>
      <div class="pt-3 flex flex-col gap-4"><div class="overflow-x-auto"><table class="tbl"><thead><tr><th>Parameter</th><th>Value now</th><th>Suggested value</th><th>Suggested range</th><th>Why</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${sug.valuesReason ? `<p class="text-label-sm text-on-surface-variant">Suggested values: ${esc(sug.valuesReason)}.</p>` : ""}
      ${cd.length ? `<div class="grid grid-cols-1 lg:grid-cols-2 gap-3">${cd.map((o) => `<div class="rounded-lg bg-surface-container-low p-3 flex flex-col gap-0.5"><div class="flex items-center gap-2"><b class="text-label-md">${esc(o.kind)}</b>${badge(o.source)}</div>
          <div data-tex="${esc(pl.pair.map((p) => texEq(names, p, o[p])).join(",\\quad "))}"></div><div class="text-label-sm text-on-surface-variant">${esc(o.why)}</div></div>`).join("")}</div>` : ""}
      <p class="text-label-sm text-on-surface-variant">Computed in ${esc(look.seconds ?? "?")} s from the equations. Each fact says where it comes from: ${badge("exact")} closed form, ${badge("normal form")}, ${badge("numerical")}. Limit cycles are computed on the Analyse page.</p></div></details>
    <div class="card p-4">
      <div class="flex flex-wrap gap-2 mb-3" data-tabs>
        ${["Equilibria and stability", "Bifurcation conditions", "Critical values", "Structure and scaling", "Bounded? Timescales"].map((t, i) =>
          `<button class="${TABCLS(i === 0)}" data-tab="${i}">${t}</button>`).join("")}</div>
      <div data-panels>
        <div data-panel="0">${(look.equilibria || []).map((f) => factRow(f, names)).join("")}${(look.stability || []).map((f) => factRow(f, names)).join("")}
          ${(look.at_values || []).length ? `<div class="mt-3"><div class="text-label-md mb-1">At the current values</div><table class="tbl"><thead><tr>${(sys.states || []).map((s) => `<th data-tex="${esc(N(names, s))}"></th>`).join("")}<th>Type</th></tr></thead>
          <tbody>${look.at_values.map((e) => `<tr>${e.x.map((v) => `<td class="font-mono">${num(v)}</td>`).join("")}<td>${esc(e.kind)}</td></tr>`).join("")}</tbody></table></div>` : ""}</div>
        <div data-panel="1" class="hidden">${(look.conditions || []).map((f) => factRow(f, names)).join("") || `<p class="text-body-sm text-on-surface-variant">No closed form.</p>`}</div>
        <div data-panel="2" class="hidden">${(look.critical || []).length ? `<table class="tbl"><thead><tr><th>Parameter value</th><th>Bifurcation</th><th>Condition</th><th>From</th></tr></thead><tbody>
          ${look.critical.map((c) => `<tr><td data-tex="${esc(texEq(names, c.param, c.value))}"></td><td>${esc(c.kind)}</td><td class="text-body-sm text-on-surface-variant">${esc(c.condition)}</td><td>${badge(c.source)}</td></tr>`).join("")}</tbody></table>`
          : `<p class="text-body-sm text-on-surface-variant">No critical values in closed form; see the numerical map above.</p>`}</div>
        <div data-panel="3" class="hidden">${[...((look.reading || {}).facts || []), ...(look.structure || []), ...((look.scaling || {}).facts || [])].map((f) => factRow(f, names)).join("")}</div>
        <div data-panel="4" class="hidden">${[...(look.boundedness || []), ...(look.timescales || [])].map((f) => factRow(f, names)).join("")}</div>
      </div></div>
    ${ai}
  </div>`;
  $$("[data-tab]", box).forEach((b) => (b.onclick = () => {
    $$("[data-tab]", box).forEach((x) => (x.className = TABCLS(x === b)));
    $$("[data-panel]", box).forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== b.dataset.tab));
  }));
  const ab = $("[data-apply-box]", box), av = $("[data-apply-values]", box);
  if (ab) ab.onclick = () => opts.onApplyBox(sug);
  if (av) av.onclick = () => opts.onApplyValues(sug);
  typeset(box);
  if (pl.map) {
    const div = $(`#plane-${w}`, box);
    planePlot(div, look, sys, false, { htmlLegend: true });
    plotDownloads(div, `${sys.name || "system"}_parameter_plane`).then((items) => bindMenu(box, `plane-${w}`, items));
  }
  if (!opts.draft) renderAI($(`#ai-${w}`, box), sys, look, opts);
}

// The language model's reading, marked for confirmation
export async function renderAI(box, sys, look, opts = {}) {
  if (!box) return;
  let r;
  try { r = await api.post("/api/look/ai", opts.aiRetry ? { retry: true } : {}); } catch (e) { r = { status: "failed", error: e.message }; }
  const head = `<div class="flex items-center gap-2 mb-2"><span class="text-title-md">From the AI</span><span class="badge-grey">please confirm</span></div>`;
  if (r.status === "running" || r.status === "waiting") {
    box.innerHTML = `<div class="card p-4">${head}<p class="text-body-sm text-on-surface-variant flex items-center gap-2">${icon("progress_activity", "spin")} The assistant is reading the system…</p></div>`;
    setTimeout(() => box.isConnected && renderAI(box, sys, look), 3000);
    return;
  }
  if (r.status === "off") {
    box.innerHTML = `<div class="card p-4">${head}<p class="text-body-sm text-on-surface-variant">Automatic AI reading is off (assistant settings). Everything above is computed without it.</p></div>`;
    return;
  }
  const ai = r.ai || {};
  const rec = ai.recognition;
  if (!rec) {
    const err = (ai.errors || [r.error || ""]).join(" ");
    const msg = /llama-server/.test(err) ? "Ollama is installed but broken on this computer (its llama-server program is missing), so the AI reading is skipped. Reinstall Ollama from ollama.com, then press Try again."
      : /reach|refused|URLError/i.test(err) ? "The language model is not running. Start Ollama, then press Try again." : `No AI reading: ${err.slice(0, 200)}`;
    box.innerHTML = `<div class="card p-4">${head}<p class="text-body-sm text-on-surface-variant">${esc(msg)} Everything above is computed without it.</p>
      <button class="btn-secondary mt-2" data-ai-retry>Try again</button></div>`;
    $("[data-ai-retry]", box).onclick = () => renderAI(box, sys, look, { ...opts, aiRetry: true });
    return;
  }
  const names = look.names || {};
  const prow = Object.entries(rec.parameters || {});
  box.innerHTML = `<div class="card p-4">${head}
    <p class="text-body-sm mb-2">Looks like <b>${esc(rec.model)}</b>${rec.field ? ` (${esc(rec.field)})` : ""} · confidence ${esc(rec.confidence)} · <span class="text-on-surface-variant">${esc(ai.model || "")}</span></p>
    <table class="tbl"><thead><tr><th>Name</th><th>Meaning</th><th>Sign</th><th>Typical value</th></tr></thead><tbody>
    ${Object.entries(rec.states || {}).map(([s, m]) => `<tr><td data-tex="${esc(N(names, s))}"></td><td>${esc(m)}</td><td></td><td></td></tr>`).join("")}
    ${prow.map(([p, d]) => `<tr><td data-tex="${esc(N(names, p))}"></td><td>${esc(d.meaning)}</td><td>${esc(d.sign)}</td><td>${d.typical == null ? "" : `<span data-tex="${esc(texNum(d.typical))}"></span>`}</td></tr>`).join("")}</tbody></table>
    <p class="text-label-sm text-on-surface-variant mt-2">The model's suggestions, not computed. Signs restrict the suggested ranges; typical values replace the parameter values. Nothing changes until you press a button.</p>
    <div class="flex gap-2 mt-3"><button class="btn-secondary" data-signs>Use these signs</button><button class="btn-secondary" data-typical>Use the typical values</button></div></div>`;
  typeset(box);
  $("[data-signs]", box).onclick = async () => {
    const signs = Object.fromEntries(prow.filter(([, d]) => d.sign !== "any").map(([p, d]) => [p, d.sign]));
    await api.post("/api/system/signs", { signs });
    opts.onChanged && opts.onChanged();
  };
  $("[data-typical]", box).onclick = async () => {
    const vals = Object.fromEntries(prow.filter(([, d]) => d.typical != null).map(([p, d]) => [p, d.typical]));
    await api.post("/api/system/update", { params: vals });
    opts.onChanged && opts.onChanged();
  };
}
