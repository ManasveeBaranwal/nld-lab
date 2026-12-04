// Small helpers shared by every page: API calls, maths typesetting, formatting, plots, menus, toasts.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ------------------------------------------------------------------ API
async function handle(r) {
  if (!r.ok) {
    let msg = `${r.status}`;
    try { const j = await r.json(); msg = j.detail || JSON.stringify(j); } catch { msg = await r.text().catch(() => msg); }
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("application/json") ? r.json() : r;
}
// every request that changes something carries this header: the server refuses those without it, so another
// website open in the same browser cannot press NLD-Lab's buttons (see request_refusal in web/server.py)
export const OWN = { "X-NLDLab": "1" };
const JSONH = { "Content-Type": "application/json", ...OWN };
export const api = {
  get: (u) => fetch(u).then(handle),
  post: (u, body = {}) => fetch(u, { method: "POST", headers: JSONH, body: JSON.stringify(body) }).then(handle),
  patch: (u, body = {}) => fetch(u, { method: "PATCH", headers: JSONH, body: JSON.stringify(body) }).then(handle),
  del: (u) => fetch(u, { method: "DELETE", headers: OWN }).then(handle),
  form: (u, fd) => fetch(u, { method: "POST", headers: OWN, body: fd }).then(handle),
  async stream(u, body, onChunk, signal) {
    const r = await fetch(u, { method: "POST", headers: JSONH, body: JSON.stringify(body), signal });
    if (!r.ok) throw new Error(await r.text());
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      onChunk(dec.decode(value, { stream: true }));
    }
  },
};

// ------------------------------------------------------------------ maths
export function tex(src, display = false) {
  if (src == null || src === "") return "";
  try {
    return window.katex.renderToString(String(src), { throwOnError: false, displayMode: display, strict: "ignore", output: "html" });
  } catch {
    return `<code>${esc(src)}</code>`;
  }
}
// Typeset every element with data-tex="..." inside root
export function typeset(root = document) {
  $$("[data-tex]", root).forEach((el) => {
    el.innerHTML = tex(el.getAttribute("data-tex"), el.hasAttribute("data-display"));
  });
}
export const N = (names, k) => (names && names[k]) || k;  // LaTeX name of a symbol
export function num(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (typeof v !== "number") return String(v);
  if (Math.abs(v) < 1e-12) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2).replace("e+", "e");
  return String(+v.toPrecision(d));
}
export function texNum(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "\\text{–}";
  if (Math.abs(v) < 1e-12) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) {
    const [m, e] = v.toExponential(2).split("e");
    return `${m} \\times 10^{${parseInt(e, 10)}}`;
  }
  return String(+v.toPrecision(d));
}
export const texRange = (names, p, r) => `${N(names, p)} \\in [${texNum(r[0])},\\, ${texNum(r[1])}]`;
export const texEq = (names, p, v) => `${N(names, p)} = ${texNum(v)}`;

// ------------------------------------------------------------------ small UI pieces
export function toast(msg, kind = "info") {
  const box = $("#toasts");
  const el = document.createElement("div");
  const color = kind === "error" ? "border-status-coral/50" : kind === "ok" ? "border-status-sage/50" : "border-border-subtle";
  el.className = `fade-in card ${color} px-4 py-3 text-body-sm text-on-surface shadow-lg max-w-sm`;
  el.innerHTML = esc(msg);
  box.appendChild(el);
  setTimeout(() => el.remove(), kind === "error" ? 7000 : 3500);
}
export function icon(name, cls = "text-[18px]") {
  return `<span class="material-symbols-outlined ${cls}">${name}</span>`;
}
export const badge = (source) => {
  const s = String(source || "");
  if (s.startsWith("exact")) return `<span class="badge-exact">exact</span>`;
  if (s.includes("normal")) return `<span class="badge-normal">normal form</span>`;
  if (s.includes("numer")) return `<span class="badge-numerical">numerical</span>`;
  return s ? `<span class="badge-grey">${esc(s)}</span>` : "";
};
export function statusDot(state) {
  const c = { done: "bg-status-sage", current: "bg-status-sage", running: "bg-status-amber", starting: "bg-status-amber",
    outdated: "bg-status-amber", failed: "bg-status-coral", none: "bg-outline-variant" }[state] || "bg-outline-variant";
  return `<span class="dot ${c}"></span>`;
}
export function pageHeader({ title, purpose, needs, produces, next, crumb, context }) {
  return `<section class="flex flex-col gap-3 mb-8">
    ${crumb ? `<div class="text-label-md tracking-[0.08em] uppercase text-primary font-mono">${esc(crumb)}</div>` : ""}
    <div class="flex items-start justify-between gap-6"><div class="flex flex-col gap-1 min-w-0"><h1 class="text-headline-lg text-on-surface">${esc(title)}</h1>
      <p class="text-body-md text-on-surface-variant">${esc(purpose)}</p></div>
      ${context ? `<div class="text-label-md text-on-surface-variant font-mono whitespace-nowrap pt-2">${context}</div>` : ""}</div>
    <div class="flex flex-wrap items-center gap-2">
      ${needs ? `<span class="chip"><b class="text-on-surface font-semibold">Needs</b> ${esc(needs)}</span>` : ""}
      ${produces ? `<span class="chip"><b class="text-on-surface font-semibold">Produces</b> ${esc(produces)}</span>` : ""}
      ${next ? `<a href="#/${next[0]}" class="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-primary-fixed text-on-primary-fixed text-label-sm hover:opacity-90">Next <b>${esc(next[1])} →</b></a>` : ""}
    </div></section>`;
}
/** The system and its current values, typeset, for the top-right of a page header. */
export function systemContext(s, extra = "") {
  if (!s) return "";
  const parts = Object.keys(s.params).map((p) => {
    const r = (s.param_ranges || {})[p];
    return r ? `${N(s.names, p)} \\in [${texNum(r[0])},\\, ${texNum(r[1])}]` : `${N(s.names, p)} = ${texNum(s.params[p])}`;
  });
  return `<span class="font-sans">${esc(s.name)}</span>${parts.length ? ` · <span data-tex="${esc(parts.join(",\\ "))}"></span>` : ""}${extra ? ` · ${extra}` : ""}`;
}
export function sectionTitle(n, title, right = "", sub = "") {
  return `<div class="flex items-center justify-between gap-3 mb-3"><div class="flex items-center gap-3">
    ${n ? `<span class="section-num">${n}</span>` : ""}<h2 class="text-headline-sm text-on-surface">${esc(title)}</h2></div>
    <div class="flex items-center gap-3">${sub ? `<span class="text-label-sm text-on-surface-variant">${sub}</span>` : ""}${right}</div></div>`;
}
export function warnRow(text, action = "") {
  return `<div class="flex items-start gap-2 px-3 py-2 rounded-lg bg-warn-surface text-body-sm text-on-surface">
    ${icon("warning", "text-[18px] text-status-amber mt-0.5")}<div class="flex-1">${text}</div>${action}</div>`;
}
export function errorRow(text, details = "") {
  return `<div class="flex flex-col gap-1 px-3 py-2 rounded-lg bg-error-container/60 text-body-sm text-on-error-container">
    <div class="flex items-start gap-2">${icon("error", "text-[18px] mt-0.5")}<div class="flex-1">${esc(text)}</div></div>
    ${details ? `<details class="text-label-sm"><summary class="cursor-pointer">Details</summary><pre class="whitespace-pre-wrap font-mono mt-1">${esc(details)}</pre></details>` : ""}</div>`;
}
export function emptyState(iconName, title, text, action = "") {
  return `<div class="card p-10 flex flex-col items-center text-center gap-3">
    <div class="w-12 h-12 rounded-full bg-primary-fixed flex items-center justify-center text-primary">${icon(iconName, "text-[26px]")}</div>
    <div class="text-title-md text-on-surface">${esc(title)}</div><p class="text-body-sm text-on-surface-variant max-w-md">${esc(text)}</p>${action}</div>`;
}
export function info(text) {
  return `<span class="material-symbols-outlined text-[15px] text-on-surface-variant cursor-help align-middle" title="${esc(text)}">info</span>`;
}

// A download menu: items [{label, run}] or groups
export function menuButton(id, label = "Download", iconName = "download") {
  return `<div class="relative inline-block" data-menu="${id}">
    <button class="btn-secondary !py-1.5 !px-2.5" data-menu-btn>${icon(iconName, "text-[16px]")}<span>${esc(label)}</span>${icon("expand_more", "text-[16px]")}</button>
    <div class="hidden absolute right-0 mt-1 z-30 card shadow-lg py-1 min-w-[190px]" data-menu-list></div></div>`;
}
export function bindMenu(root, id, items) {
  const m = $(`[data-menu="${id}"]`, root);
  if (!m) return;
  const list = $("[data-menu-list]", m);
  list.innerHTML = items.map((it, i) => it.group
    ? `<div class="px-3 pt-2 pb-1 text-label-sm text-on-surface-variant uppercase">${esc(it.group)}</div>`
    : `<button class="w-full text-left px-3 py-1.5 text-body-sm hover:bg-surface-container-low" data-i="${i}">${esc(it.label)}</button>`).join("");
  $("[data-menu-btn]", m).onclick = (e) => { e.stopPropagation(); $$("[data-menu-list]").forEach((x) => x !== list && x.classList.add("hidden")); list.classList.toggle("hidden"); };
  $$("button[data-i]", list).forEach((b) => (b.onclick = async () => {
    list.classList.add("hidden");
    try { await items[+b.dataset.i].run(); } catch (err) { toast(err.message, "error"); }
  }));
}
document.addEventListener("click", () => $$("[data-menu-list]").forEach((x) => x.classList.add("hidden")));

export function downloadBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
export function downloadUrl(url, name = "") {
  const a = document.createElement("a");
  a.href = url;
  if (name) a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}
export function csv(rows) {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  const q = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [cols.join(","), ...rows.map((r) => cols.map((c) => q(r[c])).join(","))].join("\n");
}

// ------------------------------------------------------------------ plots (always on white)
export const COLORS = {
  stable: "#0F766E", unstable: "#0F766E", cycle: "#B45309", ink: "#1F2328", muted: "#57606A", grid: "#ECE9E2",
  regions: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  series: ["#0F766E", "#B45309", "#2563EB", "#9333EA", "#C2410C", "#4D7C5B", "#DB2777", "#0891B2"],
};
export function baseLayout(extra = {}) {
  return {
    paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
    font: { family: "Inter, system-ui, sans-serif", size: 12, color: COLORS.ink },
    margin: { l: 58, r: 18, t: 18, b: 48 },
    xaxis: { gridcolor: COLORS.grid, zeroline: false, linecolor: "#cfcac0", ticks: "outside", tickcolor: "#cfcac0" },
    yaxis: { gridcolor: COLORS.grid, zeroline: false, linecolor: "#cfcac0", ticks: "outside", tickcolor: "#cfcac0" },
    legend: { bgcolor: "rgba(255,255,255,0.85)", bordercolor: "#e5e1d8", borderwidth: 1, font: { size: 11 } },
    hoverlabel: { bgcolor: "#ffffff", bordercolor: "#cfcac0", font: { family: "Inter", size: 12, color: COLORS.ink } },
    ...extra,
  };
}
export const plotConfig = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "toggleSpikelines"],
  toImageButtonOptions: { format: "png", scale: 2 } };

/** The figure items of a download menu: PNG, SVG, PDF and an interactive HTML file that works offline. */
export function figureItems(div, name, title = name) {
  const d = () => (typeof div === "function" ? div() : div);
  return [
    { label: "PNG (high resolution)", run: () => window.Plotly.downloadImage(d(), { format: "png", filename: name, scale: 3 }) },
    { label: "SVG (vector)", run: () => window.Plotly.downloadImage(d(), { format: "svg", filename: name }) },
    { label: "PDF", run: async () => downloadBlob(await plotPdf(d()), `${name}.pdf`) },
    { label: "Interactive HTML", run: async () => downloadBlob(new Blob([await interactiveHtml(d(), title)], { type: "text/html" }), `${name}.html`) },
  ];
}
export async function plotDownloads(div, name, extraRows = null) {
  return [
    { group: "Figure" }, ...figureItems(div, name),
    ...(extraRows ? [{ group: "Data" }, { label: "CSV", run: () => downloadBlob(new Blob([csv(extraRows())], { type: "text/csv" }), `${name}.csv`) }] : []),
  ];
}
let plotlySrc = null;
/** A standalone HTML page with the figure; Plotly is embedded so the file stays zoomable offline. */
export async function interactiveHtml(div, title) {
  const data = JSON.stringify(div.data).replace(/</g, "\\u003c");
  const layout = JSON.stringify(div.layout).replace(/</g, "\\u003c");
  if (!plotlySrc) plotlySrc = await fetch("/static/vendor/plotly.min.js").then((r) => r.text());
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${esc(title)}</title>
<script>${plotlySrc.replace(/<\/script/gi, "<\\/script")}</script></head>
<body style="margin:0;font-family:Inter,system-ui,sans-serif;background:#fff"><div id="p" style="width:100vw;height:100vh"></div>
<script>Plotly.newPlot("p", ${data}, Object.assign(${layout}, {autosize:true}), {responsive:true, displaylogo:false});</script>
<p style="position:fixed;bottom:4px;right:8px;font-size:11px;color:#888">NLD-Lab · ${esc(title)}</p></body></html>`;
}
/** A one-page PDF of a Plotly figure (the figure as a 3× resolution image, page size = figure size). */
export async function plotPdf(div) {
  const w = div.clientWidth || 800, h = div.clientHeight || 500, scale = 3;
  const url = await window.Plotly.toImage(div, { format: "jpeg", width: w, height: h, scale });
  const jpg = Uint8Array.from(atob(url.split(",")[1]), (c) => c.charCodeAt(0));
  const W = Math.round(w * scale), H = Math.round(h * scale);
  const pw = (w * 0.75).toFixed(2), ph = (h * 0.75).toFixed(2);       // CSS px → pt
  const enc = new TextEncoder();
  const content = `q ${pw} 0 0 ${ph} 0 0 cm /Im0 Do Q`;
  const objs = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pw} ${ph}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`,
    [`<< /Type /XObject /Subtype /Image /Width ${W} /Height ${H} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpg.length} >>\nstream\n`, jpg, "\nendstream"],
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
  ];
  const parts = [enc.encode("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")];
  let pos = parts[0].length;
  const offs = [];
  objs.forEach((o, i) => {
    offs.push(pos);
    for (const piece of [`${i + 1} 0 obj\n`, ...(Array.isArray(o) ? o : [o]), "\nendobj\n"]) {
      const b = typeof piece === "string" ? enc.encode(piece) : piece;
      parts.push(b);
      pos += b.length;
    }
  });
  const xref = `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offs.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("")}`
    + `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${pos}\n%%EOF\n`;
  parts.push(enc.encode(xref));
  return new Blob(parts, { type: "application/pdf" });
}

// Simple markdown for chat replies (escaped), with $...$ and \(...\) maths typeset
export function md(src) {
  let s = esc(src || "");
  const blocks = [];
  s = s.replace(/```([\s\S]*?)```/g, (_, code) => { blocks.push(`<pre>${code.replace(/^\w*\n/, "")}</pre>`); return `\u0000${blocks.length - 1}\u0000`; });
  const maths = [];
  const keepMath = (t, display) => { maths.push(tex(t.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">"), display)); return `\u0001${maths.length - 1}\u0001`; };
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => keepMath(t, true)).replace(/\\\[([\s\S]+?)\\\]/g, (_, t) => keepMath(t, true))
    .replace(/\$([^$\n]+?)\$/g, (_, t) => keepMath(t, false)).replace(/\\\(([\s\S]+?)\\\)/g, (_, t) => keepMath(t, false));
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<i>$2</i>");
  const lines = s.split("\n");
  let out = "", list = null;
  for (const line of lines) {
    const ul = line.match(/^\s*[-*] (.*)/), ol = line.match(/^\s*\d+[.)] (.*)/), h = line.match(/^#{1,3} (.*)/);
    if (ul || ol) {
      const t = ul ? "ul" : "ol";
      if (list !== t) { if (list) out += `</${list}>`; out += `<${t}>`; list = t; }
      out += `<li>${(ul || ol)[1]}</li>`;
      continue;
    }
    if (list) { out += `</${list}>`; list = null; }
    if (h) out += `<h3>${h[1]}</h3>`;
    else if (line.trim()) out += `<p>${line}</p>`;
  }
  if (list) out += `</${list}>`;
  return out.replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[+i]).replace(/\u0001(\d+)\u0001/g, (_, i) => maths[+i]);
}

export function debounce(fn, ms = 400) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
