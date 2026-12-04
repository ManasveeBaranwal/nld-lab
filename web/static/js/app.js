// The shell: top bar, left system panel, page router, job polling, day/night.
import { $, $$, api, esc, icon, num, statusDot, tex, texRange, texEq, N, toast, typeset } from "./util.js";
import * as assistant from "./assistant.js";

const PAGES = [
  ["system", "System"], ["analyse", "Analyse"], ["train", "Train"], ["compare", "Compare"],
  ["share", "Share"], ["projects", "Projects"], ["library", "Library"],
];
const loaders = {
  system: () => import("./pages/system.js"), analyse: () => import("./pages/analyse.js"),
  train: () => import("./pages/train.js"), compare: () => import("./pages/compare.js"),
  share: () => import("./pages/share.js"), projects: () => import("./pages/projects.js"),
  library: () => import("./pages/library.js"),
};

export const ctx = { state: null, page: "system", query: {}, look: null, listeners: new Set() };
export function onState(fn) { ctx.listeners.add(fn); return () => ctx.listeners.delete(fn); }

// ------------------------------------------------------------------ state
export async function refresh(full = true) {
  try {
    const st = await api.get("/api/state");
    const hadState = !!ctx.state;
    const changed = !ctx.state || ctx.state.project !== st.project || JSON.stringify(ctx.state.system) !== JSON.stringify(st.system);
    ctx.state = st;
    renderTop();
    if (changed || full) {
      renderLeft();
      loadLook();
    } else renderProgress();
    ctx.listeners.forEach((fn) => { try { fn(st, changed); } catch (e) { console.error(e); } });
    if (changed && hadState && !ctx.holdRoute) route(false);
    return { st, changed };
  } catch (e) {
    console.error(e);
  }
}

// ------------------------------------------------------------------ top bar
function renderTop() {
  const st = ctx.state;
  $("#project-name").textContent = st.project;
  $("#gpu").textContent = st.gpu.startsWith("CPU") || st.gpu.startsWith("PyTorch") ? st.gpu : `GPU · ${st.gpu.replace("NVIDIA GeForce ", "")}`;
  $("#gpu-dot").className = `dot ${st.gpu.startsWith("CPU") || st.gpu.startsWith("PyTorch") ? "bg-status-amber" : "bg-status-sage"}`;
  $("#jobs-count").textContent = st.jobs_running ? `${st.jobs_running} running` : "no jobs running";
  $("#jobs-dot").className = `dot ${st.jobs_running ? "bg-status-amber" : "bg-outline-variant"}`;
  const pr = st.progress;
  const dot = { analyse: pr.analysis === "current" ? "current" : pr.analysis === "outdated" ? "outdated" : "none",
    train: pr.models ? "done" : "none", compare: pr.scorecards ? "done" : "none" };
  $("#tabs").innerHTML = PAGES.map(([k, label]) => {
    const active = ctx.page === k;
    const d = dot[k] ? `<span class="ml-1.5 ${active ? "opacity-90" : ""}">${statusDot(dot[k])}</span>` : "";
    return `<a href="#/${k}" class="flex items-center px-2.5 py-1.5 rounded-lg text-label-md ${active
      ? "bg-primary text-on-primary font-semibold" : "text-on-surface-variant hover:bg-surface-container-high hover:text-on-surface"}">${label}${d}</a>`;
  }).join("");
}

$("#project-btn").onclick = async (e) => {
  e.stopPropagation();
  const box = $("#project-list");
  if (!box.classList.contains("hidden")) return box.classList.add("hidden");
  const names = ctx.state?.projects || [];
  box.innerHTML = `<div class="px-3 pt-2 pb-1 text-label-sm text-on-surface-variant uppercase">Projects</div>` +
    names.map((n) => `<button class="w-full text-left px-3 py-1.5 text-body-sm hover:bg-surface-container-low flex items-center justify-between" data-p="${esc(n)}">
      <span class="truncate">${esc(n)}</span>${n === ctx.state.project ? icon("check", "text-[16px] text-primary") : ""}</button>`).join("") +
    `<div class="border-t border-border-subtle mt-1 pt-1"><a href="#/projects" class="block px-3 py-1.5 text-body-sm text-primary hover:bg-surface-container-low">All projects, export and import</a></div>`;
  box.classList.remove("hidden");
  $$("button[data-p]", box).forEach((b) => (b.onclick = async () => {
    box.classList.add("hidden");
    await api.post("/api/projects/open", { name: b.dataset.p });
    await refresh(true);
    route();
  }));
};
document.addEventListener("click", () => $("#project-list").classList.add("hidden"));

$("#theme-btn").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  try { localStorage.setItem("nldlab-theme", dark ? "dark" : "light"); } catch {}
  $("#theme-icon").textContent = dark ? "light_mode" : "dark_mode";
};
$("#theme-icon").textContent = document.documentElement.classList.contains("dark") ? "light_mode" : "dark_mode";

// ------------------------------------------------------------------ jobs drawer
$("#jobs-btn").onclick = async (e) => {
  e.stopPropagation();
  const d = $("#jobs-drawer");
  if (!d.classList.contains("hidden")) return d.classList.add("hidden");
  d.classList.remove("hidden");
  renderJobs();
};
document.addEventListener("click", (e) => { if (!e.target.closest("#jobs-drawer")) $("#jobs-drawer").classList.add("hidden"); });

const KIND_NAME = { sindy: "SINDy", bifnet: "BifNet", bifnet_plain: "BifNet (no knowledge)", euler_map: "Euler map", mlp_map: "MLP map", neural_ode: "Neural ODE", esn: "Reservoir" };
export function kindName(k) { return KIND_NAME[k] || k; }
function elapsed(j) {
  if (!j.started) return "";
  const t0 = Date.parse(j.started), t1 = j.finished ? Date.parse(j.finished) : Date.now();
  const s = Math.max(0, Math.round((t1 - t0) / 1000));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`;
}
export function jobRow(j, { stop = true } = {}) {
  const pct = Math.round(100 * (j.progress || 0));
  const running = j.state === "running" || j.state === "starting";
  const live = j.live || {};
  const r = j.results || {};
  let title, sub;
  if (j.kind === "train") {
    const tag = r.tag ? ` <span class="text-on-surface-variant font-normal">(${esc(String(r.tag).replace(/^.*-(\d{8}-\d{4})$/, "$1"))})</span>` : "";
    if (running && live.model) {
      title = `${esc(kindName(live.model.replace(/_\d+$/, "")))} · seed ${live.seed ?? 0}${tag}`;
      sub = live.epoch ? `Model ${live.index} of ${live.total} · epoch ${live.epoch} / ${live.epochs} · val loss ${(+live.val).toExponential(2)}` : esc(j.step || "");
    } else {
      title = `Training run${tag}`;
      sub = running ? esc(j.step || "starting") : j.state === "done" ? `Completed · ${(r.run_ids || []).length} model${(r.run_ids || []).length === 1 ? "" : "s"} saved to the Library` : esc(j.error || j.step || j.state);
    }
  } else if (j.kind === "experiment" || j.kind === "kuptsov") {
    title = `${j.kind === "experiment" ? "Experiments" : "Kuptsov reproduction"} <span class="text-on-surface-variant font-normal">· ${esc(j.label || "")}</span>`;
    sub = running && live.epoch ? `${esc(String(j.step || "").split(":")[0])} · ${esc(kindName(String(live.model || "").replace(/_\d+$/, "")))} seed ${live.seed ?? 0} · model ${live.index} of ${live.total} · epoch ${live.epoch} / ${live.epochs}`
      : j.state === "done" ? `Completed · report: ${esc(r.report || "")}` : esc(j.error || j.step || j.state);
  } else {
    const name = { analyse: "Comparison", system_analysis: "Analysis", firstlook: "First look", ai_look: "AI reading", crosscheck: "BifurcationKit check", autocheck: "AUTO-07p check" }[j.kind] || j.kind;
    title = `${name} <span class="text-on-surface-variant font-normal">· ${esc(j.label || "")}</span>`;
    sub = esc(j.error || j.step || j.state);
  }
  const action = running ? (stop ? `<button class="btn-ghost !py-1 !px-2.5 !text-status-coral bg-status-coral/10" data-stop="${esc(j.id)}">Stop</button>` : "")
    : j.kind === "train" && j.state === "done" ? `<a class="btn-ghost !py-1 !px-2" href="#/library">Inspect</a>`
    : j.kind === "analyse" && j.state === "done" ? `<a class="btn-ghost !py-1 !px-2" href="#/compare">Open</a>` : "";
  return `<div class="card p-4 flex flex-col gap-2.5" data-job="${esc(j.id)}">
    <div class="flex items-center gap-3">${statusDot(j.state)}<div class="flex-1 min-w-0">
      <div class="text-title-md text-on-surface truncate">${title}</div>
      <div class="text-body-sm text-on-surface-variant truncate">${sub}</div></div>
      <span class="font-mono text-mono-data text-on-surface-variant whitespace-nowrap">${elapsed(j)}${running ? " elapsed" : ""}</span>${action}</div>
    ${running ? `<div class="w-full h-1.5 rounded-full bg-surface-container-high overflow-hidden"><div class="h-full bg-primary transition-all" style="width:${pct}%"></div></div>` : ""}
    <details class="text-label-sm"><summary class="cursor-pointer text-on-surface-variant w-fit">Log</summary><pre class="font-mono whitespace-pre-wrap text-[11px] mt-1 max-h-48 overflow-y-auto scroll-quiet" data-log="${esc(j.id)}"></pre></details></div>`;
}
export function bindJobRows(root) {
  $$("[data-stop]", root).forEach((b) => (b.onclick = async () => {
    if (!confirm("Stop this job? Its partial results are kept, but it cannot be resumed.")) return;
    await api.post(`/api/jobs/${b.dataset.stop}/stop`);
    toast("Stopped");
    refresh(false);
  }));
  $$("details", root).forEach((d) => d.addEventListener("toggle", async () => {
    if (!d.open) return;
    const pre = $("[data-log]", d);
    pre.textContent = (await api.get(`/api/jobs/${pre.dataset.log}/log`)).log || "(empty)";
  }));
}
async function renderJobs() {
  const rows = (await api.get("/api/jobs")).filter((j) => !["firstlook", "ai_look"].includes(j.kind)).slice(0, 12);
  const d = $("#jobs-drawer");
  d.innerHTML = `<div class="flex items-center justify-between mb-2 px-1"><span class="text-title-md">Jobs</span>
    <span class="text-label-sm text-on-surface-variant">analysis, training and comparisons</span></div>
    <div class="flex flex-col gap-2">${rows.map((j) => jobRow(j)).join("") || `<p class="text-body-sm text-on-surface-variant p-2">No jobs yet.</p>`}</div>`;
  bindJobRows(d);
}

// ------------------------------------------------------------------ left panel: the system
export async function loadLook(retry = false) {
  try {
    const r = await api.post("/api/look", retry ? { retry: true } : {});
    ctx.look = r;
    renderLookLeft();
    ctx.listeners.forEach((fn) => { try { fn(ctx.state, false, "look"); } catch {} });
    if (r.status === "running") setTimeout(() => loadLook(), 2000);
  } catch (e) { console.error(e); }
}

function renderLeft() {
  const s = ctx.state.system;
  const names = s.names;
  const collapsed = document.body.dataset.left === "closed";
  $("#left").innerHTML = collapsed ? `<button class="m-2 w-8 h-8 rounded-lg flex items-center justify-center hover:bg-surface-container-high" id="left-open" title="Show the system">${icon("chevron_right")}</button>` : `
  <div class="p-4 flex flex-col gap-4">
    <div class="flex items-center justify-between"><span class="text-title-md text-on-surface">The system</span>
      <button id="left-close" class="w-7 h-7 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container-high" title="Hide">${icon("chevron_left")}</button></div>
    <div class="px-3 py-2 rounded-lg bg-surface-card border border-border-subtle eq-list flex flex-col gap-1 overflow-x-auto scroll-quiet">
      ${s.equations_tex.map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}</div>
    <div class="flex flex-col gap-1.5"><div class="text-label-sm text-on-surface-variant uppercase">Parameters</div>
      <div class="px-3 py-2 rounded-lg bg-surface-card border border-border-subtle flex flex-col gap-1.5">
      ${Object.entries(s.params).map(([p, v]) => `<div class="flex items-center justify-between gap-2 text-body-sm">
        <span data-tex="${esc(texEq(names, p, v))}"></span>
        <span class="text-on-surface-variant" data-tex="${esc(s.param_ranges[p] ? `[${s.param_ranges[p].map((x) => num(x, 3)).join(",\\,")}]` : "\\text{fixed}")}"></span></div>`).join("")}</div></div>
    ${Object.keys(s.region || {}).length ? `<div class="flex flex-col gap-1.5"><div class="text-label-sm text-on-surface-variant uppercase">State region</div>
      <div class="px-3 py-2 rounded-lg bg-surface-card border border-border-subtle flex flex-col gap-1 text-body-sm">
      ${Object.entries(s.region).map(([k, r]) => `<div data-tex="${esc(texRange(names, k, r))}"></div>`).join("")}</div></div>` : ""}
    <div class="flex flex-col gap-1.5"><div class="text-label-sm text-on-surface-variant uppercase">First look</div><div id="left-look" class="text-body-sm text-on-surface-variant"></div></div>
    <div class="flex flex-col gap-1.5"><div class="text-label-sm text-on-surface-variant uppercase">Parameter plane</div>
      <div id="left-plane" class="rounded-lg bg-white border border-border-subtle h-40 overflow-hidden"></div></div>
    <div class="flex flex-col gap-1.5 pt-1"><div class="text-label-sm text-on-surface-variant uppercase">Progress</div><div id="left-progress" class="flex flex-col gap-1"></div></div>
  </div>`;
  document.body.dataset.left = collapsed ? "closed" : "open";
  $("#middle").style.paddingLeft = collapsed ? "48px" : "280px";
  $("#left").style.width = collapsed ? "48px" : "280px";
  const close = $("#left-close"), open = $("#left-open");
  if (close) close.onclick = () => { document.body.dataset.left = "closed"; renderLeft(); };
  if (open) open.onclick = () => { document.body.dataset.left = "open"; renderLeft(); renderLookLeft(); };
  typeset($("#left"));
  renderProgress();
  renderLookLeft();
}

function renderProgress() {
  const box = $("#left-progress");
  if (!box) return;
  const pr = ctx.state.progress;
  const row = (label, state, text, href) => `<a href="#/${href}" class="flex items-center justify-between text-body-sm text-on-surface hover:text-primary">
    <span>${label} <span class="text-on-surface-variant">· ${text}</span></span>${statusDot(state)}</a>`;
  box.innerHTML = row("Analysis", pr.analysis, { none: "not run", current: "done", outdated: "out of date" }[pr.analysis], "analyse") +
    row("Models", pr.models ? "done" : "none", `${pr.models}`, "train") + row("Scorecards", pr.scorecards ? "done" : "none", `${pr.scorecards}`, "compare");
}

export function lookFacts(look, names) {
  const out = [];
  const eqs = (look.equilibria || []).filter((f) => f.label.startsWith("Equilibrium"));
  if (eqs.length) out.push(`${eqs.length} equilibri${eqs.length === 1 ? "um" : "a"} in closed form`);
  else if ((look.equilibria || []).length) out.push("equilibria found numerically");
  const sc = look.scaling || {};
  if (sc.removable && sc.removable.length) out.push(`${sc.essential} essential parameter${sc.essential === 1 ? "" : "s"}`);
  for (const f of look.structure || []) if (f.label === "Symmetry") out.push(`symmetric under ${(f.sym || []).map((v) => `$${N(names, v)} \\to -${N(names, v)}$`).join(", ")}`);
  for (const c of (look.critical || []).slice(0, 4)) out.push(`${c.kind} at $${texEq(names, c.param, c.value)}$`);
  const pl = look.plane || {};
  for (const o of (pl.codim2 || []).slice(0, 3)) out.push(`${o.kind} at $${pl.pair.map((p) => texEq(names, p, o[p])).join(",\\ ")}$`);
  return out;
}

function renderLookLeft() {
  const box = $("#left-look"), plane = $("#left-plane");
  if (!box || !ctx.state) return;
  const r = ctx.look;
  const names = ctx.state.system.names;
  if (!r || r.status === "running") {
    box.innerHTML = `<span class="inline-flex items-center gap-1.5">${icon("progress_activity", "text-[16px] spin")} working it out…</span>`;
    plane.innerHTML = "";
    return;
  }
  if (r.status !== "ready" || r.look.error) {
    box.innerHTML = `<span class="text-status-coral">${esc(r.look?.error || r.error || "not available")}</span>`;
    return;
  }
  const facts = lookFacts(r.look, names);
  box.innerHTML = `<ul class="flex flex-col gap-1">${facts.map((f) => `<li class="flex gap-1.5"><span>•</span><span>${mdInline(f)}</span></li>`).join("")}</ul>`;
  import("./plots.js").then((m) => m.planePlot(plane, r.look, ctx.state.system, true));
}
function mdInline(s) {
  return esc(s).replace(/\$([^$]+)\$/g, (_, t) => tex(t.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")));
}
export { mdInline };

// ------------------------------------------------------------------ router
let current = null;
export async function route(toTop = true) {
  const hash = location.hash.replace(/^#\/?/, "") || "system";
  const [page, q] = hash.split("?");
  ctx.page = loaders[page] ? page : "system";
  ctx.query = Object.fromEntries(new URLSearchParams(q || ""));
  if (ctx.state) renderTop();
  const main = $("#page");
  if (current && current.leave) try { current.leave(); } catch {}
  main.innerHTML = `<div class="text-on-surface-variant text-body-sm flex items-center gap-2">${icon("progress_activity", "spin")} Loading…</div>`;
  try {
    const mod = await loaders[ctx.page]();
    current = mod;
    await mod.render(main, ctx);
    typeset(main);
  } catch (e) {
    console.error(e);
    main.innerHTML = `<div class="card p-6 text-status-coral">This page failed to load: ${esc(e.message)}</div>`;
  }
  assistant.setPage(ctx.page);
  if (toTop) window.scrollTo(0, 0);
}
window.addEventListener("hashchange", () => route(true));

// ------------------------------------------------------------------ start
(async function start() {
  await refresh(true);
  assistant.mount($("#right"), ctx);
  route();
  setInterval(() => refresh(false), 4000);
})();
