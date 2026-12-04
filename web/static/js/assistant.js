// The right column: a compact assistant with streaming chat and editable action cards.
import { $, $$, api, esc, icon, md, toast, typeset } from "./util.js";

let root = null, ctx = null, page = "system", busy = false, settingsOpen = false, collapsed = false;
let messages = [], settings = {}, lastError = null, attached = null, reqId = null, ctxOpen = null;
const unfolded = new Set();   // indexes of long answers the user expanded

const PILLS = {
  system: ["Explain the first look", "Suggest parameter ranges", "Which values show every behaviour?"],
  analyse: ["Explain the bifurcation diagram", "Is the Hopf sub- or supercritical?", "Record a finding for me"],
  train: ["Which models should I train?", "Propose a quick test run", "Why these settings?"],
  compare: ["Why does a model fail?", "What should I train next?", "Compare the best two models"],
  library: ["Which model is best?", "Summarise my models"],
  projects: ["What have I done in this project?"],
  share: ["What does sharing include?"],
};
const PAGE_NAME = { system: "System", analyse: "Analyse", train: "Train", compare: "Compare", share: "Share", projects: "Projects", library: "Library" };

export function setPage(p) { page = p; if (root) renderPills(); }

export async function mount(el, c) {
  root = el; ctx = c;
  root.innerHTML = `
    <div class="h-12 px-3 flex items-center gap-2 border-b border-border-subtle shrink-0">
      ${icon("auto_awesome", "text-primary text-[20px]")}<span class="text-title-md">Assistant</span>
      <button class="ml-1 flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-surface-card border border-border-subtle text-label-sm max-w-[150px]" id="as-model" title="Language model settings">
        <span class="w-2 h-2 rounded-full shrink-0" id="as-dot"></span><span class="truncate" id="as-mname">…</span></button>
      <div class="ml-auto flex items-center">
        <button class="btn-ghost !p-1.5" id="as-clear" title="Clear the chat">${icon("delete_sweep", "text-[19px]")}</button>
        <button class="btn-ghost !p-1.5" id="as-set" title="Settings">${icon("tune", "text-[19px]")}</button>
        <button class="btn-ghost !p-1.5" id="as-col" title="Hide the assistant">${icon("right_panel_close", "text-[19px]")}</button></div></div>
    <div id="as-settings" class="hidden border-b border-border-subtle p-3 flex flex-col gap-2.5 bg-surface-card shrink-0 max-h-[55%] overflow-y-auto scroll-quiet"></div>
    <div class="border-b border-border-subtle shrink-0" id="as-ctx"></div>
    <div id="as-msgs" class="flex-1 overflow-y-auto scroll-quiet px-3 py-3 flex flex-col gap-3"></div>
    <div class="px-3 pt-1 flex flex-wrap gap-1.5 shrink-0" id="as-pills"></div>
    <div class="p-3 shrink-0"><div id="as-att" class="hidden mb-1.5"></div><div class="flex items-end gap-1.5 rounded-xl border border-border-subtle bg-surface-card px-3 py-2 focus-within:border-primary">
      <textarea id="as-in" rows="2" class="flex-1 resize-none bg-transparent outline-none text-body-sm max-h-32 py-1" placeholder="Ask about equilibria, bifurcations or models, or tell it what you found…"></textarea>
      <label class="w-8 h-8 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container-low cursor-pointer" title="Attach a text, CSV, JSON or Markdown file">${icon("attach_file", "text-[19px]")}
        <input type="file" id="as-file" class="hidden" accept=".txt,.csv,.json,.md,.tex,.py,.m"></label>
      <button class="w-8 h-8 rounded-lg bg-primary text-on-primary flex items-center justify-center disabled:opacity-40" id="as-send">${icon("send", "text-[17px]")}</button></div>
      <p class="text-[11px] text-on-surface-variant mt-1 px-1">It proposes; you start things. Its maths is checked by NLD-Lab before anything runs.</p></div>`;
  const inp = $("#as-in", root);
  inp.oninput = () => { inp.style.height = "auto"; inp.style.height = Math.min(128, inp.scrollHeight) + "px"; };
  inp.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
  $("#as-send", root).onclick = () => (busy ? stop() : send());
  $("#as-file", root).onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (!f) return;
    if (f.size > 200000) return toast("That file is too large to attach (200 kB at most)", "error");
    attached = { name: f.name, text: (await f.text()).slice(0, 20000) };
    const a = $("#as-att", root);
    a.classList.remove("hidden");
    a.innerHTML = `<span class="inline-flex items-center gap-1.5 px-2 py-1 rounded-lg bg-surface-container-high text-label-sm">${icon("description", "text-[15px]")}${esc(f.name)}
      <button class="ml-1 text-on-surface-variant hover:text-on-surface" id="as-att-x">${icon("close", "text-[14px]")}</button></span>`;
    $("#as-att-x", a).onclick = () => { attached = null; a.classList.add("hidden"); a.innerHTML = ""; };
  };
  $("#as-clear", root).onclick = async () => { if (!messages.length || confirm("Clear this project's chat?")) { await api.post("/api/chat/clear"); load(); } };
  $("#as-set", root).onclick = $("#as-model", root).onclick = () => { settingsOpen = !settingsOpen; renderSettings(); };
  $("#as-col", root).onclick = () => setCollapsed(!collapsed);
  try { collapsed = localStorage.getItem("nld-assistant") === "hidden"; } catch { /* storage may be blocked */ }
  setCollapsed(collapsed);
  try { ctxOpen = !localStorage.getItem("nld-ctx-seen"); localStorage.setItem("nld-ctx-seen", "1"); } catch { ctxOpen = false; }
  ctx.listeners.add(() => renderCtx());
  await load();
}

function setCollapsed(v) {
  collapsed = v;
  try { localStorage.setItem("nld-assistant", v ? "hidden" : "shown"); } catch { /* ignore */ }
  root.classList.toggle("translate-x-full", v);
  const mid = document.getElementById("middle");
  if (mid) mid.style.paddingRight = v ? "0px" : "360px";
  let tab = document.getElementById("as-open");
  if (v && !tab) {
    tab = document.createElement("button");
    tab.id = "as-open";
    tab.className = "fixed right-3 bottom-4 z-50 btn-primary shadow-lg";
    tab.innerHTML = `${icon("auto_awesome", "text-[18px]")} Assistant`;
    tab.onclick = () => setCollapsed(false);
    document.body.appendChild(tab);
  } else if (!v && tab) tab.remove();
}

export async function ask(text) {
  if (collapsed) setCollapsed(false);
  $("#as-in", root).value = text;
  send();
}

async function load() {
  const r = await api.get("/api/chat");
  messages = r.messages;
  settings = r.settings;
  lastError = r.error;
  renderHead();
  renderMsgs();
  renderPills();
}

function renderHead() {
  const mname = (settings.model || "no model").replace("claude-", "").split(":")[0];
  $("#as-mname", root).textContent = `${mname} · ${settings.backend === "ollama" || !settings.backend ? "local" : settings.backend === "claude" ? "API" : "server"}`;
  $("#as-dot", root).className = `w-2 h-2 rounded-full shrink-0 ${lastError ? "bg-status-coral" : "bg-status-sage"}`;
  $("#as-model", root).title = lastError || "Language model settings";
  renderCtx();
}

const PAGE_DOING = {
  system: "Defining the equations, the first look and the trajectories",
  analyse: "Computing and reading the ground truth (diagrams, cycles, basins) and your findings",
  train: "Choosing data and models and training them",
  compare: "Scoring models on whether they reproduce the true bifurcations",
  library: "Browsing, simulating and downloading models and datasets",
  projects: "Opening, exporting and importing projects",
  share: "Preparing an optional contribution (nothing is sent automatically)",
};

/** The one-line context strip; expanded, it lists at most 5 short facts the assistant also sees. */
function renderCtx() {
  const el = root && $("#as-ctx", root);
  if (!el || !ctx.state) return;
  const s = ctx.state.system || {};
  const pr = ctx.state.progress || {};
  const look = ctx.look?.status === "ready" && !ctx.look.look?.error ? ctx.look.look : null;
  const plain = (k) => (s.plain && s.plain[k]) || k;
  const warns = [];
  if (pr.analysis === "outdated") warns.push("The saved analysis is out of date: the system changed since.");
  if (pr.analysis === "none" && ["analyse", "train", "compare"].includes(page)) warns.push("No analysis yet: run Analyse everything first.");
  for (const t of (look?.plane?.thin || []).slice(0, 2)) warns.push(`Thin region: ${t} (balanced sampling helps).`);
  if (lastError) warns.push(lastError.length > 90 ? lastError.slice(0, 90) + "…" : lastError);
  const must = (look?.critical || []).slice(0, 3).map((c) => `${c.kind} at ${plain(c.param)} = ${Math.abs(+c.value) < 1e-9 ? 0 : +(+c.value).toPrecision(4)}`);
  const facts = [PAGE_DOING[page] || PAGE_NAME[page] || page,
    `${s.name || "no system"} · analysis ${pr.analysis === "current" ? "done" : pr.analysis === "outdated" ? "out of date" : "not run"} · ${pr.models || 0} model${pr.models === 1 ? "" : "s"} · ${pr.scorecards || 0} scorecard${pr.scorecards === 1 ? "" : "s"}`];
  if (must.length) facts.push(`A model must reproduce: ${must.join("; ")}`);
  const bullets = [...facts.map((t) => [t, false]), ...warns.map((t) => [t, true])].slice(0, 5);
  const line = [PAGE_NAME[page] || page, `${pr.models || 0} model${pr.models === 1 ? "" : "s"}`, warns.length ? `${warns.length} warning${warns.length > 1 ? "s" : ""}` : ""].filter(Boolean).join(" · ");
  el.innerHTML = `<button class="w-full px-3 py-1.5 flex items-center gap-1.5 text-label-sm text-on-surface-variant hover:bg-surface-container-low" id="as-ctx-t"
      title="The assistant is given the system, its first look, the analysis, trained models, scorecards and your findings.">
      ${icon(warns.length ? "warning" : "visibility", `text-[14px] ${warns.length ? "text-status-amber" : ""}`)}<span class="truncate">On this page: ${esc(line)}</span>
      ${icon(ctxOpen ? "expand_less" : "expand_more", "text-[16px] ml-auto")}</button>
    ${ctxOpen ? `<ul class="pr-3 pb-2 pl-7 flex flex-col gap-1 text-label-sm text-on-surface-variant list-disc">${bullets.map(([b, w]) => `<li class="${w ? "text-status-amber" : ""}">${esc(b)}</li>`).join("")}</ul>` : ""}`;
  $("#as-ctx-t", el).onclick = () => { ctxOpen = !ctxOpen; renderCtx(); };
}


function renderPills() {
  const el = $("#as-pills", root);
  if (!el) return;
  el.classList.toggle("hidden", messages.length > 0);
  el.innerHTML = (PILLS[page] || []).map((p) => `<button class="px-2.5 py-1 rounded-full border border-border-subtle bg-surface-card text-label-sm hover:border-primary hover:text-primary">${esc(p)}</button>`).join("");
  $$("button", el).forEach((b) => (b.onclick = () => ask(b.textContent)));
  renderHead();
}

function bubble(m, i) {
  if (m.role === "user") return `<div class="self-end max-w-[88%] rounded-2xl rounded-br-md bg-primary text-on-primary px-3 py-2 text-body-sm whitespace-pre-wrap">${esc(m.content)}</div>`;
  return `<div class="max-w-full flex flex-col gap-2"><div class="prose-chat text-body-sm ${m.error ? "text-status-coral" : ""}" data-fold="${i}">${md(m.content)}</div>
    ${(m.actions || []).map((a, j) => card(a, i, j)).join("")}</div>`;
}

function renderMsgs() {
  const box = $("#as-msgs", root);
  if (!messages.length) {
    box.innerHTML = `<div class="rounded-xl border border-border-subtle bg-surface-card p-4 flex flex-col gap-2 text-body-sm">
      <p>Ready to explain the first look and the bifurcation diagrams, propose a training run, or compare models.</p>
      <p class="text-on-surface-variant">Tell it what you know, e.g. <i>“there is a subcritical Hopf at μ = 2”</i>: it is checked against NLD-Lab's analysis and can be used in training and testing.</p>
      ${lastError ? `<p class="text-label-sm text-status-coral">${esc(lastError)}</p>` : ""}</div>`;
    return;
  }
  box.innerHTML = messages.map(bubble).join("");
  bindCards(box);
  typeset(box);
  foldLong(box);
  box.scrollTop = box.scrollHeight;
}

// Long answers fold after about 12 lines, with "Show more"
const FOLD_PX = 12 * 20;
function foldLong(box) {
  $$("[data-fold]", box).forEach((el) => {
    const i = +el.dataset.fold;
    if (el.scrollHeight <= FOLD_PX + 40) return;
    const btn = document.createElement("button");
    btn.className = "self-start text-label-sm text-primary hover:underline -mt-1";
    const set = () => {
      const open = unfolded.has(i);
      el.style.maxHeight = open ? "" : `${FOLD_PX}px`;
      el.style.overflow = open ? "" : "hidden";
      el.style.maskImage = el.style.webkitMaskImage = open ? "" : "linear-gradient(to bottom, black 75%, transparent)";
      btn.textContent = open ? "Show less" : "Show more";
    };
    btn.onclick = () => { unfolded.has(i) ? unfolded.delete(i) : unfolded.add(i); set(); };
    el.after(btn);
    set();
  });
}

async function stop() {
  if (!reqId) return;
  $("#as-send", root).disabled = true;
  try { await api.post("/api/chat/stop", { id: reqId }); } catch { /* the stream ends anyway */ }
}

function setBusy(v) {
  busy = v;
  const b = $("#as-send", root);
  b.disabled = false;
  b.title = v ? "Stop the answer" : "Send (Enter)";
  b.innerHTML = icon(v ? "stop" : "send", "text-[17px]");
}


async function send() {
  const inp = $("#as-in", root);
  let text = inp.value.trim();
  if ((!text && !attached) || busy) return;
  if (attached) {
    text = `${text || "Here is a file."}\n\nAttached file ${attached.name}:\n\`\`\`\n${attached.text}\n\`\`\``;
    attached = null;
    $("#as-att", root).classList.add("hidden");
  }
  reqId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  setBusy(true);
  inp.value = ""; inp.style.height = "auto";
  messages.push({ role: "user", content: text });
  renderMsgs();
  const box = $("#as-msgs", root);
  const live = document.createElement("div");
  live.className = "prose-chat text-body-sm";
  live.innerHTML = `<span class="inline-flex gap-1 text-on-surface-variant"><span class="spin">${icon("progress_activity", "text-[16px]")}</span> thinking…</span>`;
  box.appendChild(live);
  box.scrollTop = box.scrollHeight;
  let raw = "";
  try {
    await api.stream("/api/chat", { message: text, page, id: reqId }, (chunk) => {
      raw += chunk;
      const checking = raw.includes("\u2063");
      const shown = raw.replace("\u2063", "").split("```nldlab")[0];
      live.innerHTML = md(shown) + (checking ? `<p class="hint">NLD-Lab's check found a problem in the card; the assistant is correcting it…</p>`
        : raw.includes("```nldlab") ? `<p class="hint">preparing a card…</p>` : "");
      box.scrollTop = box.scrollHeight;
    });
  } catch (e) { toast(e.message, "error"); }
  setBusy(false);
  reqId = null;
  await load();
}

// ------------------------------------------------------------------ action cards
const CARD_TITLE = { train: ["model_training", "Training run"], analyse: ["compare_arrows", "Comparison"], finding: ["lightbulb", "Your finding"], system: ["functions", "System"], invalid: ["error", "Card that could not be used"],
  groundtruth: ["verified", "Ground-truth analysis"], crosscheck: ["fact_check", "Cross-check"], ranges: ["tune", "Change values and ranges"], stop: ["stop_circle", "Stop a job"],
  experiment: ["science", "Experiments (publishing checklist)"], kuptsov: ["history_edu", "Kuptsov et al. reproduction"] };
const TOOL_NAME = { auto07p: "AUTO-07p", bifurcationkit: "BifurcationKit" };
const fmtVal = (v) => v == null ? "none" : Array.isArray(v) ? `[${v.map((x) => +(+x).toPrecision(5)).join(", ")}]` : `${+(+v).toPrecision(5)}`;

function card(a, i, j) {
  const [ic, title] = CARD_TITLE[a.kind] || ["help", a.kind];
  const p = a.payload || {};
  let body = "";
  if (a.kind === "train") {
    const d = p.data || {}, sp = p.split || { train: 0.7, val: 0.15, test: 0.15 };
    body = `<div class="grid grid-cols-2 gap-2">
      <label class="flex flex-col gap-0.5"><span class="label">Chunks</span><input class="field !py-1" type="number" data-e="n_chunks" value="${d.n_chunks ?? 100000}"></label>
      <label class="flex flex-col gap-0.5"><span class="label">Steps per chunk</span><input class="field !py-1" type="number" data-e="chunk_len" value="${d.chunk_len ?? 10}"></label>
      <label class="flex flex-col gap-0.5"><span class="label">Epochs</span><input class="field !py-1" type="number" data-e="epochs" value="${(p.models || [])[0]?.train?.epochs ?? 300}"></label>
      <label class="flex flex-col gap-0.5"><span class="label">Split (train/val/test %)</span><input class="field !py-1" data-e="split" value="${Math.round(sp.train * 100)}/${Math.round(sp.val * 100)}/${Math.round(sp.test * 100)}"></label></div>
      <div class="text-label-sm text-on-surface-variant">Starts: ${esc(d.sampling || "uniform")} · parameters: ${esc(d.param_sampling || "uniform")}</div>
      <div class="text-label-sm text-on-surface-variant">Varies ${esc((p.vary || []).join(", "))} · models: ${(p.models || []).map((m) => esc(m.name || m.kind)).join(", ")} · seeds ${esc((p.seeds || [0]).join(", "))}</div>
      <label class="flex items-center gap-2 text-label-sm"><input type="checkbox" data-e="use_findings" checked> use my findings</label>`;
  } else if (a.kind === "analyse") {
    body = `<div class="text-label-sm">Models ${esc((p.run_ids || []).join(", "))} · ${p.quick === false ? "full" : "quick"}${p.lpc ? " · fold of cycles" : ""}${p.prob ? " · probability" : ""}${p.slices ? ` · ${esc(p.slices)} slices` : ""}${p.score_against && p.score_against !== "both" ? ` · replicates = ${p.score_against === "engine" ? "matches the engine" : "matches my findings"}` : ""}</div>`;
  } else if (a.kind === "groundtruth") {
    body = `<div class="text-label-sm">NLD-Lab's engine on the current system, then AUTO-07p, then the agreed ground truth (Analyse page).</div>`;
  } else if (a.kind === "crosscheck") {
    body = `<div class="text-label-sm">Runs ${esc(TOOL_NAME[p.tool] || p.tool || "?")} on the current system and compares it with NLD-Lab's analysis.</div>`;
  } else if (a.kind === "ranges") {
    const what = { value: "value", range: "range", region: "region" };
    body = (a.changes || []).length ? `<table class="text-label-sm"><tbody>${a.changes.map((c) => `<tr><td class="pr-2"><span data-tex="${esc(c.tex || c.name)}"></span> ${what[c.what]}</td><td class="pr-1 text-on-surface-variant">${esc(fmtVal(c.old))}</td><td class="pr-1">→</td><td class="font-medium">${esc(fmtVal(c.new))}</td></tr>`).join("")}</tbody></table>` : "";
  } else if (a.kind === "stop") {
    const jb = p._job || {};
    body = jb.id ? `<div class="text-label-sm">${esc(jb.kind || "")} · ${esc(jb.label || "")} · ${Math.round(100 * (jb.progress || 0))}% · ${esc(jb.step || "")}</div><div class="text-label-sm text-on-surface-variant">${esc(jb.id)}${jb.started ? " · started " + esc(jb.started.replace("T", " ")) : ""}</div>` : "";
  } else if (a.kind === "experiment") {
    body = `<div class="text-label-sm">${p.setting === "full" ? "Full" : "Quick"} settings · seeds ${esc((p.seeds || [0, 1, 2]).join(", "))} · cross-check ${p.crosscheck === false ? "off" : "on"}</div>
      <div class="text-label-sm text-on-surface-variant">Ground truth, every recommended model per seed (balanced sampling), BifNet and its control with uniform sampling, one comparison, a report.</div>`;
  } else if (a.kind === "kuptsov") {
    body = `<div class="text-label-sm">${p.setting === "full" ? "Full: 1000 epochs (their setting)" : "Quick: 200 epochs"} · samples ${esc((p.samples || ["1", "2"]).join(", "))} · seeds ${esc((p.seeds || [0, 1, 2]).join(", "))}</div>
      <div class="text-label-sm text-on-surface-variant">Euler map with their exact training settings, compared with their published numbers.</div>`;
  } else if (a.kind === "invalid") {
    body = `<div class="text-label-sm text-on-surface-variant">Ask the assistant to write it again, or set it up on the page itself.</div>`;
  } else if (a.kind === "finding") {
    const ch = p.check || {};
    body = `<div class="text-body-sm">${esc(p.text || p.kind)}</div>${ch.status ? `<div class="text-label-sm ${ch.status === "agrees" ? "text-status-sage" : ch.status === "disagrees" ? "text-status-coral" : "text-on-surface-variant"}">NLD-Lab: ${esc(ch.status)} · ${esc(ch.detail || "")}</div>` : ""}`;
  } else if (a.kind === "system") {
    body = `${(a.equations_tex || []).map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}<div class="text-label-sm text-on-surface-variant">${esc(p.name || "")}</div>`;
  }
  const errs = (a.errors || []).map((e) => `<div class="text-label-sm text-status-coral">${esc(e)}</div>`).join("");
  const notes = (a.notes || []).map((e) => `<div class="text-label-sm text-on-surface-variant">${esc(e)}</div>`).join("");
  const label = { train: "Start training", analyse: "Start comparison", finding: "Save to my analysis", system: "Use this system",
    groundtruth: "Start analysis", crosscheck: "Start check", ranges: "Apply these changes", stop: "Stop this job", experiment: "Start experiments", kuptsov: "Start reproduction" }[a.kind] || "Run";
  return `<div class="rounded-xl border border-border-subtle bg-surface-card p-3 flex flex-col gap-2" data-card="${i}:${j}">
    <div class="flex items-center gap-1.5 text-title-md">${icon(ic, "text-[18px] text-primary")} ${title}</div>${body}${errs}${notes}
    ${a.kind === "invalid" ? "" : a.done ? `<div class="text-label-sm text-status-sage flex items-center gap-1">${icon("check_circle", "text-[15px]")} ${esc(a.done)}</div>`
      : `<div class="flex gap-2"><button class="btn-primary !py-1.5 !text-label-md" data-go ${a.errors?.length && a.kind !== "train" ? "disabled" : ""}>${label}</button>
        ${a.kind === "train" ? `<a class="btn-ghost !py-1.5 !text-label-md" href="#/train">Open Train page</a>` : ""}</div>`}</div>`;
}

function bindCards(box) {
  $$("[data-card]", box).forEach((c) => {
    const go = $("[data-go]", c);
    if (!go) return;
    go.onclick = async () => {
      const [i, j] = c.dataset.card.split(":").map(Number);
      const a = messages[i].actions[j];
      const body = { message: i, action: j };
      if (a.kind === "train") {
        const p = structuredClone(a.payload);
        const v = (k) => $(`[data-e=${k}]`, c);
        p.data = { ...(p.data || {}), n_chunks: +v("n_chunks").value, chunk_len: +v("chunk_len").value };
        p.models = (p.models || []).map((m) => ({ ...m, train: { ...(m.train || {}), epochs: +v("epochs").value } }));
        const sp = v("split").value.split("/").map((x) => +x / 100);
        if (sp.length === 3 && Math.abs(sp[0] + sp[1] + sp[2] - 1) < 0.02) p.split = { train: sp[0], val: sp[1], test: sp[2] };
        body.payload = p;
        body.use_findings = v("use_findings").checked;
      }
      go.disabled = true;
      try {
        const r = await api.post("/api/chat/action", body);
        toast(r.done, "ok");
        await load();
        const { refresh } = await import("./app.js");
        refresh(["system", "finding", "ranges"].includes(a.kind));
      } catch (e) { toast(e.message, "error"); go.disabled = false; }
    };
  });
}

// ------------------------------------------------------------------ settings
async function renderSettings() {
  const el = $("#as-settings", root);
  el.classList.toggle("hidden", !settingsOpen);
  if (!settingsOpen) return;
  const s = await api.get("/api/assistant/settings");
  const backend = s.backend || "ollama";
  el.innerHTML = `<div class="flex gap-1 p-1 rounded-lg bg-surface-container-low">${[["ollama", "Local (Ollama)"], ["claude", "Claude API"], ["openai", "OpenAI-compatible"]].map(([k, l]) =>
      `<button class="flex-1 px-2 py-1 rounded-md text-label-sm ${backend === k ? "bg-surface-card shadow-sm" : "text-on-surface-variant"}" data-b="${k}">${l}</button>`).join("")}</div>
    ${backend !== "claude" ? `<label class="flex flex-col gap-0.5"><span class="label">Server URL</span><input class="field !py-1" id="st-url" value="${esc(s.url || "")}"></label>` : ""}
    <label class="flex flex-col gap-0.5"><span class="label">Model</span>${backend === "claude"
      ? `<select class="field !py-1 !font-sans" id="st-model">${(s.claude_models || []).map((m) => `<option ${m === s.model ? "selected" : ""}>${esc(m)}</option>`).join("")}</select>`
      : `<div class="flex gap-1"><input class="field !py-1 flex-1" id="st-model" value="${esc(s.model || "")}" list="st-models"><datalist id="st-models"></datalist><button class="btn-ghost !px-2" id="st-list" title="List installed models">${icon("refresh", "text-[17px]")}</button></div>`}</label>
    ${backend !== "ollama" ? `<label class="flex flex-col gap-0.5"><span class="label">API key ${s.has_key ? "(set for this session)" : ""}</span><input class="field !py-1" type="password" id="st-key" placeholder="${s.has_key ? "••••••••" : "kept in memory only, never saved"}"></label>` : ""}
    <label class="flex flex-col gap-0.5"><span class="label">Temperature ${"<span class=\"normal-case text-on-surface-variant\">(0 = steady and factual, 1 = more varied; recommended 0.2)</span>"}</span>
      <div class="flex items-center gap-2"><input type="range" min="0" max="1" step="0.05" id="st-temp" class="flex-1 accent-primary" value="${s.temperature ?? 0.2}"><span class="font-mono text-label-sm w-9 text-right" id="st-temp-v">${(+(s.temperature ?? 0.2)).toFixed(2)}</span></div></label>
    <label class="flex items-center gap-2 text-label-sm"><input type="checkbox" id="st-auto" ${s.auto_look !== false ? "checked" : ""}> let it read each new system automatically (first look)</label>
    <div id="st-fit" class="text-label-sm text-on-surface-variant"></div>
    <div class="flex gap-2"><button class="btn-primary !py-1.5" id="st-save">Save</button><button class="btn-secondary !py-1.5" id="st-test">Test</button></div>
    <div id="st-msg" class="text-label-sm"></div>`;
  $$("[data-b]", el).forEach((b) => (b.onclick = async () => {
    const d = s.defaults[b.dataset.b] || {};
    await api.post("/api/assistant/settings", { backend: b.dataset.b, ...d });
    renderSettings();
  }));
  const tr = $("#st-temp", el);
  tr.oninput = () => ($("#st-temp-v", el).textContent = (+tr.value).toFixed(2));
  const FIT = { gpu: ["fits on GPU", "bg-status-sage/15 text-status-sage"], ram: ["fits in RAM (slower)", "bg-status-amber/15 text-status-amber"], too_big: ["too big", "bg-status-coral/15 text-status-coral"] };
  const lst = $("#st-list", el);
  const listModels = async () => {
    const r = await api.get("/api/assistant/models");
    if (!r.ok) { $("#st-fit", el).innerHTML = `<span class="text-status-coral">${esc(r.error)}</span>`; return; }
    $("#st-models", el).innerHTML = r.models.map((m) => `<option value="${esc(m.name)}">${esc((FIT[m.fit] || [m.fit])[0])}</option>`).join("");
    $("#st-fit", el).innerHTML = r.models.length ? `<div class="label mb-1">Installed models · click to choose</div><div class="flex flex-col gap-0.5">${r.models.map((m) => `<button class="flex items-center gap-2 px-2 py-1 rounded-md hover:bg-surface-container-low text-left ${m.name === $("#st-model", el).value ? "bg-surface-container-low" : ""}" data-pick="${esc(m.name)}">
        <span class="truncate flex-1 font-mono text-[12px]">${esc(m.name)}</span><span class="badge ${(FIT[m.fit] || ["", "badge-grey"])[1]} whitespace-nowrap">${esc((FIT[m.fit] || [m.fit])[0])}</span></button>`).join("")}</div>` : "No models installed in Ollama yet.";
    $$("[data-pick]", el).forEach((b) => (b.onclick = () => { $("#st-model", el).value = b.dataset.pick; listModels(); }));
  };
  if (lst) { lst.onclick = listModels; if (backend === "ollama") listModels(); }

  $("#st-save", el).onclick = async () => {
    const body = { backend, model: $("#st-model", el).value, auto_look: $("#st-auto", el).checked, temperature: +$("#st-temp", el).value };
    if ($("#st-url", el)) body.url = $("#st-url", el).value;
    if ($("#st-key", el) && $("#st-key", el).value) body.api_key = $("#st-key", el).value;
    await api.post("/api/assistant/settings", body);
    toast("Saved", "ok");
    settingsOpen = false;
    renderSettings();
    load();
  };
  $("#st-test", el).onclick = async () => {
    $("#st-msg", el).textContent = "Testing…";
    const r = await api.post("/api/assistant/test");
    $("#st-msg", el).innerHTML = `<span class="${r.ok ? "text-status-sage" : "text-status-coral"}">${esc(r.message)}</span>`;
    load();
  };
}
