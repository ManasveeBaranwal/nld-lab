// Projects: every system with its results; export, import, delete.
import { OWN, $, $$, api, downloadUrl, emptyState, esc, icon, info, pageHeader, sectionTitle, toast, typeset } from "../util.js";
import { ctx, refresh } from "../app.js";

export function leave() {}

export async function render(main) {
  main.innerHTML = pageHeader({ crumb: "Workspace", title: "Projects", purpose: "Every system you have worked on, with its analysis, models and chat. Export one as a zip, or import one.",
    needs: "nothing", produces: "project zips", next: null }) + `
    <section class="mb-10">${sectionTitle("01", "Your projects", `<a class="btn-secondary" href="#/system?new=1">${icon("add", "text-[16px]")} New system</a>`)}<div id="plist"></div></section>
    <section class="mb-10">${sectionTitle("02", "Import a project")}<div id="pimport"></div></section>`;
  await renderList(main);
  renderImport(main);
}

async function renderList(main) {
  const box = $("#plist", main);
  const rows = await api.get("/api/projects");
  if (!rows.length) { box.innerHTML = emptyState("folder_open", "No projects yet", "Write a system or pick one from the benchmark library on the System page."); return; }
  const cur = ctx.state.project;
  box.innerHTML = `<div class="grid grid-cols-1 xl:grid-cols-2 gap-3">${rows.map((r) => `<div class="card p-4 flex flex-col gap-3 ${r.name === cur ? "ring-2 ring-primary/40" : ""}" data-p="${esc(r.name)}">
    <div class="flex items-center gap-2"><b class="text-title-md flex-1 truncate">${esc(r.name)}</b>${r.name === cur ? `<span class="badge bg-primary-fixed text-on-primary-fixed">open</span>` : ""}
      ${r.imported ? `<span class="badge-grey">imported</span>` : ""}<span class="hint">${esc(String(r.updated || "").slice(0, 16))}</span></div>
    <div class="eq-list overflow-x-auto scroll-quiet">${r.equations_tex.map((e) => `<div data-tex="${esc(e)}"></div>`).join("")}</div>
    <div class="flex flex-wrap gap-2 text-label-sm">
      <span class="chip">analysis: ${esc({ none: "not run", current: "done", outdated: "out of date" }[r.analysis] || r.analysis)}</span>
      <span class="chip">${r.models} model${r.models === 1 ? "" : "s"}</span><span class="chip">${r.datasets} dataset${r.datasets === 1 ? "" : "s"}</span>
      <span class="chip">${r.scorecards} comparison${r.scorecards === 1 ? "" : "s"}</span>${r.chat ? `<span class="chip">${r.chat} chat messages</span>` : ""}</div>
    <div class="flex flex-wrap gap-2">
      ${r.name !== cur ? `<button class="btn-primary" data-open>Open</button>` : ""}
      <details class="relative"><summary class="btn-secondary list-none cursor-pointer">${icon("download", "text-[16px]")} Export</summary>
        <div class="absolute z-20 mt-1 card p-3 flex flex-col gap-2 w-72 shadow-lg">
          <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-x="data" checked> training data ${info("Datasets can be large; without them the models and results are still included.")}</label>
          <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-x="figures" checked> figures</label>
          <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-x="chat" checked> chat history</label>
          <button class="btn-primary" data-export>Download zip</button></div></details>
      <button class="btn-ghost text-status-coral ml-auto" data-del>${icon("delete", "text-[16px]")} Delete</button></div></div>`).join("")}</div>`;
  typeset(box);
  $$("[data-p]", box).forEach((c) => {
    const name = c.dataset.p;
    const o = $("[data-open]", c);
    if (o) o.onclick = async () => { await api.post("/api/projects/open", { name }); await refresh(true); location.hash = "#/system"; };
    $("[data-export]", c).onclick = () => {
      const q = ["data", "figures", "chat"].map((k) => `${k}=${$(`[data-x=${k}]`, c).checked ? 1 : 0}`).join("&");
      downloadUrl(`/api/projects/${encodeURIComponent(name)}/export?${q}`);
    };
    $("[data-del]", c).onclick = async () => {
      const typed = prompt(`Delete the project "${name}" with its analysis and chat? Type its name to confirm.`);
      if (typed !== name) return;
      const models = confirm("Also delete its trained models and datasets? (Cancel keeps them in the Library.)");
      try { await api.post("/api/projects/delete", { name, confirm: name, models }); toast("Deleted", "ok"); await refresh(true); renderList(main); } catch (e) { toast(e.message, "error"); }
    };
  });
}

function renderImport(main) {
  const box = $("#pimport", main);
  box.innerHTML = `<div class="card p-5 flex flex-col gap-3">
    <p class="text-body-sm text-on-surface-variant">A project zip exported from NLD-Lab. Models are loaded safely (weights only), and the analysis is computed again here, never trusted from the file.</p>
    <label class="border-2 border-dashed border-border-subtle rounded-xl p-6 text-center cursor-pointer hover:bg-surface-container-low">
      ${icon("upload_file", "text-[28px] text-on-surface-variant")}<div class="text-body-sm mt-1">Choose a zip file</div><input type="file" accept=".zip" class="hidden" id="imp-file"></label>
    <div id="imp-preview"></div></div>`;
  $("#imp-file", box).onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData(); fd.append("file", file);
    const pv = $("#imp-preview", box);
    pv.innerHTML = `<p class="hint">Reading…</p>`;
    const r = await fetch("/api/projects/import/preview", { method: "POST", headers: OWN, body: fd });
    const d = await r.json();
    if (!r.ok) { pv.innerHTML = `<p class="text-status-coral text-body-sm">${esc(d.detail || "Cannot read this zip")}</p>`; return; }
    const m = d.manifest || {};
    pv.innerHTML = `<div class="rounded-lg bg-surface-container-low p-4 flex flex-col gap-2"><b>${esc(m.name || m.system || "project")}</b>
      ${d.equations_tex.map((t) => `<div data-tex="${esc(t)}"></div>`).join("")}
      <p class="hint">${esc(d.summary || "")}</p>
      <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" id="imp-an" checked> analyse it again after importing</label>
      <div><button class="btn-primary" id="imp-go">Import</button></div></div>`;
    typeset(pv);
    $("#imp-go", pv).onclick = async () => {
      const f2 = new FormData(); f2.append("file", file); f2.append("analyse", $("#imp-an", pv).checked ? "1" : "0");
      const rr = await fetch("/api/projects/import", { method: "POST", headers: OWN, body: f2 });
      const dd = await rr.json();
      if (!rr.ok) return toast(dd.detail || "Import failed", "error");
      toast(`Imported ${dd.name}`, "ok");
      await refresh(true);
      renderList(main);
    };
  };
}
