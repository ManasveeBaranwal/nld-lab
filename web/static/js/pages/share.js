// Share: an optional, opt-in contribution. Nothing is ever sent automatically.
import { $, $$, api, esc, icon, info, pageHeader, sectionTitle, toast } from "../util.js";

let chosen = new Set(), last = null;
export function leave() {}

export async function render(main) {
  const o = await api.get("/api/share/options");
  main.innerHTML = pageHeader({ crumb: "Community", title: "Share", purpose: "Optionally contribute your results to the NLD-Lab community dataset. Nothing leaves this computer unless you send the zip yourself.",
    needs: "trained models (optional)", produces: "a contribution zip and an email draft", next: null }) + `
    <section class="mb-8">${sectionTitle("01", "What to include")}<div class="card p-5 flex flex-col gap-4" id="what"></div></section>
    <section class="mb-8">${sectionTitle("02", "About you (optional)")}<div class="card p-5 grid grid-cols-1 md:grid-cols-2 gap-4" id="who"></div></section>
    <section class="mb-8">${sectionTitle("03", "License and consent")}<div class="card p-5 flex flex-col gap-3" id="lic"></div></section>
    <section class="mb-8"><div class="flex flex-wrap gap-3"><button class="btn-secondary" id="sh-prev">Preview the files</button><button class="btn-primary" id="sh-make">${icon("folder_zip", "text-[18px]")} Make the contribution zip</button></div>
      <div id="sh-out" class="mt-4"></div></section>
    ${o.receipts.length ? `<section class="mb-8">${sectionTitle("04", "Earlier contributions")}<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>ID</th><th>File</th><th>Withdrawal key ${info("Keep it: with this key you can ask for the contribution to be removed.")}</th></tr></thead><tbody>
      ${o.receipts.map((r) => `<tr><td class="font-mono">${esc(r.id)}</td><td class="text-label-sm">${esc(r.zip)}</td><td class="font-mono">${esc(r.withdrawal)}</td></tr>`).join("")}</tbody></table></div></section>` : ""}
    <details class="mb-10 text-body-sm"><summary class="cursor-pointer text-primary">Data sharing policy</summary><pre class="whitespace-pre-wrap font-sans text-on-surface-variant mt-2">${esc(o.policy)}</pre></details>`;
  $("#what", main).innerHTML = (o.models.length ? `<div><div class="label mb-2">Models</div><div class="flex flex-wrap gap-2">${o.models.map((m) => `<label class="chip cursor-pointer"><input type="checkbox" data-r="${m.id}" ${chosen.has(m.id) ? "checked" : ""}> ${m.id} · ${esc(m.kind)}</label>`).join("")}</div></div>` : `<p class="hint">No trained models for this system yet; you can still share the system and its analysis.</p>`) +
    `<div class="flex flex-wrap gap-5">${[["include_models", "model weights", true], ["include_curves", "learning curves", true], ["include_figures", "figures", true], ["include_datasets", "training data (large)", false]].map(([k, l, d]) => `<label class="flex items-center gap-2 text-body-sm"><input type="checkbox" data-i="${k}" ${d ? "checked" : ""}> ${l}</label>`).join("")}
     <label class="flex items-center gap-2 text-body-sm"><input type="checkbox" id="priv"> keep the equations private ${info("The system's name and equations are replaced by an anonymous id; only the dimensions and scores are shared.")}</label></div>`;
  $$("[data-r]", main).forEach((cb) => (cb.onchange = () => (cb.checked ? chosen.add(+cb.dataset.r) : chosen.delete(+cb.dataset.r))));
  $("#who", main).innerHTML = [["name", "Name"], ["affiliation", "Affiliation"], ["orcid", "ORCID iD"], ["note", "Note to the maintainer"]].map(([k, l]) =>
    `<label class="flex flex-col gap-1"><span class="label">${l}</span><input class="field !font-sans" data-c="${k}"></label>`).join("") + `<p class="hint md:col-span-2">Leave everything empty to contribute anonymously.</p>`;
  $("#lic", main).innerHTML = Object.entries(o.licenses).map(([k, l], i) => `<label class="flex items-start gap-2 text-body-sm"><input type="radio" name="lic" value="${esc(k)}" ${i === 0 ? "checked" : ""}><span><b>${esc(k)}</b> — ${esc(l)}</span></label>`).join("") +
    `<hr class="border-border-subtle my-1">` + o.consent.map((c, i) => `<label class="flex items-start gap-2 text-body-sm"><input type="checkbox" data-consent="${i}"><span>${esc(c)}</span></label>`).join("");
  const body = (preview) => ({
    run_ids: [...chosen], preview,
    private_systems: $("#priv", main).checked ? [o.models[0]?.system].filter(Boolean) : [],
    ...Object.fromEntries($$("[data-i]", main).map((i) => [i.dataset.i, i.checked])),
    contributor: Object.fromEntries($$("[data-c]", main).map((i) => [i.dataset.c, i.value.trim()])),
    license: $("input[name=lic]:checked", main).value,
    consent: $$("[data-consent]", main).filter((c) => c.checked).map((c) => o.consent[+c.dataset.consent]),
  });
  $("#sh-prev", main).onclick = async () => {
    try {
      const r = await api.post("/api/share/create", body(true));
      $("#sh-out", main).innerHTML = `<div class="card overflow-x-auto"><table class="tbl"><thead><tr><th>File</th><th>Size</th><th>What it is</th></tr></thead><tbody>
        ${r.files.map((f) => `<tr><td class="font-mono text-label-sm">${esc(f.path)}</td><td class="font-mono">${(f.bytes / 1024).toFixed(1)} kB</td><td class="text-body-sm">${esc(f.description)}</td></tr>`).join("")}</tbody></table>
        <p class="hint p-3">Total ${(r.total / 1e6).toFixed(2)} MB</p></div>`;
    } catch (e) { toast(e.message, "error"); }
  };
  $("#sh-make", main).onclick = async () => {
    const b = body(false);
    if (b.consent.length < o.consent.length) return toast("Tick all three consent boxes to make a contribution", "error");
    try {
      last = await api.post("/api/share/create", b);
      $("#sh-out", main).innerHTML = `<div class="card p-5 flex flex-col gap-2"><div class="text-title-md">${icon("check_circle", "text-status-sage")} Contribution ready</div>
        <p class="text-body-sm">Saved on this computer: <span class="font-mono">${esc(last.zip)}</span></p>
        <p class="text-body-sm">Withdrawal key: <span class="font-mono">${esc(last.withdrawal)}</span> (keep it)</p>
        <p class="text-body-sm">Nothing has been sent. To contribute, email the zip yourself${last.email ? ` to ${esc(last.email)}` : ""}.</p>
        ${last.mailto ? `<div><a class="btn-secondary" href="${esc(last.mailto)}">${icon("mail", "text-[16px]")} Open an email draft</a></div>` : ""}</div>`;
    } catch (e) { toast(e.message, "error"); }
  };
}
