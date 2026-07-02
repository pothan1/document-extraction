/* docextract — SPA frontend (vanilla JS, no build step) */
const API = "";
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---- state (persisted so navigation keeps the current extraction) ----
const state = {
  jobId: null, filename: null, numPages: 0, elements: [],
  fields: {}, confidence: null, status: null, recordId: null, docMode: "original",
};
function save() { localStorage.setItem("dx_state", JSON.stringify(state)); }
function load() { try { Object.assign(state, JSON.parse(localStorage.getItem("dx_state") || "{}")); } catch {} }

// ---- field layout ----
const SECTIONS = [
  { title: "Invoice details", cols: 2, fields: [
     ["invoice_number", "Invoice number", "text"],
    ["invoice_date", "Invoice date", "date"], ["due_date", "Due date", "date"],
    ["work_order_no", "Work order #", "text"],
    ["account_number", "Account number", "text"] ] },
  { title: "Vendor", cols: 2, fields: [
    ["vendor_name", "Vendor name", "text"], ["vendor_abn", "ABN", "text"],
    ["vendor_phone", "Phone", "text"], ["vendor_email", "Email", "text"],
    ["vendor_address", "Address", "textarea"] ] },
  { title: "Bill to / Customer", cols: 2, fields: [
    ["bill_to_name", "Bill to", "text"], ["customer_name", "Customer", "text"],
    ["bill_to_address", "Bill to address", "textarea"],  ] },
  { title: "Totals", cols: 2, fields: [
    ["subtotal", "Subtotal", "text"], ["gst_total", "GST total", "text"], ["invoice_total", "Invoice total", "text"],
    ["payments", "Payments", "text"], ["amount_due", "Amount due", "text"] ] },
];
const ITEM_COLS = [["description", "Description"], ["quantity", "Qty"], ["unit_price", "Rate"], ["gst", "GST"], ["amount", "Amount"]];

// ---- helpers ----
async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok && r.status !== 202) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
function toast(msg, err = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast show" + (err ? " err" : "");
  setTimeout(() => (t.className = "toast"), 2600);
}
function setTop(title, sub, actions = "") {
  $("#pageTitle").textContent = title; $("#pageSub").textContent = sub || "";
  $("#topActions").innerHTML = actions;
}

// ---- health ----
(async function health() {
  try {
    const h = await api("/health");
    $("#apiStatus").className = "status-pill status-ok";
    $("#apiStatus").textContent = "Online · " + h.model;
  } catch {
    $("#apiStatus").className = "status-pill status-err";
    $("#apiStatus").textContent = "API offline";
  }
})();

// ============================ EXTRACT ============================
function renderExtract() {
  setTop("Extract", "Upload an invoice — OCR (PP-OCRv6) + Qwen auto-fill the fields.");
  const v = $("#view");
  v.innerHTML = `
    <div class="uploader">
      <div id="dz" class="dropzone">
        <div class="dz-icon">📄</div>
        <div class="dz-title">Drop an invoice here, or click to browse</div>
        <div class="dz-sub">PDF, PNG, JPG · processed locally</div>
        <input id="file" type="file" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp" hidden />
      </div>
      <div id="exResult"></div>
    </div>`;
  const dz = $("#dz"), file = $("#file");
  dz.onclick = () => file.click();
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("drag"); };
  dz.ondragleave = () => dz.classList.remove("drag");
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("drag"); if (e.dataTransfer.files[0]) startExtract(e.dataTransfer.files[0]); };
  file.onchange = () => file.files[0] && startExtract(file.files[0]);
}

async function startExtract(f) {
  const res = $("#exResult");
  res.innerHTML = `<div class="progress-wrap"><div class="spinner"></div><div id="prog">Uploading ${esc(f.name)}…</div></div>`;
  const fd = new FormData();
  fd.append("file", f); fd.append("schema_name", "invoice");
  let job;
  try { job = await api("/upload", { method: "POST", body: fd }); }
  catch (e) { res.innerHTML = `<div class="empty">Upload failed: ${esc(e.message)}</div>`; return; }

  const prog = () => $("#prog");
  while (true) {
    const s = await api(`/jobs/${job.job_id}`);
    if (prog()) prog().textContent = `Recognizing text & extracting fields… (${s.status})`;
    if (s.status === "done" || s.status === "failed") {
      if (s.status === "failed") { res.innerHTML = `<div class="empty">Extraction failed: ${esc(s.error || "")}</div>`; return; }
      break;
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  const r = await api(`/jobs/${job.job_id}/result`);
  Object.assign(state, {
    jobId: job.job_id, filename: r.filename || f.name, numPages: r.num_pages || 1,
    elements: r.elements || [], fields: r.envelope.data || {}, confidence: r.envelope.overall_confidence,
    status: r.envelope.status, recordId: null,
  });
  save();
  const n = Object.values(state.fields).filter((x) => x !== null && x !== "" && !(Array.isArray(x) && !x.length)).length;
  res.innerHTML = `
    <div class="card card-pad" style="margin-top:22px;text-align:center;">
      <div class="badge ${state.status === "ok" ? "ok" : "review"}" style="margin-bottom:10px;">
        ${state.status} · confidence ${Math.round((state.confidence || 0) * 100)}%</div>
      <div style="font-weight:700;font-size:1.05rem;">Extracted ${n} fields from ${esc(state.filename)}</div>
      <div style="color:var(--muted);margin:6px 0 18px;">${state.numPages} page(s) · ${state.elements.length} text regions</div>
      <button class="btn btn-primary" onclick="location.hash='#/verify'">Review &amp; verify →</button>
    </div>`;
  toast("Extraction complete");
}

// ============================ VERIFY ============================
function renderVerify() {
  if (!state.jobId && !state.recordId) {
    setTop("Verify", "");
    $("#view").innerHTML = `<div class="empty"><div class="em-ico">✓</div><p>No document loaded. Extract an invoice first.</p>
      <button class="btn btn-primary" onclick="location.hash='#/extract'">Go to Extract</button></div>`;
    return;
  }
  setTop("Verify & edit", esc(state.filename || ""),
    `<span class="badge ${state.status === "ok" ? "ok" : "review"}">${state.status || "review"} · ${Math.round((state.confidence || 0) * 100)}%</span>
     <button class="btn btn-primary" id="saveBtn">💾 Save to records</button>`);
  $("#view").innerHTML = `
    <div class="split">
      <div class="pane">
        <div class="pane-head">
          <span class="pane-title">Document</span>
          <div class="seg" id="modeSeg">
            <button data-m="original" class="${state.docMode !== "text" ? "active" : ""}">Original</button>
            <button data-m="text" class="${state.docMode === "text" ? "active" : ""}">Text recognition</button>
          </div>
        </div>
        <div class="pane-body"><div id="doc"></div></div>
      </div>
      <div class="pane">
        <div class="pane-head"><span class="pane-title">Fields</span><span style="font-size:.78rem;color:var(--faint)">editable</span></div>
        <div class="pane-body"><div id="form"></div></div>
      </div>
    </div>`;
  buildDoc();
  buildForm();
  $("#modeSeg").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.docMode = b.dataset.m; save();
    [...$("#modeSeg").children].forEach((c) => c.classList.toggle("active", c === b));
    $("#doc").querySelectorAll(".page-wrap").forEach((p) => p.classList.toggle("mode-text", state.docMode === "text"));
  };
  $("#saveBtn").onclick = saveRecord;
}

function buildDoc() {
  const doc = $("#doc"); doc.innerHTML = "";
  const hasDoc = !!state.jobId;
  if (!hasDoc) { doc.innerHTML = `<div class="empty" style="padding:30px">Document image not linked to this record.</div>`; return; }
  for (let i = 0; i < (state.numPages || 1); i++) {
    const wrap = document.createElement("div");
    wrap.className = "page-wrap" + (state.docMode === "text" ? " mode-text" : "");
    const img = document.createElement("img");
    img.src = `${API}/jobs/${state.jobId}/page/${i}`;
    img.alt = `Page ${i + 1}`;
    img.decoding = "async";
    img.onerror = () => { wrap.innerHTML = `<div class="empty" style="padding:24px">Couldn't load page ${i + 1} image.</div>`; };
    wrap.appendChild(img);
    state.elements.filter((el) => el.page === i + 1).forEach((el) => {
      const b = el.bbox, d = document.createElement("div");
      d.className = "ocr-box";
      d.style.left = (b[0] * 100) + "%"; d.style.top = (b[1] * 100) + "%";
      d.style.width = ((b[2] - b[0]) * 100) + "%"; d.style.height = ((b[3] - b[1]) * 100) + "%";
      d.title = el.text || ""; d.textContent = el.text || "";
      wrap.appendChild(d);
    });
    doc.appendChild(wrap);
  }
}

function buildForm() {
  const form = $("#form"); form.innerHTML = "";
  for (const sec of SECTIONS) {
    const wrap = document.createElement("div"); wrap.className = "section";
    wrap.innerHTML = `<div class="section-h">${sec.title}</div>`;
    const grid = document.createElement("div"); grid.className = sec.cols === 1 ? "grid1" : "grid2";
    for (const [key, label, type] of sec.fields) {
      const val = state.fields[key] ?? "";
      const full = type === "textarea" ? ' style="grid-column:1/-1"' : "";
      const ctrl = type === "textarea"
        ? `<textarea class="input" data-k="${key}">${esc(val)}</textarea>`
        : `<input class="input" type="${type === "date" ? "date" : "text"}" data-k="${key}" value="${esc(val)}" />`;
      grid.insertAdjacentHTML("beforeend", `<label class="fld"${full}><span class="fld-label">${label}</span>${ctrl}</label>`);
    }
    wrap.appendChild(grid); form.appendChild(wrap);
  }
  // line items
  const li = document.createElement("div"); li.className = "section";
  li.innerHTML = `<div class="section-h">Line items <button class="btn btn-ghost" id="addRow" style="margin-left:auto;padding:4px 10px">+ Add</button></div>`;
  const tbl = document.createElement("table"); tbl.className = "items";
  tbl.innerHTML = `<thead><tr>${ITEM_COLS.map(([, l]) => `<th>${l}</th>`).join("")}<th></th></tr></thead><tbody id="itemBody"></tbody>`;
  li.appendChild(tbl); form.appendChild(li);
  form.oninput = (e) => { const k = e.target.dataset.k; if (k) { state.fields[k] = e.target.value; save(); } };
  renderItems();
  $("#addRow").onclick = () => { (state.fields.line_items ||= []).push({}); renderItems(); save(); };
}

function renderItems() {
  const body = $("#itemBody"); body.innerHTML = "";
  const items = state.fields.line_items || [];
  items.forEach((it, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = ITEM_COLS.map(([k]) =>
      `<td><input ${k !== "description" ? 'class="num"' : ""} data-i="${idx}" data-ik="${k}" value="${esc(it[k] ?? "")}" /></td>`
    ).join("") + `<td><button class="row-del" data-del="${idx}">✕</button></td>`;
    body.appendChild(tr);
  });
  body.oninput = (e) => { const i = e.target.dataset.i, k = e.target.dataset.ik; if (i != null) { state.fields.line_items[i][k] = e.target.value; save(); } };
  body.onclick = (e) => { const d = e.target.dataset.del; if (d != null) { state.fields.line_items.splice(+d, 1); renderItems(); save(); } };
}

async function saveRecord() {
  const payload = { source_filename: state.filename || "", fields: state.fields, job_id: state.jobId, status: "verified" };
  try {
    if (state.recordId) await api(`/records/${state.recordId}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    else { const r = await api("/records", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }); state.recordId = r.id; save(); }
    toast("Saved to records ✓");
    setTimeout(() => (location.hash = "#/records"), 600);
  } catch (e) { toast("Save failed: " + e.message, true); }
}

// ============================ RECORDS ============================
async function renderRecords() {
  setTop("Records", "Saved & verified invoices",
    `<input class="input searchbar" id="search" placeholder="Search…" />
     <a class="btn" href="/records.csv">⬇️ CSV</a>`);
  const v = $("#view");
  let rows = [];
  try { rows = await api("/records"); } catch (e) { v.innerHTML = `<div class="empty">Could not load records: ${esc(e.message)}</div>`; return; }
  if (!rows.length) { v.innerHTML = `<div class="empty"><div class="em-ico">▤</div><p>No saved invoices yet. Extract and verify one to get started.</p></div>`; return; }
  const draw = (list) => {
    v.innerHTML = `<div class="table-wrap"><table class="records"><thead><tr>
      <th>Invoice #</th><th>Vendor</th><th>Date</th><th class="mono">Amount due</th><th>Status</th><th>Source</th><th>Saved</th>
      </tr></thead><tbody>${list.map((r) => `<tr data-id="${r.id}">
        <td><b>${esc(r.invoice_number || "—")}</b></td><td>${esc(r.vendor_name || "—")}</td>
        <td>${esc(r.invoice_date || "—")}</td><td class="mono">${esc(r.amount_due || "—")}</td>
        <td><span class="badge ok">${esc(r.status)}</span></td>
        <td style="color:var(--muted)">${esc(r.source_filename || "")}</td>
        <td style="color:var(--faint)">${esc((r.created_at || "").slice(0, 16).replace("T", " "))}</td>
      </tr>`).join("")}</tbody></table></div>`;
    v.querySelectorAll("tr[data-id]").forEach((tr) => (tr.onclick = () => openRecord(tr.dataset.id)));
  };
  draw(rows);
  $("#search").oninput = (e) => {
    const q = e.target.value.toLowerCase();
    draw(rows.filter((r) => JSON.stringify(r).toLowerCase().includes(q)));
  };
}

async function openRecord(id) {
  const rec = await api(`/records/${id}`);
  const f = rec.fields || {};
  const order = SECTIONS.flatMap((s) => s.fields.map((x) => x));
  const rowsHtml = order.filter(([k]) => f[k] !== null && f[k] !== undefined && f[k] !== "")
    .map(([k, l]) => `<dt>${l}</dt><dd>${esc(f[k])}</dd>`).join("");
  const items = (f.line_items || []).map((it) => `<dd style="grid-column:1/-1">• ${esc(it.description || "")} — qty ${esc(it.quantity ?? "")} @ ${esc(it.unit_price ?? "")} = ${esc(it.amount ?? "")}</dd>`).join("");
  const bg = document.createElement("div"); bg.className = "modal-bg";
  bg.innerHTML = `<div class="modal">
    <div class="modal-head"><b>Invoice ${esc(f.invoice_number || rec.id)}</b>
      <div><button class="btn" id="editRec">Edit</button> <button class="btn btn-ghost" id="closeRec">✕</button></div></div>
    <dl class="kv">${rowsHtml}${items ? `<dt>Line items</dt><dd></dd>${items}` : ""}</dl></div>`;
  document.body.appendChild(bg);
  bg.onclick = (e) => { if (e.target === bg || e.target.id === "closeRec") bg.remove(); };
  $("#editRec", bg).onclick = () => {
    Object.assign(state, { fields: f, filename: rec.source_filename, recordId: rec.id, jobId: rec.job_id || null,
      numPages: rec.num_pages || 1, elements: rec.elements || [], status: "verified", confidence: 1 });
    save(); bg.remove(); location.hash = "#/verify";
  };
}

// ---- router ----
function route() {
  const r = (location.hash.replace(/^#\//, "") || "extract").split("/")[0];
  document.querySelectorAll(".nav-item").forEach((n) => n.classList.toggle("active", n.dataset.route === r));
  if (r === "verify") renderVerify();
  else if (r === "records") renderRecords();
  else renderExtract();
}
window.addEventListener("hashchange", route);
load();
route();
