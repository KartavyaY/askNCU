// askNCU admin panel. Everything shown here comes from /admin/api and is rendered
// with textContent only: document titles and feedback are untrusted text.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  banner: $("banner"),
  signin: $("signin"),
  notConfigured: $("not-configured"),
  signinForm: $("signin-form"),
  signinError: $("signin-error"),
  signinBtn: $("signin-btn"),
  signOut: $("sign-out"),
  panel: $("panel"),
  reindex: $("reindex"),
  indexStatus: $("index-status"),
  indexIssues: $("index-issues"),
  fileInput: $("file-input"),
  dropzone: $("dropzone"),
  uploads: $("uploads"),
  docs: $("docs"),
  docsEmpty: $("docs-empty"),
  feedback: $("feedback"),
  fbEmpty: $("fb-empty"),
};

const TYPE_LABEL = { pdf: "PDF", docx: "Word", faq: "FAQ sheet" };
let limits = { maxBytes: 20 * 1024 * 1024, maxMb: 20, allowed: [".pdf", ".docx", ".csv", ".xlsx"] };
let pollTimer = null;
let wasRunning = false;
let fbRating = "down";

/* ---------- helpers ---------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null && c !== false) node.append(c);
  return node;
}

function when(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function size(bytes) {
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function showBanner(text) {
  els.banner.textContent = text || "";
  els.banner.hidden = !text;
}

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(method, url, { json, body, headers = {} } = {}) {
  const opts = { method, credentials: "same-origin", headers: { "X-AskNCU-Admin": "1", ...headers } };
  if (json !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(json);
  } else if (body !== undefined) {
    opts.body = body;
  }
  let r;
  try {
    r = await fetch(url, opts);
  } catch {
    throw new ApiError(0, "Couldn't reach the askNCU server.");
  }
  let data = null;
  try { data = await r.json(); } catch { /* empty or non-JSON body */ }
  if (!r.ok) {
    const detail = data && typeof data.detail === "string" ? data.detail : `Request failed (${r.status}).`;
    if (r.status === 401 && !url.endsWith("/login")) showSignIn(true);
    throw new ApiError(r.status, detail);
  }
  return data;
}

/* ---------- session ---------- */

function showSignIn(configured) {
  stopPolling();
  els.panel.hidden = true;
  els.signOut.hidden = true;
  els.signin.hidden = false;
  els.notConfigured.hidden = configured;
  els.signinForm.hidden = !configured;
  if (configured) $("username").focus();
}

function showPanel() {
  els.signin.hidden = true;
  els.panel.hidden = false;
  els.signOut.hidden = false;
  refreshDocuments();
  refreshFeedback();
}

async function init() {
  try {
    const s = await api("GET", "/admin/api/session");
    if (s.signed_in) showPanel();
    else showSignIn(s.configured);
  } catch (e) {
    showBanner(e.message);
  }
}

els.signinForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.signinError.textContent = "";
  const username = $("username").value.trim();
  const password = $("password").value;
  if (!username || !password) {
    els.signinError.textContent = "Enter your username and password.";
    return;
  }
  els.signinBtn.disabled = true;
  try {
    await api("POST", "/admin/api/login", { json: { username, password } });
    $("password").value = "";
    showBanner("");
    showPanel();
  } catch (err) {
    els.signinError.textContent = err.message;
    $("password").select();
  } finally {
    els.signinBtn.disabled = false;
  }
});

els.signOut.addEventListener("click", async () => {
  try { await api("POST", "/admin/api/logout"); } catch { /* signed out anyway */ }
  showSignIn(true);
});

/* ---------- documents + index status ---------- */

function renderStatus(ix) {
  const status = els.indexStatus;
  status.replaceChildren();
  els.indexIssues.replaceChildren();
  const busy = ix.running || ix.queued;
  els.reindex.disabled = busy;
  if (busy) {
    status.append(el("span", { class: "spinner", "aria-hidden": "true" }),
      ix.queued ? "Re-indexing… (a run is queued)" : "Re-indexing… New and changed documents are being read and embedded.");
    return;
  }
  if (ix.failed) {
    status.textContent = ix.summary || "Re-index failed.";
    return;
  }
  if (!ix.finished_at) {
    status.textContent = "Not re-indexed since the server started.";
    return;
  }
  status.textContent = `Last re-index ${when(ix.finished_at)}: ${ix.summary}`;
  const report = ix.report || {};
  for (const msg of report.errors || []) els.indexIssues.append(el("li", { class: "err", text: `Error: ${msg}` }));
  for (const msg of report.warnings || []) els.indexIssues.append(el("li", { text: `Warning: ${msg}` }));
}

function renderDocs(docs) {
  els.docs.replaceChildren();
  els.docsEmpty.hidden = docs.length > 0;
  for (const d of docs) {
    const meta = el("div", { class: "doc-meta" },
      el("span", { class: "pill", text: TYPE_LABEL[d.type] || d.type }));
    if (d.status === "indexed") {
      meta.append(el("span", { text: `${d.chunks} chunk${d.chunks === 1 ? "" : "s"}` }));
      if (d.indexed_at) meta.append(el("span", { text: `indexed ${when(d.indexed_at)}` }));
    } else if (d.status === "not_indexed") {
      meta.append(el("span", { class: "pill warn", text: "Not indexed" }));
    } else {
      meta.append(el("span", { class: "pill warn", text: "File missing" }),
        el("span", { text: `${d.chunks} chunks still indexed; delete it here or restore the file` }));
    }
    if (d.size != null) meta.append(el("span", { text: size(d.size) }));
    if (d.added_at) meta.append(el("span", { text: `added ${when(d.added_at)}` }));

    const del = el("button", { type: "button", class: "danger-btn", "aria-label": `Delete ${d.title}`, text: "Delete" });
    del.addEventListener("click", () => deleteDoc(d, del));

    els.docs.append(el("li", { class: "doc" },
      el("div", { class: "doc-title", text: d.title, title: d.file }), del, meta));
  }
}

async function refreshDocuments() {
  try {
    const data = await api("GET", "/admin/api/documents");
    limits = {
      maxMb: data.max_upload_mb,
      maxBytes: data.max_upload_mb * 1024 * 1024,
      allowed: data.allowed,
    };
    renderDocs(data.documents);
    renderStatus(data.indexer);
    handleRunning(data.indexer.running || data.indexer.queued);
  } catch (e) {
    if (e.status !== 401) showBanner(e.message);
  }
}

function handleRunning(running) {
  if (running) startPolling();
  else stopPolling();
  wasRunning = running;
}

function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const ix = await api("GET", "/admin/api/reindex");
      renderStatus(ix);
      if (!ix.running && !ix.queued) {
        stopPolling();
        if (wasRunning) refreshDocuments();
        wasRunning = false;
      }
    } catch (e) {
      stopPolling();
      if (e.status !== 401) showBanner(e.message);
    }
  }, 2000);
}

function stopPolling() {
  clearInterval(pollTimer);
  pollTimer = null;
}

els.reindex.addEventListener("click", async () => {
  els.reindex.disabled = true;
  try {
    const r = await api("POST", "/admin/api/reindex");
    renderStatus(r.indexer);
    wasRunning = true;
    startPolling();
  } catch (e) {
    els.reindex.disabled = false;
    if (e.status !== 401) showBanner(e.message);
  }
});

async function deleteDoc(doc, button) {
  if (!window.confirm(`Delete "${doc.title}"?\n\nThe file is removed from the server and askNCU stops using it right away. This can't be undone.`)) return;
  button.disabled = true;
  try {
    await api("DELETE", `/admin/api/documents/${encodeURIComponent(doc.doc_id)}`);
    showBanner("");
    refreshDocuments();
  } catch (e) {
    button.disabled = false;
    if (e.status !== 401) showBanner(e.message);
  }
}

/* ---------- uploads ---------- */

function extOf(name) {
  const i = name.lastIndexOf(".");
  return i < 0 ? "" : name.slice(i).toLowerCase();
}

async function uploadFile(file) {
  const row = el("li", { text: `Uploading ${file.name}…` });
  els.uploads.append(row);
  const fail = (msg) => { row.className = "error"; row.textContent = `${file.name}: ${msg}`; };

  if (!limits.allowed.includes(extOf(file.name))) return fail("only PDF, DOCX, CSV and XLSX files can be uploaded.");
  if (file.size > limits.maxBytes) return fail(`too big (${size(file.size)}); the limit is ${limits.maxMb} MB.`);
  if (file.size === 0) return fail("the file is empty.");

  try {
    await api("POST", `/admin/api/documents?filename=${encodeURIComponent(file.name)}`, {
      body: file,
      headers: { "Content-Type": "application/octet-stream" },
    });
    row.textContent = `${file.name}: uploaded. Indexing now; it can be asked about once indexing finishes.`;
    setTimeout(() => row.remove(), 8000);
  } catch (e) {
    fail(e.message);
  }
}

async function uploadFiles(files) {
  els.uploads.querySelectorAll("li.error").forEach((li) => li.remove()); // old failures
  for (const f of files) await uploadFile(f); // one at a time keeps it simple
  refreshDocuments();
}

els.fileInput.addEventListener("change", () => {
  const files = [...els.fileInput.files];
  els.fileInput.value = "";
  if (files.length) uploadFiles(files);
});

let dragDepth = 0;
document.addEventListener("dragenter", (e) => {
  if (els.panel.hidden || !e.dataTransfer?.types.includes("Files")) return;
  dragDepth++;
  els.dropzone.hidden = false;
});
document.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) els.dropzone.hidden = true;
});
document.addEventListener("dragover", (e) => { if (!els.panel.hidden) e.preventDefault(); });
document.addEventListener("drop", (e) => {
  if (els.panel.hidden) return;
  e.preventDefault();
  dragDepth = 0;
  els.dropzone.hidden = true;
  const files = [...(e.dataTransfer?.files || [])];
  if (files.length) uploadFiles(files);
});

/* ---------- feedback ---------- */

function renderFeedback(rows) {
  els.feedback.replaceChildren();
  els.fbEmpty.hidden = rows.length > 0;
  for (const f of rows) {
    const sources = (f.sources || []).map((s) => `[${s.n}] ${s.label}`).join("; ");
    els.feedback.append(el("li", { class: "fb-item" },
      el("p", { class: "fb-q", text: `${f.rating === "up" ? "👍" : "👎"} ${f.question}` }),
      el("p", { class: "fb-a", text: f.answer }),
      el("div", { class: "fb-meta" },
        el("span", { text: when(f.created_at) }),
        el("span", { text: sources ? `Sources: ${sources}` : "No sources cited" }))));
  }
}

async function refreshFeedback() {
  try {
    const data = await api("GET", `/admin/api/feedback?rating=${fbRating}`);
    renderFeedback(data.feedback);
  } catch (e) {
    if (e.status !== 401) showBanner(e.message);
  }
}

for (const btn of document.querySelectorAll(".seg-btn")) {
  btn.addEventListener("click", () => {
    fbRating = btn.dataset.rating;
    for (const b of document.querySelectorAll(".seg-btn")) b.setAttribute("aria-pressed", String(b === btn));
    refreshFeedback();
  });
}

init();
