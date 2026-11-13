// askNCU chat page. Talks to POST /chat (server-sent events) and POST /feedback.
"use strict";

const MAX_CHARS = 1000; // server limit for a question
const HISTORY_TURNS = 6; // turns sent with each question
const HISTORY_TURN_CHARS = 4000; // server rejects longer history turns
const NOT_VERIFIED = "Not verified against NCU documents";

const els = {
  empty: document.getElementById("empty"),
  log: document.getElementById("log"),
  announcer: document.getElementById("announcer"),
  form: document.getElementById("composer"),
  input: document.getElementById("question"),
  send: document.getElementById("send"),
  counter: document.getElementById("counter"),
  newChat: document.getElementById("new-chat"),
};

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const turns = []; // [{role, content}] — only completed exchanges
let controller = null; // AbortController of the running request
let stickToBottom = true;
let msgCounter = 0;

/* ---------- small helpers ---------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

function svg(path, extra = "") {
  const wrap = document.createElement("span");
  wrap.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" ${extra}>${path}</svg>`;
  return wrap.firstChild;
}

const ICONS = {
  up: '<path d="M7 11v9H4v-9h3zm0 0l4-8a2 2 0 0 1 2 2v4h5.5a2 2 0 0 1 2 2.3l-1.2 6.5A2 2 0 0 1 17.3 20H7"/>',
  down: '<path d="M7 13V4H4v9h3zm0 0l4 8a2 2 0 0 0 2-2v-4h5.5a2 2 0 0 0 2-2.3l-1.2-6.5A2 2 0 0 0 17.3 4H7"/>',
  warn: '<path d="M12 3l9.5 17h-19L12 3z"/><path d="M12 10v4M12 17v.5"/>',
};

// escapeHtml, renderMarkdown and sseEvents come from lib.js.

/* ---------- scrolling ---------- */

function nearBottom() {
  const doc = document.documentElement;
  return doc.scrollHeight - (window.scrollY + window.innerHeight) < 80;
}
window.addEventListener("scroll", () => { stickToBottom = nearBottom(); }, { passive: true });

function scrollToBottom(force = false) {
  if (force || stickToBottom) {
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "auto" });
  }
}

/* ---------- composer ---------- */

function updateComposer() {
  const len = els.input.value.trim().length;
  const streaming = controller !== null;
  els.send.disabled = !streaming && len === 0;
  els.send.classList.toggle("stop", streaming);
  els.send.setAttribute("aria-label", streaming ? "Stop answering" : "Send question");
  const raw = els.input.value.length;
  els.counter.textContent = raw > MAX_CHARS * 0.8 ? `${raw}/${MAX_CHARS}` : "";
  els.counter.classList.toggle("over", raw >= MAX_CHARS);
}

function autoGrow() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 160)}px`;
  els.input.style.overflowY = els.input.scrollHeight > 160 ? "auto" : "hidden";
}

els.input.addEventListener("input", () => { autoGrow(); updateComposer(); });
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (controller === null) els.form.requestSubmit();
  }
});
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (controller !== null) { controller.abort(); return; }
  const q = els.input.value.trim();
  if (!q) return;
  els.input.value = "";
  autoGrow();
  ask(q);
});

for (const btn of document.querySelectorAll(".example")) {
  btn.addEventListener("click", () => { if (controller === null) ask(btn.textContent.trim()); });
}

els.newChat.addEventListener("click", () => {
  if (controller !== null) controller.abort();
  turns.length = 0;
  els.log.replaceChildren();
  els.empty.hidden = false;
  els.newChat.hidden = true;
  els.input.focus();
});

window.addEventListener("pagehide", () => { if (controller !== null) controller.abort(); });

/* ---------- messages ---------- */

function addUser(text) {
  const node = el("div", { class: "msg user" }, el("div", { class: "bubble", text }));
  els.log.append(node);
  return node;
}

function addBot() {
  const id = `m${++msgCounter}`;
  const bubble = el("div", { class: "bubble streaming", "aria-busy": "true" });
  const typing = el("span", { class: "typing" },
    el("span"), el("span"), el("span"));
  bubble.append(typing);
  const node = el("div", { class: "msg bot", id }, bubble);
  els.log.append(node);
  return { id, node, bubble };
}

function showNotice(bot, message, question) {
  if (!bot.node.isConnected) return; // e.g. "New chat" cleared the log mid-stream
  bot.node.classList.add("notice");
  bot.bubble.classList.remove("streaming");
  bot.bubble.removeAttribute("aria-busy");
  bot.bubble.replaceChildren(el("p", { text: message }));
  const retry = el("button", { type: "button", class: "retry", text: "Retry" });
  retry.addEventListener("click", () => {
    if (controller !== null) return;
    bot.node.previousElementSibling?.remove(); // the user bubble
    bot.node.remove();
    if (els.input.value.trim() === question) { els.input.value = ""; autoGrow(); }
    ask(question); // with the history as it is now
  });
  bot.node.append(retry);
  els.announcer.textContent = message;
  // Keep the question handy so it can be edited and resent.
  if (!els.input.value.trim()) { els.input.value = question; autoGrow(); }
}

function renderDone(bot, question, done) {
  const sources = Array.isArray(done.sources) ? done.sources : [];
  const nums = new Set(sources.map((s) => s.n));
  bot.bubble.classList.remove("streaming");
  bot.bubble.removeAttribute("aria-busy");
  bot.bubble.innerHTML = renderMarkdown(done.answer || "", nums, bot.id);

  for (const btn of bot.bubble.querySelectorAll(".cite")) {
    btn.addEventListener("click", () => focusSource(btn.dataset.target));
  }

  if (done.no_match) {
    bot.node.classList.add("info");
    bot.node.append(el("div", { class: "meta" },
      el("span", { text: "Try rephrasing your question, or contact the relevant NCU office." })));
  } else if (sources.length) {
    const list = el("ul", { class: "sources", "aria-label": "Sources" });
    for (const s of sources) {
      const id = `${bot.id}-src-${s.n}`;
      const link = sourceLink(s);
      if (!link) { // no doc_id (older history): plain text, as before
        list.append(el("li", { class: "source", id, title: s.label, tabindex: "-1" },
          el("span", { class: "n", text: `[${s.n}]` }),
          el("span", { class: "label", text: s.label })));
        continue;
      }
      // The link itself carries the id, so a [n] marker in the answer scrolls to and focuses it.
      const attrs = { class: "source", id, href: link.href,
        "aria-label": link.ariaLabel, rel: "noopener" };
      attrs.target = "_blank"; // a download link opens no new tab in practice; the PDF does
      if (!link.pdf) attrs.download = "";
      list.append(el("li", {}, el("a", attrs,
        el("span", { class: "n", text: `[${s.n}]` }),
        el("span", { class: "label", text: s.label }),
        el("span", { class: "act", "aria-hidden": "true", text: link.pdf ? "↗" : "↓" }))));
    }
    bot.node.append(list);
  }

  const meta = el("div", { class: "meta" });
  if (!done.verified && !done.no_match) {
    meta.append(el("span", { class: "badge" }, svg(ICONS.warn), NOT_VERIFIED));
  }
  if (done.truncated) {
    meta.append(el("span", { class: "badge" }, svg(ICONS.warn), "This answer may be incomplete"));
  }
  meta.append(feedbackButtons(question, done));
  bot.node.append(meta);

  const plain = bot.bubble.cloneNode(true);
  plain.querySelectorAll(".cite").forEach((c) => c.remove());
  plain.querySelectorAll("p, li, tr, th, td").forEach((n) => n.append(" "));
  const spoken = plain.textContent.replace(/\s+/g, " ").trim();
  const flags = [
    !done.verified && !done.no_match ? NOT_VERIFIED + "." : "",
    done.truncated ? "This answer may be incomplete." : "",
  ].filter(Boolean).join(" ");
  els.announcer.textContent = `askNCU: ${spoken} ${flags}`.trim();
}

function focusSource(id) {
  const chip = document.getElementById(id);
  if (!chip) return;
  chip.scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
  chip.focus({ preventScroll: true });
  chip.classList.remove("flash");
  void chip.offsetWidth; // restart the highlight
  chip.classList.add("flash");
  setTimeout(() => chip.classList.remove("flash"), 1600);
}

function feedbackButtons(question, done) {
  const wrap = el("div", { class: "actions" });
  const status = el("span", { class: "thanks", role: "status" });
  const make = (rating, label) => {
    const b = el("button", { type: "button", class: "fb", "aria-label": label, "aria-pressed": "false", title: label },
      svg(ICONS[rating]));
    b.addEventListener("click", () => sendFeedback(rating, b, wrap, status, question, done));
    return b;
  };
  wrap.append(status, make("up", "Helpful"), make("down", "Not helpful, report wrong answer"));
  return wrap;
}

async function sendFeedback(rating, button, wrap, status, question, done) {
  const buttons = wrap.querySelectorAll(".fb");
  buttons.forEach((b) => { b.disabled = true; });
  try {
    const r = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rating,
        question,
        answer: done.answer,
        sources: (done.sources || []).map((s) => ({ n: s.n, label: s.label })),
      }),
    });
    if (!r.ok) throw new Error(String(r.status));
    button.setAttribute("aria-pressed", "true");
    status.textContent = "Thanks";
  } catch {
    buttons.forEach((b) => { b.disabled = false; });
    status.textContent = "Couldn't send, try again";
  }
}

/* ---------- streaming ---------- */

function historyPayload(turns) {
  return turns.slice(-HISTORY_TURNS).map((t) => ({
    role: t.role,
    content: t.content.slice(0, HISTORY_TURN_CHARS),
  }));
}

async function ask(question, turnHistory = turns.slice()) {
  els.empty.hidden = true;
  els.newChat.hidden = false;
  addUser(question);
  const bot = addBot();
  stickToBottom = true;
  scrollToBottom(true);

  controller = new AbortController();
  updateComposer();
  let text = "";
  let finished = false;
  let reached = false; // the server replied: a later failure is not a network problem

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question, history: historyPayload(turnHistory) }),
      signal: controller.signal,
    });
    reached = true;
    if (response.status === 422 || response.status === 413) {
      showNotice(bot, `That question is too long or couldn't be read. Please keep it under ${MAX_CHARS} characters.`, question);
      finished = true;
    } else if (!response.ok || !response.body) {
      showNotice(bot, "askNCU couldn't answer right now. Please try again in a moment.", question);
      finished = true;
    } else {
      for await (const ev of sseEvents(response.body)) {
        if (ev.type === "delta" && typeof ev.text === "string") {
          if (!text) bot.bubble.replaceChildren();
          text += ev.text;
          bot.bubble.textContent = text; // plain text while streaming
          scrollToBottom();
        } else if (ev.type === "done") {
          try {
            renderDone(bot, question, ev);
          } catch (renderErr) {
            // A page bug (e.g. a stale cached lib.js), not the network: say so honestly.
            console.error(renderErr);
            showNotice(bot, "askNCU couldn't show this answer. Reload the page (Ctrl+Shift+R or Cmd+Shift+R) and try again.", question);
            finished = true;
            break;
          }
          turns.push({ role: "user", content: question }, { role: "assistant", content: ev.answer || "" });
          finished = true;
          break; // nothing after "done" may replace the verified answer
        } else if (ev.type === "error") {
          showNotice(bot, ev.message || "Something went wrong. Please try again.", question);
          finished = true;
          break;
        }
      }
      if (!finished) {
        showNotice(bot, "The connection was interrupted before the answer finished. Please try again.", question);
        finished = true;
      }
    }
  } catch (err) {
    if (!finished) {
      if (err && err.name === "AbortError") {
        showNotice(bot, "Stopped. This partial answer wasn't checked, so it isn't shown.", question);
      } else if (reached) {
        console.error(err);
        showNotice(bot, "The connection was interrupted before the answer finished. Please try again.", question);
      } else {
        showNotice(bot, "Couldn't reach askNCU. Check your connection to the campus network and try again.", question);
      }
    }
  } finally {
    controller = null;
    updateComposer();
    scrollToBottom();
  }
}

updateComposer();
