// askNCU page helpers with no DOM access: safe Markdown and SSE parsing.
// Loaded before app.js in the browser; tests/test_web_js.py runs it in node.
"use strict";

const MAX_CITATION = 50; // same as askncu/chat/citations.py: bigger [n] are text, e.g. [2024]

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* ---------- safe Markdown subset ---------- */
// Input is untrusted LLM text. Everything is HTML-escaped first; only our own
// tags are added afterwards. No links or images are ever produced.

function inline(escaped, validNums, msgId) {
  let out = escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\[(\d+)\]/g, (m, num) => {
    const n = Number(num);
    if (n > MAX_CITATION) return m; // not a citation (the server keeps these as text)
    if (!validNums.has(n)) return ""; // never show a citation the server didn't verify
    return `<button type="button" class="cite" data-target="${msgId}-src-${n}" aria-label="Source ${n}">${n}</button>`;
  });
  return out;
}

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split("|").map((c) => c.trim());
}

const isTableLine = (l) => /^\s*\|.*\|\s*$/.test(l);
const isSeparator = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
const UL = /^\s*[-*•]\s+(.*)$/;
const OL = /^\s*(\d+)[.)]\s+(.*)$/;

function renderMarkdown(text, validNums, msgId) {
  const lines = escapeHtml(text.replace(/\r\n?/g, "\n")).split("\n");
  const html = [];
  let para = [];
  const fmt = (s) => inline(s, validNums, msgId);
  const flushPara = () => {
    if (para.length) html.push(`<p>${para.map(fmt).join("<br>")}</p>`);
    para = [];
  };

  for (let i = 0; i < lines.length; ) {
    const line = lines[i];
    if (!line.trim()) { flushPara(); i++; continue; }

    if (isTableLine(line)) {
      flushPara();
      const rows = [];
      while (i < lines.length && isTableLine(lines[i])) rows.push(lines[i++]);
      const hasHeader = rows.length > 1 && isSeparator(rows[1]);
      const body = rows.filter((r, idx) => !(hasHeader && idx === 1) && !isSeparator(r));
      let t = '<div class="table-wrap" tabindex="0" role="region" aria-label="Table"><table>';
      body.forEach((r, idx) => {
        const tag = hasHeader && idx === 0 ? "th" : "td";
        const cells = splitRow(r).map((c) => `<${tag}>${fmt(c)}</${tag}>`).join("");
        t += idx === 0 && hasHeader ? `<thead><tr>${cells}</tr></thead><tbody>` : `<tr>${cells}</tr>`;
      });
      t += hasHeader ? "</tbody></table></div>" : "</table></div>";
      html.push(t);
      continue;
    }

    if (UL.test(line) || OL.test(line)) {
      flushPara();
      const ordered = !UL.test(line);
      const re = ordered ? OL : UL;
      const itemText = (l) => (ordered ? l.match(OL)[2] : l.match(UL)[1]);
      const start = ordered ? Number(line.match(OL)[1]) : 1;
      const items = [];
      while (i < lines.length) {
        const l = lines[i];
        if (re.test(l)) { items.push(itemText(l)); i++; continue; }
        // Indented continuation of the previous item.
        if (/^\s{2,}\S/.test(l) && !UL.test(l) && !OL.test(l) && !isTableLine(l)) {
          items[items.length - 1] += " " + l.trim();
          i++;
          continue;
        }
        // Blank lines between items of the same list keep the list open.
        if (!l.trim()) {
          let j = i;
          while (j < lines.length && !lines[j].trim()) j++;
          if (j < lines.length && re.test(lines[j])) { i = j; continue; }
        }
        break;
      }
      const tag = ordered ? "ol" : "ul";
      const startAttr = ordered && start !== 1 ? ` start="${start}"` : "";
      html.push(`<${tag}${startAttr}>${items.map((it) => `<li>${fmt(it)}</li>`).join("")}</${tag}>`);
      continue;
    }

    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    if (heading) { flushPara(); html.push(`<p><strong>${fmt(heading[1])}</strong></p>`); i++; continue; }

    para.push(line);
    i++;
  }
  flushPara();
  return html.join("");
}

/* ---------- server-sent events ---------- */

function parseSseBlock(raw) {
  const data = raw.split(/\r\n|\r|\n/).filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).replace(/^ /, "")).join("\n");
  if (!data) return null;
  try {
    const ev = JSON.parse(data);
    return ev && typeof ev === "object" ? ev : null;
  } catch {
    return null; // ignore a malformed event
  }
}

const SSE_BOUNDARY = /\r\n\r\n|\n\n|\r\r/;

async function* sseEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const drain = function* () {
    let m;
    while ((m = SSE_BOUNDARY.exec(buffer)) !== null) {
      // A lone "\r" at the very end may be the first half of "\r\n": wait for more.
      const raw = buffer.slice(0, m.index);
      buffer = buffer.slice(m.index + m[0].length);
      const ev = parseSseBlock(raw);
      if (ev) yield ev;
    }
  };
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // Don't split on "\r\r" if the second "\r" may start a "\r\n".
    if (buffer.endsWith("\r") && !buffer.endsWith("\r\n\r\n")) {
      const keep = buffer.slice(-1);
      buffer = buffer.slice(0, -1);
      yield* drain();
      buffer += keep;
    } else {
      yield* drain();
    }
  }
  buffer += decoder.decode();
  yield* drain();
  const last = parseSseBlock(buffer); // final event without a trailing blank line
  if (last) yield last;
}

/* ---------- source chips ---------- */
// How a source from `done.sources` opens its document. Returns null when it can't (no
// doc_id: older history, or an id that isn't 12 lowercase hex characters), so the chip
// stays plain text. A PDF opens in a new tab at the cited page; everything else downloads.
function sourceLink(s) {
  if (!s || typeof s.doc_id !== "string" || !/^[0-9a-f]{12}$/.test(s.doc_id)) return null;
  const pdf = typeof s.source === "string" && /\.pdf$/i.test(s.source);
  const page = Number.isInteger(s.page) && s.page > 0 ? s.page : null;
  const label = String(s.label || s.title || "document");
  // The accessible name starts with the visible text ("[2] FAQ_NCU, p.2"), then says what
  // the link does (WCAG 2.5.3 label in name).
  const visible = `[${s.n}] ${label}`;
  return {
    href: `/sources/${s.doc_id}` + (pdf && page ? `#page=${page}` : ""),
    pdf,
    ariaLabel: `${visible}, ${pdf ? "opens PDF in a new tab" : "downloads"}`,
  };
}

if (typeof module !== "undefined") {
  module.exports = { escapeHtml, inline, renderMarkdown, parseSseBlock, sseEvents, sourceLink };
}
