// FinCF labeler — a Streamlit custom component in plain JavaScript (no build step), declared in app.py.
// Protocol: Streamlit sends "streamlit:render" with the args of `labeler(...)`; we answer with
// "streamlit:setComponentValue" (one event per save / skip / prev) and "streamlit:setFrameHeight".
"use strict";

const $ = (id) => document.getElementById(id);
const S = {
  cfg: null, labels: [], byKey: {}, byName: {}, lexicon: {},
  doc: null, nonce: null, spans: [], tokens: [], pending: null, active: -1, linkOf: {},
  undo: [], redo: [], flag: false, seconds: 0, lastInput: Date.now(), dirty: false, waiting: false,
};

// ---------- Streamlit protocol
const post = (m) => window.parent.postMessage({ isStreamlitMessage: true, ...m }, "*");
const sendEvent = (action, extra = {}) => {
  S.waiting = true;
  post({ type: "streamlit:setComponentValue", dataType: "json",
         value: { event: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`, action, id: S.doc?.id, ...extra } });
};
let lastHeight = 0;
function fitHeight() {
  const h = Math.ceil(document.body.scrollHeight) + 4;
  if (h !== lastHeight) { lastHeight = h; post({ type: "streamlit:setFrameHeight", height: h }); }
}
new ResizeObserver(fitHeight).observe(document.body);

function status(msg, err = false) {
  $("status").textContent = msg;
  $("status").className = "small" + (err ? " err" : "");
}

// ---------- tokens and offsets
// Words for snapping: letters/digits, with decimal and thousands separators inside numbers ("30.8", "1,200");
// hyphens and apostrophes separate words, so "Helsinki-based" -> "Helsinki" and "Nokia's" -> "Nokia".
function tokenize(text) {
  const out = [], re = /[\p{L}\p{N}]+(?:[.,]\p{N}+)*|\S/gu;
  let m;
  while ((m = re.exec(text))) out.push([m.index, m.index + m[0].length]);
  return out;
}

function snap(a, b) {
  const t = S.doc.text;
  while (a < b && /\s/.test(t[a])) a++;
  while (b > a && /\s/.test(t[b - 1])) b--;
  if (a >= b) return null;
  if (!$("snap").checked) return [a, b];
  for (const [s, e] of S.tokens) {
    if (s <= a && a < e) a = s;
    if (s < b && b <= e) b = e;
  }
  return [a, b];
}

// Character offset of a DOM position inside #text. Every character lives in a .seg element with data-s.
function offsetOf(node, off) {
  if (node.nodeType === Node.TEXT_NODE) {
    const seg = node.parentElement.closest(".seg");
    if (seg) return +seg.dataset.s + off;
    node = node.parentElement;
    off = 0;
  }
  if (node === $("text")) {
    const segs = node.querySelectorAll(".seg");
    if (!segs.length) return 0;
    const child = node.childNodes[off];
    const seg = child && (child.classList?.contains("seg") ? child : child.querySelector?.(".seg"));
    return seg ? +seg.dataset.s : S.doc.text.length;
  }
  const seg = node.closest(".seg");
  if (seg) return +seg.dataset.s + (off > 0 ? seg.textContent.length : 0);
  const mark = node.closest("mark");
  if (mark) { const sp = S.spans[+mark.dataset.i]; return off > 0 ? sp.end : sp.start; }
  return 0;
}

// ---------- span edits (every edit is undoable)
function snapshot() { return JSON.stringify({ spans: S.spans, flag: S.flag }); }
function edit(fn) {
  S.undo.push(snapshot());
  if (S.undo.length > 300) S.undo.shift();
  S.redo = [];
  fn();
  S.spans.sort((x, y) => x.start - y.start);
  S.dirty = true;
  saveDraft();
  render();
}
function restore(from, to) {
  if (!from.length) return;
  to.push(snapshot());
  const s = JSON.parse(from.pop());
  S.spans = s.spans; S.flag = s.flag; S.active = -1;
  render();
}

const overlaps = (sp, a, b) => sp.start < b && a < sp.end;

function addSpan(a, b, label, { all = false } = {}) {
  const t = S.doc.text, surface = t.slice(a, b);
  const ranges = [[a, b]];
  if (all) {
    for (let i = t.indexOf(surface); i >= 0; i = t.indexOf(surface, i + 1)) {
      const j = i + surface.length;
      const wordEdge = !/[\p{L}\p{N}]/u.test(t[i - 1] || "") && !/[\p{L}\p{N}]/u.test(t[j] || "");
      // spans replaced by the new one (overlapping [a, b)) do not block other occurrences
      if (i !== a && wordEdge && !S.spans.some((sp) => !overlaps(sp, a, b) && overlaps(sp, i, j))) ranges.push([i, j]);
    }
  }
  let made = null;
  edit(() => {
    for (const [x, y] of ranges) {
      S.spans = S.spans.filter((sp) => !overlaps(sp, x, y));
      const sp = { start: x, end: y, label, firm: S.linkOf[t.slice(x, y)] || "", origin: "manual", confirmed: true };
      S.spans.push(sp);
      made = made || sp;
    }
    S.pending = null;
  });
  S.active = S.spans.indexOf(made);
  render();
  if (ranges.length > 1) status(`labelled ${ranges.length} occurrences of “${surface}” as ${label}`);
}

function relabel(i, label) {
  edit(() => { Object.assign(S.spans[i], { label, confirmed: true }); });
}

function labelKey(label, shift) {
  if (S.pending) addSpan(S.pending[0], S.pending[1], label, { all: shift });
  else if (S.active >= 0) {
    const sp = S.spans[S.active];
    if (shift) addSpan(sp.start, sp.end, label, { all: true });
    else relabel(S.active, label);
  } else status("select text first (or click a span), then press a number key");
}

// The firm a mention names (factset_identifier, "" = none); every mention with the same text follows.
function setFirm(sp, firm) {
  const surface = S.doc.text.slice(sp.start, sp.end);
  edit(() => {
    for (const o of S.spans) if (o === sp || S.doc.text.slice(o.start, o.end) === surface) o.firm = firm;
    sp.confirmed = true;
  });
  S.linkOf[surface] = firm;
  S.active = S.spans.indexOf(sp);
  render();
  status(firm ? `“${surface}” → ${firm}` : `“${surface}” names no firm`);
}

function removeActive() {
  if (S.active < 0) return;
  const i = S.active;
  edit(() => { S.spans.splice(i, 1); });
  S.active = Math.min(i, S.spans.length - 1);
  render();
}

// Move one edge of the active span by a word (dir = +1 / -1).
function moveEdge(which, dir) {
  if (S.active < 0) return;
  const sp = S.spans[S.active], tk = S.tokens;
  let a = sp.start, b = sp.end;
  if (which === "end") {
    const nxt = dir > 0 ? tk.find(([s]) => s >= b) : [...tk].reverse().find(([, e]) => e < b && e > a);
    if (!nxt) return;
    b = nxt[1];
  } else {
    const nxt = dir < 0 ? [...tk].reverse().find(([, e]) => e <= a) : tk.find(([s]) => s > a && s < b);
    if (!nxt) return;
    a = nxt[0];
  }
  if (S.spans.some((o, j) => j !== S.active && overlaps(o, a, b))) return status("would overlap another span", true);
  edit(() => { Object.assign(sp, { start: a, end: b, confirmed: true }); });
  S.active = S.spans.indexOf(sp);
  render();
}

function cycle(dir) {
  if (!S.spans.length) return;
  S.pending = null;
  S.active = S.active < 0 ? (dir > 0 ? 0 : S.spans.length - 1) : (S.active + dir + S.spans.length) % S.spans.length;
  render();
  scrollToActive();
}

function confirmAndNext() {
  if (S.active >= 0 && !S.spans[S.active].confirmed) {
    const i = S.active;
    edit(() => { S.spans[i].confirmed = true; });
  }
  const n = S.spans.length;
  for (let k = 1; k <= n; k++) {
    const j = ((S.active < 0 ? -1 : S.active) + k) % n;
    if (!S.spans[j].confirmed) { S.active = j; render(); return scrollToActive(); }
  }
  S.active = -1;
  render();
  status("all spans confirmed — Enter saves");
}

function scrollToActive() {
  document.querySelector("mark.active")?.scrollIntoView({ block: "nearest" });
}

// ---------- rendering
function render() {
  const t = S.doc.text, box = $("text");
  const cuts = new Set([0, t.length]);
  for (const [a, b] of S.tokens) { cuts.add(a); cuts.add(b); }
  for (const sp of S.spans) { cuts.add(sp.start); cuts.add(sp.end); }
  if (S.pending) { cuts.add(S.pending[0]); cuts.add(S.pending[1]); }
  const pts = [...cuts].sort((x, y) => x - y);
  const low = S.cfg.low_confidence;
  let html = "", open = -1;
  for (let k = 0; k + 1 < pts.length; k++) {
    const a = pts[k], b = pts[k + 1];
    const i = S.spans.findIndex((sp) => sp.start <= a && b <= sp.end);
    if (i !== open) {
      if (open >= 0) html += "</mark>";
      if (i >= 0) {
        const sp = S.spans[i], L = S.byName[sp.label] || { color: "#888", key: "" };
        const cls = ["ent", sp.confirmed ? "" : "proposed", i === S.active ? "active" : "", sp.firm ? "target" : "",
          !sp.confirmed && sp.score != null && sp.score < low ? "unsure" : ""].filter(Boolean).join(" ");
        html += `<mark class="${cls}" data-i="${i}" data-tag="${esc(sp.label)}" style="--c:${L.color}" title="${esc(sp.label)}${sp.firm ? " · " + esc(sp.firm) : ""}${sp.source ? " · " + esc(sp.source) : ""}${sp.score != null ? " · score " + sp.score : ""}">`;
      }
      open = i;
    }
    const pend = S.pending && S.pending[0] <= a && b <= S.pending[1];
    html += `<span class="seg${pend ? " pending" : ""}" data-s="${a}">${esc(t.slice(a, b))}</span>`;
  }
  if (open >= 0) html += "</mark>";
  box.innerHTML = html;
  renderSide();
  fitHeight();
}

function renderSide() {
  const counts = {};
  for (const sp of S.spans) counts[sp.label] = (counts[sp.label] || 0) + 1;
  const surface = S.pending ? S.doc.text.slice(S.pending[0], S.pending[1]) : null;
  const suggest = surface && S.lexicon[surface];
  $("legend").innerHTML = S.labels.map((L) => `<button data-label="${esc(L.name)}" style="--c:${L.color}" class="${suggest === L.name ? "suggest" : ""}" title="${esc(L.prompt)}${L.hint ? "\n" + esc(L.hint) : ""}">
      <span class="k">${esc(L.key)}</span><span>${esc(L.name)}<br><span class="p">${esc(L.prompt)}</span></span><span class="n">${counts[L.name] || ""}</span></button>`).join("");
  $("spans").innerHTML = S.spans.map((sp, i) => {
    const L = S.byName[sp.label] || { color: "#888" };
    return `<li data-i="${i}" class="${i === S.active ? "active" : ""} ${sp.confirmed ? "" : "proposed"}" style="--c:${L.color}">
      <span class="chip">${esc(sp.label)}</span><span class="t">${esc(S.doc.text.slice(sp.start, sp.end))}${sp.firm ? ` <span class="firm">→ ${esc(sp.firm)}</span>` : ""}</span>
      <span class="src">${sp.confirmed ? "" : esc(sp.source || "")}${sp.score != null && !sp.confirmed ? " " + sp.score.toFixed(2) : ""}</span></li>`;
  }).join("");
  const open = S.spans.filter((s) => !s.confirmed).length;
  $("spancount").textContent = `${S.spans.length}${open ? ` · ${open} unconfirmed` : ""}`;
  $("flag").classList.toggle("on", S.flag);
  const act = S.active >= 0 ? S.spans[S.active] : null;   // the firm the selected span names (any factset_identifier)
  $("linkbox").hidden = !act;
  if (act && document.activeElement !== $("firm")) $("firm").value = act.firm || "";
  if (suggest) status(`lexicon: “${surface}” is usually ${suggest}`);
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------- documents (chosen by Python; a new `nonce` means a new document or a new starting point)
function onRender(args, theme) {
  document.body.classList.toggle("dark", theme?.base === "dark");
  if (!S.cfg) {
    S.cfg = args.config;
    S.labels = S.cfg.labels;
    for (const L of S.labels) { S.byName[L.name] = L; if (L.key) S.byKey[L.key] = L; }
    $("snap").checked = JSON.parse(localStorage.getItem("fincf:snap") ?? String(S.cfg.snap_to_words));
  }
  S.cfg.can_save = args.config.can_save;
  if (args.message) status(args.message.text, args.message.error);
  if (!args.doc) {
    S.doc = null;
    $("text").innerHTML = `<p>${esc(args.empty || "Nothing to label.")}</p>`;
    return fitHeight();
  }
  if (args.doc.nonce !== S.nonce) loadDoc(args.doc, args.lexicon || {});
  S.waiting = false;
  fitHeight();
}

function loadDoc(d, lexicon) {
  S.doc = d; S.nonce = d.nonce; S.lexicon = lexicon;
  S.tokens = tokenize(d.text);
  S.spans = d.record ? d.record.spans.map((s) => ({ firm: "", ...s, origin: "record", confirmed: true }))
    : d.proposals.map((s) => ({ ...s, firm: s.firm || "", origin: "proposal", confirmed: false }));
  S.linkOf = {};   // surface -> firm, so a new span of a known name starts linked
  for (const sp of S.spans) if (sp.firm) S.linkOf[d.text.slice(sp.start, sp.end)] = sp.firm;
  $("firms").innerHTML = (d.candidates || []).map((f) => `<option value="${esc(f)}">`).join("");
  S.pending = null; S.active = -1; S.undo = []; S.redo = [];
  S.flag = !!d.record?.flag; S.seconds = 0; S.dirty = false;
  $("note").value = d.record?.note || "";
  let banner = d.banner || "";
  const draft = JSON.parse(localStorage.getItem("fincf:draft:" + d.id) || "null");
  if (draft && draft.text === d.text && draft.start_from === d.start_from) {
    S.spans = draft.spans; S.flag = draft.flag; $("note").value = draft.note; S.seconds = draft.seconds || 0;
    S.dirty = true; banner += " Restored your unsaved draft of this document.";
  }
  $("banner").hidden = !banner;
  $("banner").textContent = banner;
  $("docinfo").textContent = d.id + (d.firms?.length ? ` · tagged: ${d.firms.join(", ")}` : "") + (d.start_from === "blank" ? " · blind" : "");
  $("meta").textContent = Object.entries(d.meta).map(([k, v]) => `${k}: ${v}`).join(" · ");
  render();
  status(d.start_from === "proposals" ? `${d.proposals.length} proposals from ${S.cfg.layers.join(" > ")}` : "");
  document.body.focus();
}

function save() {
  if (!S.doc || S.waiting) return;
  if (!S.cfg.can_save) return status("enter your annotator name in the sidebar first", true);
  sendEvent("save", {
    start_from: S.doc.start_from, seconds: S.seconds, flag: S.flag, note: $("note").value,
    spans: S.spans.map(({ start, end, label, firm }) => ({ start, end, label, firm: firm || "" })),
  });
  localStorage.removeItem("fincf:draft:" + S.doc.id);
  S.dirty = false;
  status("saving…");
}

function leave(action) {
  if (!S.doc || S.waiting) return;
  // unsaved edits stay as a browser draft and are restored when the document is opened again
  sendEvent(action);
}

function saveDraft() {
  if (!S.doc) return;
  localStorage.setItem("fincf:draft:" + S.doc.id, JSON.stringify({ text: S.doc.text, start_from: S.doc.start_from,
    spans: S.spans, flag: S.flag, note: $("note").value, seconds: S.seconds }));
}

// ---------- events
function onMouseUp(e) {
  if (!S.doc) return;
  if (document.activeElement.tagName === "TEXTAREA") document.activeElement.blur();  // keys label again
  const sel = window.getSelection();
  if (!sel.rangeCount) return;
  const r = sel.getRangeAt(0);
  if (!$("text").contains(r.commonAncestorContainer)) return;
  if (sel.isCollapsed) {
    const m = e.target.closest("mark.ent");
    S.pending = null;
    S.active = m ? +m.dataset.i : -1;
    return render();
  }
  let a = offsetOf(r.startContainer, r.startOffset), b = offsetOf(r.endContainer, r.endOffset);
  if (a > b) [a, b] = [b, a];
  const snapped = e.altKey ? (a < b ? [a, b] : null) : snap(a, b);
  sel.removeAllRanges();
  S.active = -1;
  S.pending = snapped;
  render();
}

function onKey(e) {
  if (/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) {
    if (e.key === "Escape") document.activeElement.blur();
    return;
  }
  if (!S.doc) return;
  const mod = e.metaKey || e.ctrlKey;
  const digit = /^Digit([1-9])$/.exec(e.code) || /^Numpad([1-9])$/.exec(e.code);
  if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); return e.shiftKey ? restore(S.redo, S.undo) : restore(S.undo, S.redo); }
  if (mod) return;
  if (digit) {
    const L = S.byKey[digit[1]];
    if (L) { e.preventDefault(); labelKey(L.name, e.shiftKey); }
    return;
  }
  const k = e.key;
  if (k === "Tab") { e.preventDefault(); return cycle(e.shiftKey ? -1 : 1); }
  if (k === " ") { e.preventDefault(); return confirmAndNext(); }
  if (k === "Enter") { e.preventDefault(); return save(); }
  if (k === "Escape") { S.pending = null; S.active = -1; return render(); }
  if ((k === "Backspace" || k === "Delete") && e.shiftKey) { e.preventDefault(); return S.spans.length && edit(() => { S.spans = []; S.active = -1; }); }
  if (k === "Backspace" || k === "Delete") {
    e.preventDefault();
    if (S.pending) { const [a, b] = S.pending; edit(() => { S.spans = S.spans.filter((sp) => !overlaps(sp, a, b)); S.pending = null; }); }
    else removeActive();
    return;
  }
  if (e.shiftKey && (k === "ArrowRight" || k === "ArrowLeft")) { e.preventDefault(); return moveEdge(e.altKey ? "start" : "end", k === "ArrowRight" ? 1 : -1); }
  const lk = k.toLowerCase();
  if (lk === "t" && S.active >= 0) {   // cycle the span's firm through the article's tagged firms and none
    const sp = S.spans[S.active], opts = [...(S.doc.firms || []), ""];
    return setFirm(sp, opts[(opts.indexOf(sp.firm || "") + 1) % opts.length]);
  }
  if (lk === "a" && S.active >= 0) { const sp = S.spans[S.active]; return addSpan(sp.start, sp.end, sp.label, { all: true }); }
  if (lk === "f") return edit(() => { S.flag = !S.flag; });
  if (lk === "n") return leave("skip");
  if (lk === "p") return leave("prev");
}

// active time: counts seconds while the page is visible and there was input in the last 60 s
setInterval(() => {
  if (S.doc && document.visibilityState === "visible" && Date.now() - S.lastInput < 60000) {
    S.seconds++;
    $("timer").textContent = `${Math.floor(S.seconds / 60)}:${String(S.seconds % 60).padStart(2, "0")}`;
  }
}, 1000);
for (const ev of ["mousemove", "keydown", "mousedown", "wheel"]) addEventListener(ev, () => { S.lastInput = Date.now(); }, { passive: true });

$("text").addEventListener("mouseup", onMouseUp);
document.addEventListener("keydown", onKey);
addEventListener("focus", () => document.body.classList.remove("unfocused"));
addEventListener("blur", () => document.body.classList.add("unfocused"));
$("legend").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) labelKey(b.dataset.label, e.shiftKey); });
$("spans").addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) { S.active = +li.dataset.i; S.pending = null; render(); scrollToActive(); } });
$("save").onclick = save;
$("skip").onclick = () => leave("skip");
$("prev").onclick = () => leave("prev");
$("flag").onclick = () => edit(() => { S.flag = !S.flag; });
$("clear").onclick = () => edit(() => { S.spans = []; S.active = -1; });
$("snap").addEventListener("change", () => localStorage.setItem("fincf:snap", $("snap").checked));
$("note").addEventListener("input", () => { S.dirty = true; saveDraft(); });
$("firm").addEventListener("change", () => { if (S.active >= 0) setFirm(S.spans[S.active], $("firm").value.trim()); $("firm").blur(); });
$("help").addEventListener("toggle", fitHeight);
document.addEventListener("click", (e) => e.target.closest("button")?.blur());  // keys must not re-trigger a button
window.addEventListener("message", (e) => {
  if (e.data?.type === "streamlit:render") onRender(e.data.args, e.data.theme);
});
post({ type: "streamlit:componentReady", apiVersion: 1 });
