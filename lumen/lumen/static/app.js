/* Lumen front-end: a small hash-routed single page app, no build step. */
"use strict";

// ------------------------------------------------------------------ utilities
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const h = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const fmt = (n) => Number(n || 0).toLocaleString();
const plural = (n, one, many = one + "s") => `${fmt(n)} ${n === 1 ? one : many}`;
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const previewUrl = (id) => `/api/photos/${id}/preview`;
const faceUrl = (id) => `/api/faces/${id}/thumb`;
const fmtClock = (s) => { s = Math.round(s || 0); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const fmtBytes = (b) => !b ? "" : b >= 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
const fmtDate = (ts, opts = { year: "numeric", month: "short", day: "numeric" }) => ts ? new Date(ts * 1000).toLocaleDateString(undefined, opts) : "";
const fmtDuration = (s) => {
  if (s == null) return "";
  if (s < 90) return "under 2 min";
  if (s < 3600) return `~${Math.round(s / 60)} min`;
  return `~${(s / 3600).toFixed(s < 36000 ? 1 : 0)} h`;
};
const store = {
  get(k, d) { try { const v = localStorage.getItem("lumen:" + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("lumen:" + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

async function api(path, opts = {}) {
  const init = { ...opts, headers: { ...(opts.headers || {}) } };
  if (opts.body !== undefined && typeof opts.body !== "string") {
    init.body = JSON.stringify(opts.body);
    init.headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, init);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const d = data && data.detail;
    if (res.status === 401) { location.href = "/login.html"; }
    const err = new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join(", ") : `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

const I = {
  search: '<svg class="icon" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
  similar: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>',
  plus: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  close: '<svg class="icon" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  left: '<svg class="icon" viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg>',
  right: '<svg class="icon" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg>',
  folder: '<svg class="icon" viewBox="0 0 24 24"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>',
  download: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 4v11m0 0-4-4m4 4 4-4M5 20h14"/></svg>',
  trash: '<svg class="icon" viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  edit: '<svg class="icon" viewBox="0 0 24 24"><path d="M4 20h4L19 9l-4-4L4 16z"/></svg>',
  star: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg>',
  pause: '<svg class="icon" viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></svg>',
  play: '<svg class="icon" viewBox="0 0 24 24"><path d="M7 5l12 7-12 7z"/></svg>',
  up: '<svg class="icon" viewBox="0 0 24 24"><path d="M7 11v9H4v-9zM7 11l4-8a2 2 0 0 1 3 2l-1 5h6a2 2 0 0 1 2 2.3l-1.2 6A2 2 0 0 1 17.8 20H7"/></svg>',
  down: '<svg class="icon" viewBox="0 0 24 24"><path d="M17 13V4h3v9zM17 13l-4 8a2 2 0 0 1-3-2l1-5H5a2 2 0 0 1-2-2.3l1.2-6A2 2 0 0 1 6.2 4H17"/></svg>',
  camera: '<svg class="icon" viewBox="0 0 24 24"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>',
  palette: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 3a9 9 0 1 0 0 18c1 0 1.5-.8 1.2-1.7-.4-1.1.3-2.3 1.5-2.3H17a4 4 0 0 0 4-4c0-5.5-4-10-9-10z"/><circle cx="7.5" cy="11" r="1.2"/><circle cx="10" cy="7" r="1.2"/><circle cx="15" cy="7.5" r="1.2"/></svg>',
  heart: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 20s-7-4.4-9-9a5 5 0 0 1 9-3 5 5 0 0 1 9 3c-2 4.6-9 9-9 9z"/></svg>',
  tag: '<svg class="icon" viewBox="0 0 24 24"><path d="M3 12V4h8l9 9-8 8z"/><circle cx="7.5" cy="8.5" r="1.3"/></svg>',
  share: '<svg class="icon" viewBox="0 0 24 24"><circle cx="18" cy="5" r="2.5"/><circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="19" r="2.5"/><path d="M8.2 10.8l7.6-4.4M8.2 13.2l7.6 4.4"/></svg>',
  slides: '<svg class="icon" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M10 9.5v5l4-2.5z"/></svg>',
  refresh: '<svg class="icon" viewBox="0 0 24 24"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7"/></svg>',
  collection: '<svg class="icon" viewBox="0 0 24 24"><rect x="3" y="7" width="14" height="13" rx="2"/><path d="M7 4h12a2 2 0 0 1 2 2v11"/></svg>',
  moon: '<svg class="icon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  person: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></svg>',
  pin: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 21s-7-6.2-7-11.5a7 7 0 0 1 14 0C19 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg>',
  copy: '<svg class="icon" viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>',
  merge: '<svg class="icon" viewBox="0 0 24 24"><path d="M6 3v6a6 6 0 0 0 6 6h6M15 12l3 3-3 3M6 21v-4"/></svg>',
  eyeoff: '<svg class="icon" viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 6.1A10 10 0 0 1 12 6c6 0 9.5 6 9.5 6a17 17 0 0 1-3 3.7M6.6 6.6A17 17 0 0 0 2.5 12S6 18 12 18a9.6 9.6 0 0 0 4.4-1"/></svg>',
  sun: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
};

const EMOJIS = ["📸", "🏖️", "🏔️", "🌅", "🎉", "❤️", "👨‍👩‍👧", "🐶", "🐱", "🍝", "✈️", "🚗", "🎄", "🎂", "💍", "🌸", "🌊", "🏛️", "⭐", "🌙", "🎨", "⚽", "🎶", "🏝️", "🍷", "👶", "🧳", "🏡"];
const COLORS = ["#ff8a5b", "#ff6f91", "#c77dff", "#7c9cff", "#38bdf8", "#3ddc97", "#facc15", "#a3a3a3"];
const COLLECTION_IDEAS = ["Summer 2024", "Best of the kids", "Food diary", "Wall-worthy", "Our trips", "Family portraits"];

// ------------------------------------------------------------------ app state
const state = {
  status: null,
  selection: new Map(),     // id -> item, survives navigation so you can gather from several searches
  target: null,             // collection being filled via "Add photos"
  trayActions: [],          // per-view extra tray buttons
  view: null,
};

// ------------------------------------------------------------------ toasts
function toast(msg, { action, onAction, error = false, ms = 4200 } = {}) {
  const el = h(`<div class="toast${error ? " err" : ""}"><span>${msg}</span>${action ? `<button>${esc(action)}</button>` : ""}</div>`);
  if (action) $("button", el).onclick = () => { onAction?.(); el.remove(); };
  $("#toasts").append(el);
  setTimeout(() => el.remove(), ms);
}
const fail = (e) => toast(esc(e.message || e), { error: true });

// Queue photos for a description by the vision-language model (deep understanding).
async function describePhotos(body, what) {
  try {
    const r = await api("/api/deep/queue", { method: "POST", body });
    if (!r.added) return toast("These photos are already described.");
    toast(`✨ ${plural(r.added, "photo")} queued for a closer description${r.seconds_per_photo ? ` · ${fmtDuration(r.queued * r.seconds_per_photo)}` : ""}. Progress is in Sources.`, { action: "Open", onAction: () => go("#/sources") });
  } catch (e) { fail(e); }
}

// ------------------------------------------------------------------ selection
function isSelected(id) { return state.selection.has(id); }
function setSelected(item, on) {
  if (on) state.selection.set(item.id, item); else state.selection.delete(item.id);
  $$(`.tile[data-id="${item.id}"]`).forEach((t) => t.classList.toggle("selected", on));
}
function clearSelection() {
  state.selection.clear();
  $$(".tile.selected").forEach((t) => t.classList.remove("selected"));
  renderTray();
}
function renderTray() {
  const n = state.selection.size;
  document.body.classList.toggle("selecting", n > 0);
  $("#tray").hidden = n === 0;
  $("#tray-n").textContent = fmt(n);
  const actions = $("#tray-actions");
  actions.innerHTML = "";
  const ids = () => [...state.selection.keys()];
  const add = (label, icon, fn, cls = "") => {
    const b = h(`<button class="btn ${cls}">${icon}<span>${esc(label)}</span></button>`);
    b.onclick = fn;
    actions.append(b);
  };
  if (state.target) {
    add(`Add to ${state.target.emoji || ""} ${state.target.name}`, I.plus, () => addPhotosTo(state.target, ids()), "primary");
  }
  for (const a of state.trayActions) add(a.label, a.icon, () => a.run(ids()), a.cls || "");
  add("Add to collection", I.collection, () => openAddToCollection(ids()), state.target ? "" : "primary");
  add("Favourite", I.heart, async () => { const items = [...state.selection.values()]; if (await toggleFavourite(items, !items.every((i) => i.fav))) toast(items.every((i) => i.fav) ? "Added to favourites ♥" : "Removed from favourites"); });
  add("Rate", "★", () => openRate([...state.selection.values()]));
  if (!state.trayActions.some((a) => a.verdict)) {
    add("Pick", "👍", async () => { const items = [...state.selection.values()]; if (await setMarks(items, { pick: 1 })) toast(`Picked ${plural(items.length, "photo")}`, { action: "Show picks", onAction: () => go("#/library?pick=1") }); });
    add("Reject", "👎", async () => { const items = [...state.selection.values()]; if (await setMarks(items, { pick: -1 })) toast(`Rejected ${plural(items.length, "photo")}`, { action: "Show rejects", onAction: () => go("#/library?pick=-1") }); });
  }
  add("Tag", I.tag, () => openTagger([...state.selection.values()]));
  add("Describe", "✨", () => describePhotos({ photo_ids: ids() }, `${ids().length} selected`));
  add("More like these", I.similar, () => go(`#/like?ids=${ids().slice(0, 60).join(",")}`));
  add("Export", I.download, () => openExport(ids(), `${ids().length} photos`));
  add("Sequence", "📖", () => go(`#/zine?ids=${ids().slice(0, 60).join(",")}&title=${encodeURIComponent("Series")}`));
}

// ------------------------------------------------------------------ what Lumen sees, with your corrections
function styleLegend(style) {
  return style.map((x) => `<span class="style-item">${esc(x.name)} ${x.percent}%<button class="unstyle" data-unstyle="${esc(x.label)}" title="Not ${esc(x.name.toLowerCase())}: remove this style from the photo" aria-label="Remove ${esc(x.name)}">✕</button></span>`).join(" · ");
}

function drawSeen(box, photoId, seen, editing) {
  const chip = (t, cls = "") => editing
    ? `<span class="chip ${cls}">${esc(t)}<button data-seen-no="${esc(t)}" title="Not in this photo" aria-label="Remove ${esc(t)}">✕</button></span>`
    : `<a class="chip ${cls}" href="#/search?q=${encodeURIComponent(t)}"${cls ? ' title="You added this"' : ""}>${esc(t)}</a>`;
  const mine = new Set(seen.mine || []);
  box.innerHTML = `<h4>What Lumen sees <button class="link" data-seen-edit>${editing ? "Done" : "Edit"}</button></h4>
    ${editing
      ? `<input class="input seen-caption" maxlength="300" placeholder="Describe the photo in your words" value="${esc(seen.caption_edited ? seen.caption : "")}" aria-label="Caption">
         <p class="muted" style="margin:4px 0 8px;font-size:12px">${seen.caption_edited ? `<button class="link" data-seen-caption-reset>Use Lumen's description</button>` : `Lumen says: “${esc(seen.caption || "nothing yet")}”. Press Enter to save yours.`}</p>`
      : seen.caption ? `<p class="lb-caption">${esc(seen.caption)}${seen.caption_edited ? ' <span class="muted" style="font-size:12px">· your words</span>' : ""}</p>` : ""}
    <div class="chips">${seen.tags.map((t) => chip(t, mine.has(t) ? "mine" : "")).join("")}
      ${editing ? `<input class="chip-input" placeholder="+ add what you see" maxlength="60" aria-label="Add a tag">` : ""}</div>
    ${seen.learned?.length ? `<div class="chips" style="margin-top:6px"><span class="muted" style="font-size:12px">Looks like your</span>${seen.learned.map((t) => `<button class="chip learned" data-seen-yes="${esc(t)}" title="Lumen learned this from photos you tagged. Click to confirm.">${esc(t)}? ✓</button>`).join("")}</div>` : ""}
    ${editing && seen.removed?.length ? `<div class="chips" style="margin-top:6px"><span class="muted" style="font-size:12px">Removed</span>${seen.removed.map((t) => `<button class="chip removed" data-seen-undo="${esc(t)}" title="Put it back">${esc(t)} ↺</button>`).join("")}</div>` : ""}
    ${editing ? `<p class="muted" style="font-size:12px;margin:6px 0 0">Your corrections teach Lumen: tags move towards the photos you confirm, so other photos are described better, and searches trust what you said.</p>` : ""}`;
  const send = async (tag, verdict) => {
    const r = await api(`/api/photos/${photoId}/seen`, { method: "POST", body: { tag, verdict } }).catch(fail);
    if (r) drawSeen(box, photoId, r.seen, editing);
  };
  $("[data-seen-edit]", box).onclick = (e) => { e.stopPropagation(); drawSeen(box, photoId, seen, !editing); if (!editing) setTimeout(() => $(".chip-input", box)?.focus(), 20); };
  $$("[data-seen-no]", box).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); send(b.dataset.seenNo, mine.has(b.dataset.seenNo) ? 0 : -1); }));
  $$("[data-seen-undo]", box).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); send(b.dataset.seenUndo, 0); }));
  $$("[data-seen-yes]", box).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); send(b.dataset.seenYes, 1); }));
  const add = $(".chip-input", box);
  if (add) add.onkeydown = (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter" && add.value.trim()) { e.preventDefault(); send(add.value.trim(), 1); }
    e.stopPropagation();                                  // arrows and letters type here, not browse photos
  };
  const cap = $(".seen-caption", box);
  const saveCaption = async (text) => {
    const r = await api(`/api/photos/${photoId}/seen/caption`, { method: "PUT", body: { text } }).catch(fail);
    if (r) {
      drawSeen(box, photoId, r.seen, editing);
      toast(text ? "Description saved" : "Back to Lumen's description");
      const alt = box.parentElement?.querySelector("[data-alt-text]");     // the alt text follows your words
      if (alt) api(`/api/photos/${photoId}/alt`).then((a) => { alt.textContent = a.alt; }).catch(() => {});
    }
  };
  if (cap) cap.onkeydown = (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter") { e.preventDefault(); saveCaption(cap.value.trim()); }
    e.stopPropagation();
  };
  const reset = $("[data-seen-caption-reset]", box);
  if (reset) reset.onclick = (e) => { e.stopPropagation(); saveCaption(""); };
}

// ------------------------------------------------------------------ favourites, ratings, tags
function approveFromSearch(ids) {
  const ctx = state.searchContext;
  if (!ctx || state.view !== ctx.view) return;
  for (const id of ids.slice(0, 200)) api("/api/feedback", { method: "POST", body: { q: ctx.q, photo_id: id, verdict: 1 } }).catch(() => {});
}

// 👍/👎 for the selected results of a search. 👎 takes them out of this search for good (a chip
// brings them back); 👍 keeps them and teaches Lumen what you meant.
function searchVerdictActions(q) {
  const send = (ids, verdict) => api("/api/feedback/many", { method: "POST", body: { q, photo_ids: ids, verdict } });
  return [
    { label: "Good match", icon: "👍", verdict: true, run: async (ids) => {
      try { await send(ids, 1); } catch (e) { return fail(e); }
      clearSelection();
      toast(`Marked ${plural(ids.length, "good match", "good matches")} for “${esc(q)}”`);
    } },
    { label: "Not a match", icon: "👎", verdict: true, run: async (ids) => {
      try { await send(ids, -1); } catch (e) { return fail(e); }
      clearSelection();
      toast(`Removed ${plural(ids.length, "photo")} from “${esc(q)}”`, { action: "Undo", onAction: async () => { await send(ids, 0).catch(fail); route(); } });
      route();
    } },
  ];
}

// Star rating for several photos at once.
function openRate(items) {
  const m = openModal(`
    <div class="modal-head"><div><h2>Rate ${plural(items.length, "photo")}</h2><p>Click a star, or press 1–5 (0 clears).</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body"><div class="stars big" role="radiogroup" aria-label="Rating">${[1, 2, 3, 4, 5].map((n) => `<button data-star="${n}" aria-label="${n} star${n > 1 ? "s" : ""}">★</button>`).join("")}</div></div>
    <div class="modal-foot"><button class="btn ghost" data-star="0">Clear rating</button><button class="btn" data-close>Cancel</button></div>`);
  const rate = async (n) => {
    if (await setMarks(items, { rating: n })) { m.close(); toast(n ? `Rated ${plural(items.length, "photo")} ${"★".repeat(n)}` : `Cleared the rating of ${plural(items.length, "photo")}`); }
  };
  const stars = $$(".stars button", m.el);
  stars.forEach((b) => (b.onmouseenter = () => stars.forEach((x) => x.classList.toggle("on", Number(x.dataset.star) <= Number(b.dataset.star)))));
  m.el.addEventListener("click", (e) => { const n = e.target.closest("[data-star]")?.dataset.star; if (n != null) rate(Number(n)); });
  m.el.addEventListener("keydown", (e) => { if (/^[0-5]$/.test(e.key)) { e.preventDefault(); rate(Number(e.key)); } });
  m.el.tabIndex = -1;
  m.el.focus();
}

async function setMarks(items, change) {
  try {
    await api("/api/photos/marks", { method: "POST", body: { photo_ids: items.map((i) => i.id), ...change } });
    if (change.favorite === true || (change.rating ?? 0) >= 4) approveFromSearch(items.map((i) => i.id));
    for (const it of items) {
      if (change.favorite !== undefined) it.fav = change.favorite;
      if (change.rating !== undefined) it.rating = change.rating;
      if (change.pick !== undefined) it.pick = change.pick;
      $$(`.tile[data-id="${it.id}"]`).forEach((t) => {
        if (change.favorite === undefined) return;
        $("[data-act=fav]", t)?.classList.toggle("on", change.favorite);
        const badge = $(".fav-badge", t);
        if (change.favorite && !badge) t.append(h('<span class="fav-badge" aria-label="Favourite">♥</span>'));
        if (!change.favorite) badge?.remove();
      });
    }
    return true;
  } catch (e) { fail(e); return false; }
}
const toggleFavourite = (items, on) => setMarks(items, { favorite: on });

async function openTagger(items) {
  const known = await api("/api/tags");
  const m = openModal(`
    <div class="modal-head"><div><h2>Tag ${plural(items.length, "photo")}</h2><p>Your own labels. Find them later by searching <kbd>#tag</kbd>.</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <form class="modal-body" id="tagf"><input class="input" id="tagin" placeholder="e.g. holidays, wall-worthy, grandma" autocomplete="off">
      <div class="chips" style="margin-top:12px">${known.slice(0, 30).map((t) => `<button type="button" class="chip" data-t="${esc(t.tag)}">#${esc(t.tag)} <span class="n">${t.n}</span></button>`).join("")}</div></form>
    <div class="modal-foot"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" form="tagf">Add tags</button></div>`);
  m.el.addEventListener("click", (e) => {
    const t = e.target.closest("[data-t]")?.dataset.t;
    if (t) { const inp = $("#tagin", m.el); inp.value = [...new Set([...inp.value.split(",").map((x) => x.trim()).filter(Boolean), t])].join(", "); }
  });
  $("#tagf", m.el).onsubmit = async (e) => {
    e.preventDefault();
    const tags = $("#tagin", m.el).value.split(",").map((x) => x.trim()).filter(Boolean);
    if (!tags.length) return;
    if (await setMarks(items, { add_tags: tags })) { m.close(); toast(`Tagged ${plural(items.length, "photo")} with ${tags.map((t) => "#" + esc(t)).join(" ")}`); }
  };
}

// ------------------------------------------------------------------ justified photo grid
class JGrid {
  constructor(items = [], { rowHeight, showTier = false, coverId = null, onOpen, feedback = null } = {}) {
    this.feedback = feedback;
    this.items = [];
    this.tiles = [];
    this.showTier = showTier;
    this.coverId = coverId;
    this.onOpen = onOpen || ((idx) => openLightbox(this.items, idx));
    this.rowHeight = rowHeight || (() => (innerWidth < 600 ? 120 : innerWidth < 1100 ? 180 : 220));
    this.el = h('<div class="jgrid"></div>');
    this.lastIdx = null;
    this.el.addEventListener("click", (e) => this.onClick(e));
    let raf = 0, lastW = 0;
    this.ro = new ResizeObserver(() => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => { if (this.el.clientWidth !== lastW) { lastW = this.el.clientWidth; this.layout(); } });
    });
    this.ro.observe(this.el);
    this.add(items);
  }
  add(items) {
    const frag = document.createDocumentFragment();
    for (const it of items) {
      const t = h(`<div class="tile${isSelected(it.id) ? " selected" : ""}" data-id="${it.id}"${it.reasons?.length ? ` title="${esc(it.reasons.join(" · "))}"` : ""}>
        <img loading="lazy" decoding="async" alt="${esc(it.name)}" src="${previewUrl(it.id)}">
        <button class="check" data-act="select" aria-label="Select">${I.check}</button>
        <div class="quick">${this.feedback ? `<button data-act="like" title="More like this" aria-label="More like this" class="${this.feedback.like.has(it.id) ? "on" : ""}">${I.up}</button><button data-act="dislike" title="Less like this" aria-label="Less like this" class="${this.feedback.dislike.has(it.id) ? "on" : ""}">${I.down}</button>` : ""}<button data-act="fav" title="Favourite" aria-label="Favourite" class="${it.fav ? "on" : ""}">${I.heart}</button><button data-act="similar" title="Find similar photos" aria-label="Find similar">${I.similar}</button></div>
        ${it.fav ? '<span class="fav-badge" aria-label="Favourite">♥</span>' : ""}
        ${it.burst ? `<button class="burst-badge" data-act="burst" title="A burst of ${it.burst.n} similar shots; the best one is shown. Click to compare and pick.">🎞️ ${it.burst.n}</button>` : ""}
        ${it.copies?.length ? `<span class="copies-badge" title="${it.copies.length + 1} copies of this picture">×${it.copies.length + 1}</span>` : ""}
        ${it.kind === "video" ? `<span class="vid-badge">${I.play}${it.t != null ? `${fmtClock(it.t)} / ` : ""}${fmtClock(it.duration)}</span>` : ""}
        ${this.showTier && it.tier ? `<i class="tier ${it.tier}"></i>` : ""}
        ${this.coverId === it.id ? '<span class="cover-flag">Cover</span>' : ""}
      </div>`);
      const img = $("img", t);
      img.onload = () => img.classList.add("loaded");
      img.onerror = () => { img.classList.add("loaded"); img.style.visibility = "hidden"; };
      this.tiles.push(t);
      this.items.push(it);
      frag.append(t);
    }
    this.el.append(frag);
    this.layout();
  }
  layout() {
    const W = this.el.clientWidth;
    if (!W) return;
    const gap = 6, target = this.rowHeight();
    let row = [], sum = 0;
    const size = (tiles, hgt) => tiles.forEach(([t, ar]) => { t.style.height = hgt + "px"; t.style.width = ar * hgt + "px"; });
    this.items.forEach((it, i) => {
      const ar = Math.min(3, Math.max(0.4, (it.w || 4) / (it.h || 3)));
      row.push([this.tiles[i], ar]);
      sum += ar;
      if (sum * target + gap * (row.length - 1) >= W) {
        size(row, (W - gap * (row.length - 1) - 1) / sum);
        row = []; sum = 0;
      }
    });
    if (row.length) size(row, target);
  }
  onClick(e) {
    const tile = e.target.closest(".tile");
    if (!tile) return;
    const idx = this.tiles.indexOf(tile);
    const item = this.items[idx];
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "similar") { go(`#/similar/${item.id}`); return; }
    if (act === "burst") {
      api("/api/photos/many", { method: "POST", body: { ids: item.burst.ids } })
        .then((frames) => openCull(frames, `Burst · ${item.burst.n} frames`)).catch(fail);
      return;
    }
    if (act === "like" || act === "dislike") { this.feedback.toggle(item.id, act); return; }
    if (act === "fav") { toggleFavourite([item], !item.fav); return; }
    if (act === "select" || state.selection.size > 0 || e.metaKey || e.ctrlKey) {
      if (e.shiftKey && this.lastIdx != null) {
        const [a, b] = [Math.min(this.lastIdx, idx), Math.max(this.lastIdx, idx)];
        for (let i = a; i <= b; i++) setSelected(this.items[i], true);
      } else {
        setSelected(item, !isSelected(item.id));
      }
      this.lastIdx = idx;
      renderTray();
      return;
    }
    this.onOpen(idx);
  }
  selectAll() { this.items.forEach((it) => setSelected(it, true)); renderTray(); }
}

function emptyState(emoji, title, text, actionsHtml = "") {
  return h(`<div class="empty fade-in"><div class="big">${emoji}</div><h3>${title}</h3><p>${text}</p>${actionsHtml}</div>`);
}

// ------------------------------------------------------------------ router
function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }

function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "/";
  const [path, qs] = raw.split("?");
  return { parts: path.split("/").filter(Boolean), params: new URLSearchParams(qs || "") };
}

async function route() {
  const { parts, params } = parseHash();
  // Each visit draws into its own container, so a slow page that finishes after you've moved on
  // can't draw over the page you're on now.
  const view = h('<div class="page"></div>');
  const name = parts[0] || "home";
  state.view = name;
  state.trayActions = [];
  document.body.classList.toggle("on-home", name === "home");
  $$(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === name || (name === "collection" && a.dataset.nav === "collections") || (name === "person" && a.dataset.nav === "people") || (name === "memory" && a.dataset.nav === "memories")));
  if (name !== "search") $("#top-search-input").value = "";
  $("#view").replaceChildren(view);
  closeLightbox();
  window.scrollTo(0, 0);
  // While a page is being prepared, say so instead of showing an empty screen.
  const loading = h('<div class="page-loading" role="status"><span class="spinner"></span><span>Loading…</span></div>');
  const showLoading = setTimeout(() => { if (!view.childElementCount) view.append(loading); }, 300);
  const firstContent = new MutationObserver(() => {
    if ([...view.children].some((c) => c !== loading)) { loading.remove(); firstContent.disconnect(); }
  });
  firstContent.observe(view, { childList: true });
  try {
    if (name === "home") await renderHome(view);
    else if (name === "search") await renderSearch(view, params);
    else if (name === "similar") await renderSimilar(view, Number(parts[1]));
    else if (name === "vibe") await renderVibe(view, Number(parts[1]), params);
    else if (name === "counterpoint") await renderCounterpoint(view, Number(parts[1]));
    else if (name === "like") await renderLike(view, params);
    else if (name === "library") await renderLibrary(view, params);
    else if (name === "collections") await renderCollections(view);
    else if (name === "insights") await renderInsights(view);
    else if (name === "zine") await renderZine(view, params);
    else if (name === "people") await renderPeople(view, params);
    else if (name === "person") await renderPerson(view, Number(parts[1]));
    else if (name === "map") await renderMap(view, params);
    else if (name === "tidy") await renderTidy(view, params);
    else if (name === "memories") await renderMemories(view, params);
    else if (name === "picture") await renderPicture(view);
    else if (name === "memory") await renderMemory(view, parts.slice(1).join("/"));
    else if (name === "collection") await renderCollection(view, Number(parts[1]));
    else if (name === "sources") await renderSources(view);
    else view.append(emptyState("🧭", "Nothing here", "That page doesn't exist.", '<a class="btn" href="#/">Go home</a>'));
  } catch (e) {
    view.append(e.status === 503
      ? emptyState("⏳", "Almost ready", esc(e.message), '<button class="btn" onclick="route()">Try again</button>')
      : emptyState("😵", "Something went wrong", esc(e.message)));
  } finally {
    clearTimeout(showLoading);
    firstContent.disconnect();
    loading.remove();
  }
  if (!view.isConnected) return;          // you've moved on to another page meanwhile
  renderTray();
  renderTargetBanner();
}

function renderTargetBanner() {
  $("#target-banner")?.remove();
  if (!state.target || state.view === "collection") return;
  const b = h(`<div id="target-banner" class="panel fade-in" style="display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px;margin-bottom:18px">
    <span>Collecting photos for <strong>${esc(state.target.emoji || "")} ${esc(state.target.name)}</strong> — search, select, then press <em>Add</em>.</span>
    <a class="btn small" href="#/collection/${state.target.id}">Done</a></div>`);
  $("#view").prepend(b);
}

// ------------------------------------------------------------------ home
async function renderHome(view) {
  const st = state.status || (await refreshStatus());
  if (!st.folders) return renderWelcome(view);
  const data = await api("/api/home");
  const mosaic = data.recent.slice(0, 12).map((p) => `<img src="${previewUrl(p.id)}" alt="">`).join("");
  const hero = h(`<section class="hero fade-in">
      <div class="hero-mosaic" aria-hidden="true">${mosaic}</div>
      <h1>What would you like to <span class="grad-text">remember</span>?</h1>
      <p class="lede">Describe a moment, a place, a feeling — in your own words. Lumen finds the photos that fit.</p>
      <form class="hero-search" role="search">
        ${I.search}
        <input type="search" name="q" autocomplete="off" aria-label="Describe what you're looking for">
        <button class="btn primary" type="submit">${I.search}<span>Search</span></button>
      </form>
      <div class="chips"></div>
      <div class="hint">Tips: <kbd>-word</kbd> leaves something out (<em>beach -people</em>), <kbd>"quotes"</kbd> find written text (<em>"taverna"</em>), and you can drop any picture here to find look-alikes.</div>
    </section>`);
  const input = $("input", hero);
  $("form", hero).onsubmit = (e) => { e.preventDefault(); if (input.value.trim()) go(`#/search?q=${encodeURIComponent(input.value.trim())}`); };
  const chips = $(".chips", hero);
  for (const s of data.suggestions) {
    const c = h(`<a class="chip" href="#/search?q=${encodeURIComponent(s)}">${esc(s)}</a>`);
    chips.append(c);
  }
  const byColour = h(`<button class="chip" type="button">🎨 By colour</button>`);
  byColour.onclick = () => openColourPicker([], (list) => list.length && go(`#/search?colors=${list.join(",")}`));
  const byPicture = h(`<button class="chip" type="button">📷 By picture</button>`);
  byPicture.onclick = () => $("#pic-search").click();
  chips.append(byColour, byPicture);
  const surprise = h('<button class="chip" type="button">🎲 Surprise me</button>');
  surprise.onclick = () => {
    const pool = data.explore.length ? data.explore.map((g) => g.query) : data.suggestions;
    go(`#/search?q=${encodeURIComponent(pool[Math.floor(Math.random() * pool.length)])}`);
  };
  chips.append(surprise);
  if (data.history?.length) {
    const row = h(`<div class="chips history" aria-label="Your searches"></div>`);
    const draw = (list) => {
      row.innerHTML = "";
      for (const it of list) {
        const c = h(`<span class="chip"><a href="#/search?q=${encodeURIComponent(it.query)}">${it.pinned ? "📌 " : "🕘 "}${esc(it.query)}</a><button type="button" aria-label="Forget this search" title="Forget">✕</button></span>`);
        $("button", c).onclick = () => api("/api/searches/forget", { method: "POST", body: { query: it.query } }).then(draw).catch(fail);
        row.append(c);
      }
      row.hidden = !list.length;
    };
    draw(data.history);
    hero.insertBefore(row, $(".hint", hero));
  }
  view.append(hero);
  typePlaceholder(input, data.suggestions);
  setTimeout(() => input.focus({ preventScroll: true }), 50);

  if (!st.ready && st.pending) {
    view.append(h(`<section class="section panel fade-in"><h2>Lumen is getting to know your photos ✨</h2>
      <p class="muted">The first photos will show up here in a moment. You can already search — results grow as indexing continues.</p>
      <div class="bar"><i style="width:${st.total ? (100 * st.ready) / st.total : 2}%"></i></div></section>`));
  }

  if (data.on_this_day.length) {
    const years = [...new Set(data.on_this_day.map((p) => new Date(p.taken_at * 1000).getFullYear()))];
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>🕰️ On this day</h2><span class="muted">${years.join(" · ")}</span></div></section>`);
    const g = new JGrid(data.on_this_day, { rowHeight: () => (innerWidth < 600 ? 110 : 170) });
    sec.append(g.el);
    view.append(sec);
  }

  if (data.best.length >= 6) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>✨ Your best shots</h2><a href="#/library?order=best">See more</a></div></section>`);
    sec.append(new JGrid(data.best.slice(0, 12), { rowHeight: () => (innerWidth < 600 ? 120 : 200) }).el);
    view.append(sec);
  }

  const cols = await api("/api/collections");
  const csec = h(`<section class="section fade-in"><div class="section-head"><h2>📚 Your collections</h2><a href="#/collections">See all</a></div><div class="scroller"></div></section>`);
  const sc = $(".scroller", csec);
  cols.slice(0, 10).forEach((c) => sc.append(collectionCard(c)));
  sc.append(newCollectionCard());
  view.append(csec);

  if (data.people.length) {
    const psec = h(`<section class="section fade-in"><div class="section-head"><h2>🙂 People</h2><a href="#/people">See everyone</a></div><div class="people-strip"></div></section>`);
    data.people.forEach((p) => $(".people-strip", psec).append(personChip(p)));
    view.append(psec);
  }

  if (data.pets.length) {
    const psec = h(`<section class="section fade-in"><div class="section-head"><h2>🐾 Pets</h2><a href="#/people?kind=pet">See all</a></div><div class="people-strip"></div></section>`);
    data.pets.forEach((p) => $(".people-strip", psec).append(personChip(p)));
    view.append(psec);
  }

  if (data.memories.length) {
    const msec = h(`<section class="section fade-in"><div class="section-head"><h2>🧳 Memories</h2><a href="#/memories">See all</a></div><div class="scroller memories"></div></section>`);
    data.memories.forEach((m) => $(".scroller", msec).append(memoryCard(m)));
    view.append(msec);
  }

  const hints = [];
  if (data.places) hints.push(`<a class="hint-card" href="#/map"><span class="hint-e">🗺️</span><span><strong>${plural(data.places, "photo")} on the map</strong><span class="muted">See where your memories happened</span></span></a>`);
  if (data.tidy.duplicate_extra) hints.push(`<a class="hint-card" href="#/tidy"><span class="hint-e">🧹</span><span><strong>${plural(data.tidy.duplicate_extra, "duplicate copy", "duplicate copies")}</strong><span class="muted">Free up space by clearing the extras</span></span></a>`);
  if (data.tidy.burst_groups) hints.push(`<a class="hint-card" href="#/tidy?kind=bursts"><span class="hint-e">🎞️</span><span><strong>${plural(data.tidy.burst_groups, "burst")} of similar shots</strong><span class="muted">Keep the best of each moment</span></span></a>`);
  if (hints.length) view.append(h(`<section class="section fade-in hint-row">${hints.join("")}</section>`));

  if (data.explore.length) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>🧭 Your world at a glance</h2><span class="muted">Themes Lumen spotted in your library</span></div><div class="card-grid"></div></section>`);
    const grid = $(".card-grid", sec);
    for (const g of data.explore.slice(0, 16)) {
      const cover = g.photos[0];
      grid.append(h(`<a class="explore-card" href="#/search?q=${encodeURIComponent(g.query)}&title=${encodeURIComponent(g.name)}">
        ${cover ? `<img loading="lazy" src="${previewUrl(cover.id)}" alt="">` : ""}
        <div class="label"><span class="e">${g.emoji}</span><strong>${esc(g.name)}</strong><span>${plural(g.count, "photo")}</span></div></a>`));
    }
    view.append(sec);
  }

  if (data.moods.length) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>🎭 Moods & styles</h2><span class="muted">The feeling of your photos</span></div><div class="card-grid moods"></div></section>`);
    const grid = $(".card-grid", sec);
    for (const g of data.moods.slice(0, 12)) {
      const cover = g.photos[0];
      grid.append(h(`<a class="explore-card mood" href="#/search?q=${encodeURIComponent(g.query)}&title=${encodeURIComponent(g.name)}&sort=quality">
        ${cover ? `<img loading="lazy" src="${previewUrl(cover.id)}" alt="">` : ""}
        <div class="label"><span class="e">${g.emoji}</span><strong>${esc(g.name)}</strong><span>${plural(g.count, "photo")}</span></div></a>`));
    }
    view.append(sec);
  }

  if (data.recent.length) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>🆕 Recently added</h2><a href="#/library">Browse library</a></div></section>`);
    sec.append(new JGrid(data.recent).el);
    view.append(sec);
  }
}

function typePlaceholder(input, phrases) {
  let p = 0, i = 0, deleting = false;
  const tick = () => {
    if (!input.isConnected) return;
    const word = phrases[p % phrases.length];
    i += deleting ? -1 : 1;
    input.placeholder = `Try “${word.slice(0, i)}”`;
    let delay = deleting ? 28 : 55 + Math.random() * 40;
    if (!deleting && i >= word.length) { deleting = true; delay = 1800; }
    else if (deleting && i <= 0) { deleting = false; p++; delay = 300; }
    setTimeout(tick, delay);
  };
  tick();
}

function renderWelcome(view) {
  const el = h(`<section class="hero fade-in">
    <h1>Your photos, <span class="grad-text">understood</span>.</h1>
    <p class="lede">Point Lumen at the folders where your photos live. It looks at every picture — on this computer, nothing is uploaded — so you can find any moment just by describing it.</p>
    <div class="row-actions"><button class="btn primary" id="welcome-add">${I.folder} Choose photo folders</button></div>
    <div class="steps">
      <div class="step"><b>1</b><h4>Pick folders</h4><p class="muted">Add as many as you like — your Pictures folder, an external drive, old phone backups.</p></div>
      <div class="step"><b>2</b><h4>Lumen learns</h4><p class="muted">It builds a smart preview and an understanding of each photo. You can search while it works.</p></div>
      <div class="step"><b>3</b><h4>Just ask</h4><p class="muted">“Grandma's garden in spring”, “sunset from the ferry”, “dogs in the snow”. Then gather favourites into collections.</p></div>
    </div></section>`);
  $("#welcome-add", el).onclick = () => openFolderBrowser();
  view.append(el);
}

// ------------------------------------------------------------------ search
const TIERS = [
  ["best", "Spot on", "Photos that match your description closely"],
  ["good", "Strong matches", "Very likely what you mean"],
  ["maybe", "Might be it", "Looser matches worth a glance"],
];

const legendItems = '<span><i class="tier best"></i>Spot on</span><span><i class="tier good"></i>Strong</span><span><i class="tier maybe"></i>Possible</span>';

function renderTiered(container, items, emptyMsg, gridOpts = {}) {
  if (!items.length) { container.append(emptyMsg); return []; }
  const grids = [];
  const strong = items.some((i) => i.tier !== "maybe");
  for (const [tier, title, sub] of TIERS) {
    const group = items.filter((i) => i.tier === tier);
    if (!group.length) continue;
    const label = !strong ? "Closest we could find" : title;
    const subtitle = !strong ? "Nothing matched strongly — try describing it differently, or with more detail." : sub;
    container.append(h(`<div class="group-head"><i class="dot tier ${tier}"></i><h3>${label}</h3><span class="sub">${plural(group.length, "photo")} · ${subtitle}</span></div>`));
    const g = new JGrid(group, { showTier: false, ...gridOpts });
    container.append(g.el);
    grids.push(g);
  }
  return grids;
}

async function renderSearch(view, params) {
  const q = params.get("q") || "";
  const title = params.get("title");
  $("#top-search-input").value = title ? "" : q;
  const filters = new URLSearchParams();
  for (const k of ["year_from", "year_to", "folder_id", "sort", "like", "dislike", "colors", "deep", "copies", "feel", "ignore", "rejected", ...GEAR_KEYS]) if (params.get(k)) filters.set(k, params.get(k));
  const head = h(`<div class="search-head fade-in">
      <div class="search-top"><h1 class="search-title">${title ? `${esc(title)}` : q ? `<q>${esc(q)}</q>` : "By colour"}</h1><div class="row-actions"></div></div>
      <div class="filters"></div>
    </div>`);
  view.append(head);
  const results = h('<div><div class="skeleton">' + "<div></div>".repeat(12) + "</div></div>");
  view.append(results);

  const [res, years, folders] = await Promise.all([
    api(`/api/search?q=${encodeURIComponent(q)}&${filters}${q && !title && !params.get("like") && !params.get("dislike") ? "&remember=1" : ""}`),
    api("/api/years"),
    api("/api/folders"),
  ]);
  const f = $(".filters", head);
  const setParam = (k, v) => { const p = new URLSearchParams(params); v ? p.set(k, v) : p.delete(k); go(`#/search?${p}`); };
  if (years.length > 1) {
    const yf = h(`<select aria-label="From year"><option value="">Any year</option>${years.map((y) => `<option ${params.get("year_from") == y.year ? "selected" : ""}>${y.year}</option>`).join("")}</select>`);
    yf.onchange = () => {
      const p = new URLSearchParams(params);
      yf.value ? (p.set("year_from", yf.value), p.set("year_to", yf.value)) : (p.delete("year_from"), p.delete("year_to"));
      go(`#/search?${p}`);
    };
    f.append(yf);
  }
  if (folders.length > 1) {
    const fs = h(`<select aria-label="Folder"><option value="">All folders</option>${folders.map((x) => `<option value="${x.id}" ${params.get("folder_id") == x.id ? "selected" : ""}>${esc(x.name)}</option>`).join("")}</select>`);
    fs.onchange = () => setParam("folder_id", fs.value);
    f.append(fs);
  }
  for (const el of await gearFilters(params, setParam)) f.append(el);
  const sortSel = h(`<select aria-label="Order"><option value="relevance">Best match first</option><option value="quality" ${params.get("sort") === "quality" ? "selected" : ""}>Best looking first</option></select>`);
  sortSel.onchange = () => setParam("sort", sortSel.value === "quality" ? "quality" : "");
  f.append(sortSel);
  const ex = res.parsed.expression;
  if (ex) f.append(h(`<span class="chip" title="Lumen reads the expressions on faces for this">${ex.emoji} ${ex.everyone ? "everyone " : ""}${esc({ happiness: "smiling", sadness: "sad", surprise: "surprised", anger: "angry", fear: "scared", disgust: "disgusted", neutral: "serious", contempt: "unimpressed" }[ex.label])} faces</span>`));
  if (res.parsed.tone) f.append(h(`<span class="chip" title="Lumen also measures how light or dark each photo is">${res.parsed.tone === "dark" ? "🌑 Darker photos first" : "☀️ Brighter photos first"}</span>`));
  const chosen = res.parsed.colors || [];
  const colBtn = h(`<button class="chip">${I.palette} ${chosen.length ? chosen.map((c) => `<i class="swatch" style="background:#${c}"></i>`).join("") : "Colour"}</button>`);
  colBtn.onclick = () => openColourPicker(chosen, (list) => setParam("colors", list.join(",")));
  f.append(colBtn);
  if (res.parsed.feelings?.length) {
    // Where the feeling should be: the mood of the whole photo, the people in it, or either.
    const scope = res.parsed.feel || "both";
    const seg = h(`<span class="seg" role="group" aria-label="Find the feeling in"><span class="seg-label">🎭 ${res.parsed.feelings.map(esc).join(", ")} in</span>
      ${[["photo", "the photo", "The mood of the whole picture: light, colour, place, atmosphere"], ["people", "people", "Only photos with people, whose faces show it"], ["both", "both", "Either"]]
        .map(([k, label, tip]) => `<button type="button" data-feel="${k}" class="${k === scope ? "active" : ""}" title="${tip}">${label}</button>`).join("")}</span>`);
    $$("button", seg).forEach((b) => (b.onclick = () => setParam("feel", b.dataset.feel === "both" ? "" : b.dataset.feel)));
    f.append(seg);
  }
  if (res.parsed.phrases?.length) f.append(h(`<span class="chip" title="Only photos with this text written in them">🔤 ${res.parsed.phrases.map((p) => `“${esc(p)}”`).join(" ")}</span>`));
  if (res.parsed.places?.length) f.append(h(`<span class="chip" title="Only photos taken here">${I.pin} ${res.parsed.places.map(esc).join(", ")}</span>`));
  if (res.parsed.when) f.append(h(`<span class="chip" title="Only photos from then">📅 ${esc(res.parsed.when)}</span>`));
  if (res.parsed.people?.length) f.append(h(`<span class="muted">with ${res.parsed.people.map((p) => `<a class="chip" href="#/person/${p.id}">${I.person} ${esc(p.name)}</a>`).join(" ")}</span>`));
  const neg = res.parsed.negatives;
  if (neg.length) f.append(h(`<span class="muted">excluding ${neg.map((n) => `<strong>${esc(n)}</strong>`).join(", ")}</span>`));
  const saveBtn = h(`<button class="btn small">${I.star} Save as smart collection</button>`);
  saveBtn.onclick = () => openCollectionEditor({ kind: "smart", query: q, name: title || q.replace(/^./, (c) => c.toUpperCase()) });
  const selAll = h('<button class="btn small">Select all</button>');
  const cullBtn = h(`<button class="btn small" title="Pick and reject these photos with the keyboard">✓ Cull</button>`);
  cullBtn.onclick = () => openCull(res.items, title || q || "Search", q ? { q } : null);
  $(".row-actions", head).append(selAll, saveBtn, cullBtn);
  if (q && !title) {
    // Pin it to the home page so it's one click away next time.
    const pinBtn = h('<button class="btn small"></button>');
    const paint = (on) => { pinBtn.innerHTML = `${I.pin} ${on ? "Pinned" : "Pin search"}`; pinBtn.dataset.on = on ? "1" : ""; };
    paint(false);
    api("/api/searches?limit=50").then((list) => paint(list.some((x) => x.pinned && x.query === q))).catch(() => {});
    pinBtn.onclick = () => api("/api/searches/pin", { method: "POST", body: { query: q, pinned: !pinBtn.dataset.on } })
      .then((list) => paint(list.some((x) => x.pinned && x.query === q))).catch(fail);
    $(".row-actions", head).append(pinBtn);
  }
  if (q && res.items.length > 1) {
    // Closer look: a vision-language model rates only the top few results (slow, so on request).
    api("/api/settings").then((st) => {
      if (!st.rerank?.enabled) return;
      const n = Math.min(st.rerank.top, res.items.length);
      const btn = h(`<button class="btn small" title="A slower model looks at the top ${n} photos one by one and re-orders them">✨ ${res.deep ? "Look again" : "Look closer"}</button>`);
      btn.onclick = async () => {
        btn.disabled = true;
        try {
          const { job_id, total } = await api("/api/search/rerank", { method: "POST", body: { q, ids: res.items.slice(0, n).map((i) => i.id) } });
          for (;;) {
            const j = await api(`/api/jobs/${job_id}`);
            if (j.state === "failed") throw new Error(j.error);
            if (j.state === "done") break;
            btn.textContent = `Looking… ${j.done}/${total}`;
            await new Promise((r) => setTimeout(r, 600));
          }
          const p = new URLSearchParams(params);
          if (p.get("deep")) route(); else { p.set("deep", "1"); go(`#/search?${p}`); }
        } catch (e) { fail(e); btn.disabled = false; btn.textContent = "✨ Look closer"; }
      };
      $(".row-actions", head).append(btn);
    }).catch(() => {});
  }
  if (res.hidden_copies || params.get("copies")) {
    const c = h(`<span class="chip" title="The same picture saved more than once is shown once">${params.get("copies") ? "Showing every copy ✕" : `${res.hidden_copies} ${res.hidden_copies === 1 ? "copy" : "copies"} hidden · show`}</span>`);
    c.onclick = () => setParam("copies", params.get("copies") ? "" : "1");
    f.append(c);
  }
  if (res.rejected || params.get("rejected")) {
    const c = h(`<span class="chip" title="Photos you marked 👎 Not a match for this search">${params.get("rejected") ? `Showing ${res.rejected} you rejected ✕` : `👎 ${res.rejected} rejected · show`}</span>`);
    c.onclick = () => setParam("rejected", params.get("rejected") ? "" : "1");
    f.append(c);
  }
  if (res.deep) {
    const note = h(`<span class="chip" title="Show the usual order">✨ Top ${res.deep} re-ordered by a closer look ✕</span>`);
    note.onclick = () => setParam("deep", "");
    f.append(note);
  }

  results.innerHTML = "";
  if (!res.indexed) {
    results.append(emptyState("⏳", "Still learning your photos", "Nothing is indexed yet. Results will appear as soon as the first photos are ready.", '<a class="btn" href="#/sources">See progress</a>'));
    return;
  }
  const strongCount = res.items.filter((i) => i.tier !== "maybe").length;
  head.append(h(`<div class="legend"><span class="muted">${strongCount ? plural(strongCount, "strong match", "strong matches") : "No strong matches"} among ${fmt(res.indexed)} photos</span>${legendItems}</div>`));
  // 👍/👎 refinement: kept in the URL so Back undoes it.
  const like = new Set(res.parsed.like), dislike = new Set(res.parsed.dislike);
  // Favourites, 4-5 stars and collections made from a search naming a feeling teach Lumen that feeling.
  state.searchContext = res.parsed.feelings?.length ? { q, view: "search" } : null;
  if (q) state.trayActions = searchVerdictActions(q);
  const feedback = {
    like, dislike,
    toggle: (id, act) => {
      const [on, off] = act === "like" ? [like, dislike] : [dislike, like];
      on.has(id) ? on.delete(id) : on.add(id);
      off.delete(id);
      // Saved as well, so Lumen can learn your taste from it over time.
      api("/api/feedback", { method: "POST", body: { q, photo_id: id, verdict: like.has(id) ? 1 : dislike.has(id) ? -1 : 0 } }).catch(() => {});
      const p = new URLSearchParams(params);
      like.size ? p.set("like", [...like].join(",")) : p.delete("like");
      dislike.size ? p.set("dislike", [...dislike].join(",")) : p.delete("dislike");
      go(`#/search?${p}`);
    },
  };
  if (like.size || dislike.size) {
    const bar = h(`<div class="refine-bar fade-in">${I.similar}<span>Refined with <strong>${like.size} 👍</strong> and <strong>${dislike.size} 👎</strong>. Keep rating to get closer.</span><button class="link">Start over</button></div>`);
    $("button", bar).onclick = () => { const p = new URLSearchParams(params); p.delete("like"); p.delete("dislike"); go(`#/search?${p}`); };
    head.append(bar);
  } else {
    head.append(h(`<p class="hint" style="margin:0">Not quite it? Hover a photo and press 👍 or 👎. Lumen will steer the results.</p>`));
  }
  const slideBtn = h(`<button class="btn small">${I.slides} Slideshow</button>`);
  slideBtn.onclick = () => playSlideshow(res.items.filter((i) => i.tier !== "maybe").length ? res.items.filter((i) => i.tier !== "maybe") : res.items, title || q);
  $(".row-actions", head).prepend(slideBtn);
  // Intent pills, tier filter and live sliders (re-rank in the browser from each result's parts).
  const slots = res.parsed.slots;
  const hasParts = res.items.some((i) => i.parts);
  const tune = { emotion: 0.5, energy: 0, strict: 0.5, show: store.get("tier-filter", "all") };
  if (slots && (slots.conversational || slots.feelings.length || slots.movement || slots.implied_movement.length
      || ["framing", "mood", "comp", "style"].some((f) => slots[f].length))) head.append(intentBar(slots, res.parsed, params));
  const tools = h('<div class="tune-bar"></div>');
  tools.append(h(`<span class="seg" role="group" aria-label="Show">${[["all", "All"], ["strong", "Spot on & Strong"], ["maybe", "Possible"]].map(([k, l]) => `<button type="button" data-show="${k}">${l}</button>`).join("")}</span>`));
  if (hasParts) {
    tools.append(h(`<label class="tune">Emotion <input type="range" min="0" max="1" step="0.05" value="0.5" data-t="emotion" aria-label="Emotion intensity"><span class="muted">neutral ↔ deep</span></label>`));
    tools.append(h(`<label class="tune">Movement <input type="range" min="-1" max="1" step="0.05" value="0" data-t="energy" aria-label="Movement"><span class="muted">still ↔ dynamic</span></label>`));
    if (res.items.some((i) => i.parts && i.parts.subject != null)) tools.append(h(`<label class="tune">Subject <input type="range" min="0" max="1" step="0.05" value="0.5" data-t="strict" aria-label="Subject strictness"><span class="muted">loose ↔ strict</span></label>`));
  }
  head.append(tools);
  let grids = [];
  const draw = () => {
    $$("[data-show]", tools).forEach((b) => b.classList.toggle("active", b.dataset.show === tune.show));
    const ranked = retune(res.items, res.parsed.tiers, tune);
    const shown = tune.show === "all" ? ranked : ranked.filter((i) => (tune.show === "maybe") === (i.tier === "maybe"));
    results.innerHTML = "";
    grids = renderTiered(results, shown, emptyState("🔍", tune.show === "all" ? "No photos found" : "None in this group", tune.show === "all" ? "Try other words, or fewer of them." : "Show all to see the rest."), { feedback });
  };
  $$("[data-show]", tools).forEach((b) => (b.onclick = () => { tune.show = b.dataset.show; store.set("tier-filter", tune.show); draw(); }));
  $$("input[data-t]", tools).forEach((inp) => (inp.oninput = () => { tune[inp.dataset.t] = Number(inp.value); draw(); }));
  draw();
  selAll.onclick = () => grids.forEach((g) => g.selectAll());
}

// Re-rank results from their component scores as the sliders move: emotion intensity weights the
// feeling, movement leans to dynamic or still, strictness weights the subject. Neutral sliders keep
// the server's order. Tiers are recomputed with the same thresholds the server uses.
function retune(items, tiers, t) {
  if (!tiers || !items.some((i) => i.parts)) return items;
  const emo = (t.emotion - 0.5) * 1.6, strict = (t.strict - 0.5) * 1.6, energy = t.energy * 0.8;
  if (!emo && !strict && !energy) return items;
  const out = items.map((i) => {
    const p = i.parts || {};
    const z = i.z + emo * (p.feeling ?? 0) + strict * (p.subject ?? 0) + energy * ((p.dynamic ?? 0) - (p.still ?? 0)) / 2;
    let tier = z >= tiers.best ? "best" : z >= tiers.good ? "good" : "maybe";
    if (p.subject != null && p.feeling != null) {
      const weakest = Math.min(p.subject, p.feeling);
      if (tier === "best" && weakest < tiers.part_spot_on) tier = "good";
      if (tier === "good" && weakest < tiers.part_strong) tier = "maybe";
    }
    return { ...i, z: Math.round(z * 100) / 100, tier };
  });
  return out.sort((a, b) => b.z - a.z);
}

// What Lumen understood, as pills; × drops that part of the search.
function intentBar(sl, parsed, params) {
  const ignore = new Set((params.get("ignore") || "").split(",").filter(Boolean));
  const W = { still: "stillness", slow_walk: "walking slowly", dynamic: "dynamic movement", blur: "motion blur", solo_subject: "a lone subject",
    crowd: "a crowd", empty_scene: "an empty scene", negative_space: "negative space", overcast: "overcast", rain: "rain", fog: "fog",
    low_key: "low-key", golden_hour: "golden hour", night: "night", snow: "snow", silhouette: "silhouette", reflection: "reflection",
    frame_within_frame: "frame within a frame", leading_lines: "leading lines", symmetry: "symmetry", street: "street photography",
    documentary: "documentary", fine_art_minimalist: "fine art", architectural: "architecture", environmental_portrait: "portrait",
    landscape: "landscape", cinematic: "cinematic", night_noir: "noir", abstract: "abstract", still_life: "still life", action: "action",
    monochrome: "black and white", high_contrast_bw: "high-contrast black and white", muted_tones: "muted colours",
    vibrant: "vibrant colour", complementary: "complementary colours" };
  const pills = [];
  if (sl.subject) pills.push(["subject", "Subject", esc(sl.subject), null]);
  if (sl.feelings.length) pills.push(["feeling", "Feeling", sl.feelings.map(esc).join(", "), "feelings"]);
  if (sl.movement) pills.push(["movement", "Movement", W[sl.movement], "movement"]);
  else if (sl.implied_movement.length) pills.push(["movement", "Movement", `${sl.implied_movement.map((m) => W[m]).join(" or ")} <span class="muted">(implied)</span>`, "movement"]);
  for (const [fam, label] of [["framing", "Framing"], ["mood", "Atmosphere"], ["comp", "Composition"], ["style", "Style"], ["look", "Colour"]])
    if (sl[fam] && sl[fam].length) pills.push([fam, label, sl[fam].map((x) => W[x] || x).join(", "), fam]);
  const bar = h(`<div class="intent-bar" aria-label="What Lumen understood">${pills.map(([k, label, val, drop]) =>
    `<span class="pill" data-k="${k}"><span class="muted">${label}</span> ${val}${drop ? `<button type="button" data-drop="${drop}" aria-label="Drop ${label}" title="Search without this">×</button>` : ""}</span>`).join("")}
    ${ignore.size ? `<button type="button" class="link" data-restore>Bring back ${[...ignore].join(", ")}</button>` : ""}</div>`);
  const set = (next) => { const p = new URLSearchParams(params); next.size ? p.set("ignore", [...next].join(",")) : p.delete("ignore"); go(`#/search?${p}`); };
  $$("[data-drop]", bar).forEach((b) => (b.onclick = () => set(new Set([...ignore, b.dataset.drop]))));
  $("[data-restore]", bar)?.addEventListener("click", () => set(new Set()));
  return bar;
}

async function renderVibe(view, id, params) {
  const mode = params.get("mode") === "vibe_and_subject" ? "vibe_and_subject" : "vibe_only";
  const [items, photo] = await Promise.all([api(`/api/photos/${id}/vibe?mode=${mode}&limit=120`), api(`/api/photos/${id}`)]);
  const head = h(`<div class="page-head fade-in"><div style="display:flex;gap:16px;align-items:center">
      <img src="${previewUrl(id)}" alt="" style="width:84px;height:84px;object-fit:cover;border-radius:16px;box-shadow:var(--shadow);cursor:pointer">
      <div><h1>More with this vibe</h1><p>${esc(photo.name)} · the same feeling, movement, light and framing, anywhere in your library</p></div></div>
      <div class="row-actions"><span class="seg">${[["vibe_only", "Vibe only"], ["vibe_and_subject", "Vibe and subject"]].map(([k, l]) => `<button type="button" data-m="${k}" class="${k === mode ? "active" : ""}">${l}</button>`).join("")}</span></div></div>`);
  $("img", head).onclick = () => openLightbox([photo], 0);
  $$("[data-m]", head).forEach((b) => (b.onclick = () => go(`#/vibe/${id}?mode=${b.dataset.m}`)));
  view.append(head);
  const g = new JGrid(items, { onOpen: (i) => openLightbox(items, i) });
  view.append(items.length ? g.el : emptyState("〰", "Nothing with this vibe yet", "As more photos are indexed, they'll show up here."));
}

async function renderCounterpoint(view, id) {
  const [items, photo] = await Promise.all([api(`/api/photos/${id}/counterpoint?limit=90`), api(`/api/photos/${id}`)]);
  const head = h(`<div class="page-head fade-in"><div style="display:flex;gap:16px;align-items:center">
      <img src="${previewUrl(id)}" alt="" style="width:84px;height:84px;object-fit:cover;border-radius:16px;box-shadow:var(--shadow)">
      <div><h1>Visual counterpoint</h1><p>The same kind of subject or place, with the opposite feeling. Pick one to try them as a diptych.</p></div></div></div>`);
  view.append(head);
  const g = new JGrid(items, { onOpen: (i) => openDiptych(photo, items[i]) });
  view.append(items.length ? g.el : emptyState("◐", "No counterpoint found", "Nothing in your library looks related enough yet."));
}

// Two photos side by side, as they'd hang or appear in a carousel: border, shape, order, save.
function openDiptych(a, b) {
  let left = a, right = b, border = 24, shape = "natural";
  const el = h(`<div class="diptych" role="dialog" aria-label="Diptych">
    <div class="dp-tools"><strong>Diptych</strong>
      <label>Border <input type="range" min="0" max="80" value="24" data-d="border"></label>
      <span class="seg">${[["natural", "As shot"], ["square", "Square"], ["portrait", "4:5"]].map(([k, l]) => `<button type="button" data-s="${k}">${l}</button>`).join("")}</span>
      <button class="btn small" data-a="swap">⇄ Swap</button><button class="btn small" data-a="save">Save as collection</button>
      <button class="icon-btn" data-a="close" aria-label="Close">${I.close}</button></div>
    <div class="dp-stage"></div></div>`);
  const draw = () => {
    $$("[data-s]", el).forEach((x) => x.classList.toggle("active", x.dataset.s === shape));
    const fit = shape === "square" ? "aspect-ratio:1/1;object-fit:cover" : shape === "portrait" ? "aspect-ratio:4/5;object-fit:cover" : "";
    $(".dp-stage", el).innerHTML = `<div class="dp-sheet" style="padding:${border}px;gap:${border}px">${[left, right].map((p) => `<img src="/api/photos/${p.id}/original" alt="${esc(p.name)}" style="${fit}">`).join("")}</div>`;
  };
  const close = () => { el.remove(); document.removeEventListener("keydown", onKey, true); };
  const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
  document.addEventListener("keydown", onKey, true);
  $("[data-d=border]", el).oninput = (e) => { border = Number(e.target.value); draw(); };
  el.onclick = async (e) => {
    const sh = e.target.closest("[data-s]")?.dataset.s;
    if (sh) { shape = sh; draw(); return; }
    const act = e.target.closest("[data-a]")?.dataset.a;
    if (act === "close") close();
    if (act === "swap") { [left, right] = [right, left]; draw(); }
    if (act === "save") {
      try {
        const c = await api("/api/collections", { method: "POST", body: { name: `Diptych: ${left.name} + ${right.name}`.slice(0, 120), emoji: "◐", photo_ids: [left.id, right.id] } });
        toast(`Saved as <strong>${esc(c.name)}</strong>`, { action: "Open", onAction: () => { close(); go(`#/collection/${c.id}`); } });
      } catch (err) { fail(err); }
    }
  };
  document.body.append(el);
  draw();
}

// Before/after wipe between two photos of the same spot: drag the handle, or crossfade.
function openWipe(a, b) {
  const [old, now] = (a.taken_at || 0) <= (b.taken_at || 0) ? [a, b] : [b, a];
  const when = (p) => (p.taken_at ? new Date(p.taken_at * 1000).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "");
  const el = h(`<div class="diptych wipe" role="dialog" aria-label="Compare across time">
    <div class="dp-tools"><strong>Echoes across time</strong><span class="muted">${esc(when(old))} → ${esc(when(now))}</span>
      <span class="seg"><button type="button" data-m="wipe" class="active">Wipe</button><button type="button" data-m="fade">Crossfade</button></span>
      <button class="icon-btn" data-a="close" aria-label="Close">${I.close}</button></div>
    <div class="dp-stage"><div class="wipe-box"><img class="w-old" src="/api/photos/${old.id}/original" alt="${esc(old.name)}"><img class="w-new" src="/api/photos/${now.id}/original" alt="${esc(now.name)}"><div class="w-handle"></div></div>
    <input type="range" class="w-range" min="0" max="100" value="50" aria-label="Before and after"></div></div>`);
  let mode = "wipe";
  const top = $(".w-new", el), handle = $(".w-handle", el), range = $(".w-range", el);
  const draw = () => {
    const v = Number(range.value);
    top.style.clipPath = mode === "wipe" ? `inset(0 0 0 ${v}%)` : "none";
    top.style.opacity = mode === "fade" ? v / 100 : 1;
    handle.style.left = `${v}%`;
    handle.hidden = mode !== "wipe";
  };
  range.oninput = draw;
  const box = $(".wipe-box", el);
  box.onpointermove = (e) => { if (mode === "wipe" && e.buttons) { const r = box.getBoundingClientRect(); range.value = ((e.clientX - r.left) / r.width) * 100; draw(); } };
  const close = () => { el.remove(); document.removeEventListener("keydown", onKey, true); };
  const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
  document.addEventListener("keydown", onKey, true);
  el.onclick = (e) => {
    const m = e.target.closest("[data-m]")?.dataset.m;
    if (m) { mode = m; $$("[data-m]", el).forEach((x) => x.classList.toggle("active", x.dataset.m === m)); draw(); }
    if (e.target.closest("[data-a=close]")) close();
  };
  document.body.append(el);
  draw();
}

async function loadEchoThumbs(box) {
  const id = Number(box.dataset.echoes);
  const items = await api(`/api/photos/${id}/echoes`).catch(() => []);
  const me = lb.items[lb.idx];
  box.innerHTML = items.map((p, k) => `<button class="echo-thumb" data-k="${k}" title="${esc(p.echo.days)} days apart, ${esc(p.echo.meters)} m away"><img src="${previewUrl(p.id)}" alt=""><span>${p.taken_at ? new Date(p.taken_at * 1000).getFullYear() : ""}</span></button>`).join("");
  $$(".echo-thumb", box).forEach((b) => (b.onclick = () => openWipe(me, items[Number(b.dataset.k)])));
}

async function renderSimilar(view, id) {
  const [items, photo] = await Promise.all([api(`/api/photos/${id}/similar?limit=120`), api(`/api/photos/${id}`)]);
  const head = h(`<div class="page-head fade-in"><div style="display:flex;gap:16px;align-items:center">
      <img src="${previewUrl(id)}" alt="" style="width:84px;height:84px;object-fit:cover;border-radius:16px;box-shadow:var(--shadow);cursor:pointer">
      <div><h1>Photos like this one</h1><p>${esc(photo.name)} · ${fmtDate(photo.taken_at)}</p></div></div>
      <div class="row-actions"><button class="btn small">Select all</button></div></div>`);
  $("img", head).onclick = () => openLightbox([photo], 0);
  view.append(head);
  const grids = renderTiered(view, items, emptyState("🌫️", "Nothing similar yet", "As more photos are indexed, look-alikes will show up here."));
  $(".btn", head).onclick = () => grids.forEach((g) => g.selectAll());
}

async function renderLike(view, params) {
  const ids = (params.get("ids") || "").split(",").map(Number).filter(Boolean);
  const items = await api("/api/similar", { method: "POST", body: { photo_ids: ids } });
  const head = h(`<div class="page-head fade-in"><div><h1>More like your selection</h1><p>Based on ${plural(ids.length, "photo")} you picked</p></div>
     <div class="row-actions"><button class="btn small">Select all</button></div></div>`);
  view.append(head);
  const grids = renderTiered(view, items, emptyState("🌫️", "Nothing similar found", "Try selecting different photos."));
  $(".btn", head).onclick = () => grids.forEach((g) => g.selectAll());
}

// ------------------------------------------------------------------ library
// Camera, lens and date-range filters, kept in the URL (camera, lens, date_from, date_to).
const GEAR_KEYS = ["camera", "lens", "date_from", "date_to"];
async function gearFilters(params, setParam) {
  const gear = await api("/api/gear").catch(() => ({ cameras: [], lenses: [] }));
  const out = [];
  const pick = (key, list, label) => {
    const cur = params.get(key) || "";
    if (list.length < 2 && !cur) return;
    const sel = h(`<select aria-label="${label}"><option value="">${label}: any</option>${list.map((x) => `<option value="${esc(x.name)}" ${x.name === cur ? "selected" : ""}>${esc(x.name)} (${fmt(x.count)})</option>`).join("")}</select>`);
    sel.onchange = () => setParam(key, sel.value);
    out.push(sel);
  };
  pick("camera", gear.cameras, "Camera");
  pick("lens", gear.lenses, "Lens");
  const range = h(`<span class="date-range" title="Taken between these dates"><input type="date" aria-label="From" value="${esc(params.get("date_from") || "")}"><span class="muted">–</span><input type="date" aria-label="To" value="${esc(params.get("date_to") || "")}"></span>`);
  const [from, to] = $$("input", range);
  from.onchange = () => setParam("date_from", from.value);
  to.onchange = () => setParam("date_to", to.value);
  out.push(range);
  return out;
}

async function renderLibrary(view, params) {
  const year = params.get("year");
  const order = params.get("order") || "newest";
  const fav = params.get("fav") === "1", stars = Number(params.get("stars") || 0), tag = params.get("tag");
  const pick = params.get("pick");
  const stacks = params.get("stacks") !== "0";      // bursts fold into their best frame unless switched off
  const extra = `${fav ? "&favorite=true" : ""}${stars ? `&min_rating=${stars}` : ""}${tag ? `&tag=${encodeURIComponent(tag)}` : ""}${GEAR_KEYS.filter((k) => params.get(k)).map((k) => `&${k}=${encodeURIComponent(params.get(k))}`).join("")}${pick ? `&pick=${pick}` : ""}`;
  const [years, tags] = await Promise.all([api("/api/years"), api("/api/tags")]);
  const head = h(`<div class="page-head fade-in"><div><h1>Library</h1><p class="lib-count">&nbsp;</p></div>
     <div class="row-actions"><select class="input" style="height:36px;width:auto;border-radius:999px" aria-label="Order">
       <option value="newest">Newest first</option><option value="oldest" ${order === "oldest" ? "selected" : ""}>Oldest first</option><option value="best" ${order === "best" ? "selected" : ""}>Best looking first</option></select></div></div>`);
  const link = (change) => { const p = new URLSearchParams(params); for (const [k, v] of Object.entries(change)) v ? p.set(k, v) : p.delete(k); return `#/library?${p}`; };
  $("select", head).onchange = (e) => go(link({ order: e.target.value }));
  const libCull = h('<button class="btn small" title="Pick and reject the photos shown here with the keyboard">✓ Cull</button>');
  libCull.onclick = () => openCull(all, "Library");
  $(".row-actions", head).prepend(libCull);
  view.append(head);
  const gearRow = h('<div class="filters" style="margin-bottom:12px"></div>');
  for (const el of await gearFilters(params, (k, v) => go(link({ [k]: v })))) gearRow.append(el);
  view.append(gearRow);
  view.append(h(`<div class="chips" style="margin-bottom:12px">
    <a class="chip ${fav ? "active" : ""}" href="${link({ fav: fav ? "" : "1" })}">♥ Favourites</a>
    <a class="chip ${stars >= 4 ? "active" : ""}" href="${link({ stars: stars >= 4 ? "" : "4" })}">★★★★ and up</a>
    <a class="chip ${pick === "1" ? "active" : ""}" href="${link({ pick: pick === "1" ? "" : "1" })}">✓ Picked</a>
    <a class="chip ${pick === "-1" ? "active" : ""}" href="${link({ pick: pick === "-1" ? "" : "-1" })}">✕ Rejected</a>
    <a class="chip ${stacks ? "active" : ""}" href="${link({ stacks: stacks ? "0" : "" })}" title="Show each burst of near-identical shots as its best frame">🎞️ Stack bursts</a>
    ${tags.slice(0, 12).map((t) => `<a class="chip ${tag === t.tag ? "active" : ""}" href="${link({ tag: tag === t.tag ? "" : t.tag })}">#${esc(t.tag)} <span class="n">${t.n}</span></a>`).join("")}</div>`));
  if (years.length) {
    const chips = h('<div class="chips" style="margin-bottom:20px"></div>');
    chips.append(h(`<a class="chip ${!year ? "active" : ""}" href="#/library?order=${order}">All</a>`));
    years.forEach((y) => chips.append(h(`<a class="chip ${year == y.year ? "active" : ""}" href="#/library?order=${order}&year=${y.year}">${y.year} <span class="n">${fmt(y.count)}</span></a>`)));
    view.append(chips);
  }
  const body = h("<div></div>");
  const sentinel = h('<div style="height:1px"></div>');
  view.append(body, sentinel);
  const months = new Map();
  const all = [];
  let offset = 0, total = Infinity, loading = false;
  const load = async () => {
    if (loading || offset >= total) return;
    loading = true;
    const res = await api(`/api/photos?offset=${offset}&limit=300&order=${order}${year ? `&year=${year}` : ""}${extra}${stacks ? "&stacks=true" : ""}`);
    total = res.total;
    offset += res.consumed ?? res.items.length;
    $(".lib-count", head).textContent = total ? plural(total, "photo") : "";
    if (!total) body.append(emptyState("🖼️", "No photos yet", "Add a folder in Sources and they'll appear here.", '<a class="btn primary" href="#/sources">Add folders</a>'));
    const fresh = new Map();
    for (const it of res.items) {
      const key = order === "best" ? "Best looking first" : it.taken_at ? fmtDate(it.taken_at, { year: "numeric", month: "long" }) : "Undated";
      if (!fresh.has(key)) fresh.set(key, []);
      fresh.get(key).push(it);
    }
    for (const [key, items] of fresh) {
      let m = months.get(key);
      if (!m) {
        const sec = h(`<section class="month"><div class="group-head"><h3>${esc(key)}</h3><span class="sub"></span></div></section>`);
        const grid = new JGrid([], { onOpen: (idx) => openLightbox(all, all.indexOf(grid.items[idx])) });
        sec.append(grid.el);
        body.append(sec);
        m = { grid, sec };
        months.set(key, m);
      }
      m.grid.add(items);
      all.push(...items);
      $(".sub", m.sec).textContent = plural(m.grid.items.length, "photo");
    }
    loading = false;
  };
  const io = new IntersectionObserver((e) => { if (e[0].isIntersecting) load().catch(fail); }, { rootMargin: "1200px" });
  io.observe(sentinel);
  await load();
}

// ------------------------------------------------------------------ collections
function collectionCard(c) {
  const ids = c.preview_ids || [];
  const media = ids.length
    ? `<div class="mosaic n${Math.min(ids.length, 3)}">${ids.slice(0, 3).map((id) => `<img loading="lazy" src="${previewUrl(id)}" alt="">`).join("")}</div>`
    : `<div class="mosaic-empty">${esc(c.emoji || "📁")}</div>`;
  return h(`<a class="ccard fade-in" href="#/collection/${c.id}">
    ${media}${c.kind === "smart" ? '<span class="badge">✨ Smart</span>' : ""}
    <div class="ccard-body"><div class="ccard-emoji" style="${c.color ? `background:${c.color}33` : ""}">${esc(c.emoji || "📁")}</div>
    <div style="min-width:0"><div class="ccard-title">${esc(c.name)}</div><div class="ccard-sub">${plural(c.count, "photo")}</div></div></div></a>`);
}

function newCollectionCard(preset = {}) {
  const el = h(`<button class="ccard new"><span><span class="plus">+</span>New collection</span></button>`);
  el.onclick = () => openCollectionEditor(preset);
  return el;
}

// Zine / series sequencer: order photos along an arc, show how smooth each step is, drag to reorder.
async function renderZine(view, params) {
  const ids = (params.get("ids") || "").split(",").map(Number).filter(Boolean);
  const title = params.get("title") || "Series";
  let arc = params.get("arc") || "smooth_flow";
  view.append(h(`<div class="page-head fade-in"><div><h1>Sequence ${helpQ("05-curation-and-zines#sequence")}</h1><p>${esc(title)}</p></div>
    <div class="row-actions"><span class="seg">${[["smooth_flow", "Smooth flow"], ["rising", "Rising"], ["calm_resolution", "Calm resolution"]].map(([k, l]) => `<button type="button" data-arc="${k}">${l}</button>`).join("")}</span>
    <button class="btn small" data-a="save">Save in this order</button><button class="btn small" data-a="pdf">Zine PDF</button><button class="btn small" data-a="zip">Numbered zip</button><button class="btn small" data-a="export">Export numbering</button></div></div>`));
  if (ids.length < 2) { view.append(emptyState("📖", "Pick at least two photos", "Select photos and choose Sequence, or start from a hidden photo essay.")); return; }
  const strip = h('<div class="zine-strip"></div>');
  view.append(strip);
  let items = [], smooth = [];
  const draw = () => {
    $$("[data-arc]", view).forEach((b) => b.classList.toggle("active", b.dataset.arc === arc));
    strip.innerHTML = items.map((it, k) => `${k ? `<span class="zine-join" title="How smoothly this follows the previous photo"><i style="opacity:${0.25 + 0.75 * (smooth[k - 1] ?? 0.5)}" class="${(smooth[k - 1] ?? 1) < 0.35 ? "jump" : ""}"></i></span>` : ""}
      <figure class="zine-frame" draggable="true" data-k="${k}"><img src="${previewUrl(it.id)}" alt=""><figcaption>${k + 1}</figcaption></figure>`).join("");
    let from = null;
    $$(".zine-frame", strip).forEach((f) => {
      f.ondragstart = () => { from = Number(f.dataset.k); };
      f.ondragover = (e) => e.preventDefault();
      f.ondrop = async (e) => {
        e.preventDefault();
        const to = Number(f.dataset.k);
        if (from == null || from === to) return;
        const [m] = items.splice(from, 1);
        items.splice(to, 0, m);
        smooth = (await api("/api/sequence/smoothness", { method: "POST", body: { photo_ids: items.map((i) => i.id) } })).smoothness;
        draw();
      };
      f.onclick = () => openLightbox(items, Number(f.dataset.k));
    });
  };
  const load = async () => {
    const r = await api("/api/sequence", { method: "POST", body: { photo_ids: ids, arc } });
    items = r.items; smooth = r.smoothness; draw();
  };
  $$("[data-arc]", view).forEach((b) => (b.onclick = () => { arc = b.dataset.arc; load().catch(fail); }));
  $("[data-a=save]", view).onclick = async () => {
    const c = await api("/api/collections", { method: "POST", body: { name: title.replace(/ \(\d+ photos\)$/, "").slice(0, 110) + " · sequence", emoji: "📖", photo_ids: items.map((i) => i.id) } }).catch(fail);
    if (c) toast(`Saved as <strong>${esc(c.name)}</strong>`, { action: "Open", onAction: () => go(`#/collection/${c.id}`) });
  };
  $("[data-a=pdf]", view).onclick = () => downloadPost("/api/export/zine", { photo_ids: items.map((i) => i.id), title, captions: true }, `${title}.pdf`);
  $("[data-a=zip]", view).onclick = () => openExport(items.map((i) => i.id), title, { numbered: true });
  $("[data-a=export]", view).onclick = () => {
    const text = items.map((it, k) => `${String(k + 1).padStart(2, "0")}\t${it.name}`).join("\n") + "\n";
    const a = h(`<a download="${esc(title.replace(/[^\w -]+/g, "").trim() || "sequence")}.txt"></a>`);
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    a.click();
  };
  await load();
}

async function renderInsights(view) {
  const [d, map] = await Promise.all([api("/api/insights"), api("/api/insights/map")]);
  view.append(h(`<div class="page-head fade-in"><div><h1>Insights</h1><p>Your photographic signature, the places your camera rarely goes, and photo essays hiding in your archive.</p></div></div>`));
  const sig = d.signature;
  view.append(h(`<section class="panel fade-in"><h2>Your signature ${helpQ("05-curation-and-zines#insights")}</h2>${sig.lines.length
    ? `<ul class="sig-lines">${sig.lines.map((l) => `<li>${esc(l)}</li>`).join("")}</ul><p class="muted" style="margin:0">From ${fmt(sig.loved)} photos you love: favourites, 4–5 stars, collections and 👍.</p>`
    : `<p class="muted" style="margin:0">${sig.loved < sig.needed ? `Mark at least ${sig.needed} photos you love (♥, 4–5 stars, a collection or 👍) and Lumen will describe what they have in common. You have ${fmt(sig.loved)}.` : "Nothing sets the photos you love apart from the rest yet."}</p>`}</section>`));
  // The map: stillness <-> movement across, calm/melancholy <-> joy/energy up.
  const W = 720, H = 420, sx = (x) => W / 2 + (x / 3) * (W / 2 - 20), sy = (y) => H / 2 - (y / 3) * (H / 2 - 20);
  const pts = map.points.map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${p.loved ? 4.5 : 2.6}" class="${p.loved ? "loved" : ""}" data-id="${p.id}"><title>Open</title></circle>`).join("");
  const mapEl = h(`<section class="panel fade-in"><h2>Your archive, by feeling and movement</h2>
    <svg class="dna-map" viewBox="0 0 ${W} ${H}" role="img" aria-label="Photos placed by stillness and movement, and calm and joy">
      <line x1="${W / 2}" y1="10" x2="${W / 2}" y2="${H - 10}"/><line x1="10" y1="${H / 2}" x2="${W - 10}" y2="${H / 2}"/>
      <text x="14" y="${H / 2 - 8}">stillness</text><text x="${W - 14}" y="${H / 2 - 8}" text-anchor="end">movement</text>
      <text x="${W / 2 + 8}" y="22">joy · energy</text><text x="${W / 2 + 8}" y="${H - 14}">calm · melancholy</text>${pts}</svg>
    <p class="muted" style="margin:6px 0 0">Larger dots are photos you love. Click a dot to open it.</p></section>`);
  $$("circle", mapEl).forEach((c) => (c.onclick = async () => openLightbox([await api(`/api/photos/${c.dataset.id}`)], 0)));
  view.append(mapEl);
  for (const b of d.blind_spots) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>Blind spot: ${esc(b.name)}</h2><span class="muted">${b.share_loved}% of the photos you love, ${b.share_all}% of your library. Good photos from there you haven't rated:</span></div></section>`);
    sec.append(new JGrid(b.photos, { onOpen: (i) => openLightbox(b.photos, i) }).el);
    view.append(sec);
  }
  const echoSeries = await api("/api/echoes").catch(() => []);
  if (echoSeries.length) {
    const sec = h(`<section class="section fade-in"><div class="section-head"><h2>Visual echoes across time</h2><span class="muted">The same spots, photographed again in another season or year</span></div><div class="essays"></div></section>`);
    for (const s of echoSeries.slice(0, 12)) {
      const card = h(`<div class="essay"><div class="essay-strip">${s.photos.map((p) => `<img src="${previewUrl(p.id)}" alt="">`).join("")}</div>
        <div class="essay-foot"><strong>${esc(s.from || "")} → ${esc(s.to || "")}</strong><span class="muted">${plural(s.photos.length, "photo")}</span><button class="btn small" data-a="cmp">Compare</button></div></div>`);
      $("[data-a=cmp]", card).onclick = () => openWipe(s.photos[0], s.photos[s.photos.length - 1]);
      $(".essays", sec).append(card);
    }
    view.append(sec);
  }
  const shelf = h(`<section class="section fade-in"><div class="section-head"><h2>Hidden photo essays</h2><span class="muted">Photos from different days that share a look and a feeling</span></div><div class="essays"></div></section>`);
  if (!d.essays.length) $(".essays", shelf).append(h('<p class="muted">None yet. Essays appear once there are enough photos from different days that belong together.</p>'));
  for (const e of d.essays) {
    const card = h(`<div class="essay"><div class="essay-strip">${e.photos.map((p) => `<img src="${previewUrl(p.id)}" alt="">`).join("")}</div>
      <div class="essay-foot"><strong>${esc(e.title)}</strong><span class="muted">${e.days ? `${e.days} days` : ""}</span>
      <button class="btn small" data-a="save">Save as collection</button><button class="btn small" data-a="zine">Sequence</button></div></div>`);
    $("[data-a=save]", card).onclick = async () => {
      const c = await api("/api/collections", { method: "POST", body: { name: e.title.replace(/ \(\d+ photos\)$/, "").slice(0, 120), emoji: "📖", photo_ids: e.photo_ids } }).catch(fail);
      if (c) toast(`Saved as <strong>${esc(c.name)}</strong>`, { action: "Open", onAction: () => go(`#/collection/${c.id}`) });
    };
    $("[data-a=zine]", card).onclick = () => go(`#/zine?ids=${e.photo_ids.join(",")}&title=${encodeURIComponent(e.title)}`);
    $(".essays", shelf).append(card);
  }
  view.append(shelf);
}

async function renderCollections(view) {
  const cols = await api("/api/collections");
  const head = h(`<div class="page-head fade-in"><div><h1>Collections</h1><p>Your own albums and catalogues — hand-picked, or smart ones that fill themselves.</p></div>
    <div class="row-actions"><button class="btn primary">${I.plus} New collection</button></div></div>`);
  $(".btn", head).onclick = () => openCollectionEditor();
  view.append(head);
  if (!cols.length) {
    const e = emptyState("📚", "No collections yet", "Group photos however you like: a trip, a person, a year, a feeling. Pick a name to start:");
    const chips = h('<div class="chips" style="justify-content:center"></div>');
    COLLECTION_IDEAS.forEach((n) => {
      const c = h(`<button class="chip">${esc(n)}</button>`);
      c.onclick = () => openCollectionEditor({ name: n });
      chips.append(c);
    });
    e.append(chips);
    view.append(e);
    return;
  }
  const grid = h('<div class="card-grid"></div>');
  cols.forEach((c) => grid.append(collectionCard(c)));
  grid.append(newCollectionCard());
  view.append(grid);
}

async function renderCollection(view, id) {
  const c = await api(`/api/collections/${id}`);
  const cover = c.cover_photo_id && c.items.some((i) => i.id === c.cover_photo_id) ? c.cover_photo_id : c.items[0]?.id;
  const heroEl = h(`<section class="c-hero fade-in ${cover ? "" : "noimg"}">
      ${cover ? `<img class="bg" src="${previewUrl(cover)}" alt="">` : ""}
      <div class="c-hero-inner">
        <div><div class="e">${esc(c.emoji || "📁")}</div><h1>${esc(c.name)}</h1>
          <p>${plural(c.count, "photo")}${c.kind === "smart" ? ` · ✨ Smart: “${esc(c.query)}”` : ""}${c.description ? ` · ${esc(c.description)}` : ""}</p></div>
        <div class="row-actions"></div>
      </div></section>`);
  const actions = $(".row-actions", heroEl);
  const btn = (label, icon, fn, extra = "") => { const b = h(`<button class="btn small ${extra}">${icon} ${label}</button>`); b.onclick = fn; actions.append(b); return b; };
  if (c.kind === "manual") {
    btn("Add photos", I.plus, () => {
      state.target = { id: c.id, name: c.name, emoji: c.emoji };
      toast(`Search for photos, select them, then press <strong>Add to ${esc(c.name)}</strong>.`);
      go("#/");
    });
  }
  if (c.count) btn("Play", I.slides, () => playSlideshow(c.items, c.name, c.description || ""));
  if (c.count) btn("Cull", "✓", () => openCull(c.items, c.name));
  if (c.count) btn("Describe", "✨", () => describePhotos({ photo_ids: c.items.map((i) => i.id) }, c.name));
  btn("Edit", I.edit, () => openCollectionEditor({ existing: c }));
  if (c.count) btn("Share", I.share, () => openShare(`/api/collections/${c.id}/share`, c.name));
  if (c.count) {
    btn("Copy to folder", I.copy, () => openFolderBrowser({
      mode: "pick", title: `Copy “${c.name}” to a folder`, subfolder: c.name,
      onPick: (dest, subfolder) => copyCollection(c, dest, subfolder),
    }));
    btn("Export", I.download, () => openExport(c.items.map((p) => p.id), c.name));
  }
  if (c.kind === "smart") {
    btn("Keep as is", I.star, async () => {
      if (!(await confirmDialog("Freeze this collection?", "It becomes a regular collection with the photos it holds right now, and stops updating itself. You can then add and remove photos by hand.", "Freeze"))) return;
      await api(`/api/collections/${c.id}/freeze`, { method: "POST" }).catch(fail);
      route();
    });
  }
  btn("Delete", I.trash, async () => {
    if (!(await confirmDialog(`Delete “${c.name}”?`, "Only the collection goes away. Your photos stay exactly where they are.", "Delete collection", true))) return;
    await api(`/api/collections/${c.id}`, { method: "DELETE" });
    if (state.target?.id === c.id) state.target = null;
    toast(`Deleted “${esc(c.name)}”`);
    go("#/collections");
  });
  view.append(heroEl);

  if (state.target?.id === c.id) state.target = null;

  if (!c.items.length) {
    view.append(c.kind === "smart"
      ? emptyState("✨", "Nothing matches yet", "This collection fills itself with photos that match its description. Try editing the description, or wait until more photos are indexed.")
      : emptyState(c.emoji || "📁", "This collection is empty", "Find photos with a search, select them, and add them here.", ""));
    if (c.kind === "manual") {
      const b = h(`<div style="text-align:center;margin-top:-40px;position:relative"><button class="btn primary">${I.plus} Find photos to add</button></div>`);
      $("button", b).onclick = () => actions.querySelector(".btn").click();
      view.append(b);
    }
    return;
  }
  const head = h(`<div class="section-head"><span class="muted">${c.kind === "smart" ? "Updates automatically as new photos are indexed." : "Select photos to remove them or pick a cover."}</span><button class="link">Select all</button></div>`);
  view.append(head);
  const grid = new JGrid(c.items, { coverId: c.cover_photo_id });
  view.append(grid.el);
  $(".link", head).onclick = () => grid.selectAll();

  const inThis = (ids) => ids.filter((i) => c.items.some((x) => x.id === i));
  state.trayActions = [
    { label: "Set as cover", icon: I.star, run: async (ids) => {
      const mine = inThis(ids);
      if (!mine.length) return;
      await api(`/api/collections/${c.id}`, { method: "PATCH", body: { cover_photo_id: mine[mine.length - 1] } }).catch(fail);
      clearSelection();
      route();
    } },
  ];
  if (c.kind === "manual") {
    state.trayActions.unshift({ label: "Remove from collection", icon: I.trash, run: async (ids) => {
      const mine = inThis(ids);
      await api(`/api/collections/${c.id}/photos/remove`, { method: "POST", body: { photo_ids: mine } }).catch(fail);
      toast(`Removed ${plural(mine.length, "photo")} from “${esc(c.name)}”`, {
        action: "Undo", onAction: async () => { await api(`/api/collections/${c.id}/photos`, { method: "POST", body: { photo_ids: mine } }); route(); },
      });
      clearSelection();
      route();
    } });
  }
}

async function addPhotosTo(col, ids) {
  approveFromSearch(ids);
  try {
    const res = await api(`/api/collections/${col.id}/photos`, { method: "POST", body: { photo_ids: ids } });
    const dup = ids.length - res.added;
    toast(`Added ${plural(res.added, "photo")} to ${esc(col.emoji || "")} <strong>${esc(col.name)}</strong>${dup ? ` (${dup} already there)` : ""}`, {
      action: "View", onAction: () => go(`#/collection/${col.id}`),
    });
    clearSelection();
  } catch (e) { fail(e); }
}

// ------------------------------------------------------------------ modals
// ------------------------------------------------------------------ export: privacy, size, captions, PDFs
async function downloadPost(path, body, filename) {
  const t = toast("Preparing the download…");
  try {
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `Export failed (${res.status})`);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await res.blob());
    a.download = filename.replace(/[\\/:*?"<>|]+/g, "").trim() || "export";
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  } catch (e) { fail(e); } finally { t?.close?.(); }
}

function openExport(ids, title, { numbered = false } = {}) {
  if (!ids.length) return toast("Nothing to export");
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("lumen.export") || "{}"); } catch { /* private window */ }
  const privacy = saved.privacy || "no_location", size = saved.size || "", caps = !!saved.captions;
  const m = openModal(`
    <div class="modal-head"><div><h2>Export ${plural(ids.length, "photo")}</h2><p>Copies are made; your originals are never changed.</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <form class="modal-body export-form" id="expf">
      <fieldset><legend>Privacy</legend>
        <label><input type="radio" name="privacy" value="keep" ${privacy === "keep" ? "checked" : ""}> Keep everything <span class="muted">— exact copies of the originals</span></label>
        <label><input type="radio" name="privacy" value="no_location" ${privacy === "no_location" ? "checked" : ""}> Remove location <span class="muted">— GPS taken out, camera and date kept</span></label>
        <label><input type="radio" name="privacy" value="none" ${privacy === "none" ? "checked" : ""}> Remove all metadata <span class="muted">— no location, camera, date or keywords</span></label>
      </fieldset>
      <fieldset><legend>Size</legend>
        <select class="input" name="size">${[["", "Original size"], ["4096", "Large — 4096 px"], ["2048", "Medium — 2048 px (web, email)"], ["1080", "Small — 1080 px (social)"]].map(([v, l]) => `<option value="${v}" ${v === size ? "selected" : ""}>${l}</option>`).join("")}</select>
      </fieldset>
      <label><input type="checkbox" name="captions" ${caps ? "checked" : ""}> Add alt text and captions <span class="muted">(captions.csv, written from what Lumen sees${privacy === "keep" ? "" : "; places left out when location is removed"})</span></label>
    </form>
    <div class="modal-foot"><button class="btn ghost" data-a="sheet">Contact sheet PDF</button><button class="btn ghost" data-close>Cancel</button><button class="btn primary" form="expf">Download zip</button></div>`);
  const read = () => {
    const f = new FormData($("#expf", m.el));
    const o = { privacy: f.get("privacy"), size: f.get("size") || "", captions: f.get("captions") === "on" };
    try { localStorage.setItem("lumen.export", JSON.stringify(o)); } catch { /* private window */ }
    return o;
  };
  $("#expf", m.el).onsubmit = (e) => {
    e.preventDefault();
    const o = read();
    m.close();
    downloadPost("/api/export", { photo_ids: ids, title, privacy: o.privacy, max_edge: o.size ? Number(o.size) : null, captions: o.captions, numbered }, `${title}.zip`);
  };
  $("[data-a=sheet]", m.el).onclick = () => { read(); m.close(); downloadPost("/api/export/contact-sheet", { photo_ids: ids, title }, `${title} - contact sheet.pdf`); };
}

function openModal(html, { wide = false } = {}) {
  const root = $("#modal-root");
  const back = h(`<div class="modal-backdrop"><div class="modal ${wide ? "wide" : ""}" role="dialog" aria-modal="true">${html}</div></div>`);
  const close = () => { back.remove(); document.removeEventListener("keydown", onKey, true); };
  // Esc closes only the top modal when one opens over another.
  const onKey = (e) => { if (e.key === "Escape" && root.lastElementChild === back) { e.stopPropagation(); close(); } };
  back.addEventListener("mousedown", (e) => { if (e.target === back) close(); });
  document.addEventListener("keydown", onKey, true);
  root.append(back);
  $$("[data-close]", back).forEach((b) => (b.onclick = close));
  const modal = $(".modal", back);
  setTimeout(() => $("input:not([type=radio]), textarea, button.primary", modal)?.focus(), 30);
  return { el: modal, close };
}

function confirmDialog(title, text, ok = "OK", danger = false) {
  return new Promise((resolve) => {
    const m = openModal(`<div class="modal-head"><div><h2>${esc(title)}</h2><p>${esc(text)}</p></div></div>
      <div class="modal-foot"><button class="btn ghost" data-close>Cancel</button><button class="btn primary ok" style="${danger ? "background:#e5484d;color:#fff" : ""}">${esc(ok)}</button></div>`);
    const origClose = m.close;
    let done = false;
    m.close = () => { origClose(); if (!done) resolve(false); };
    $$("[data-close]", m.el).forEach((b) => (b.onclick = () => m.close()));
    $(".ok", m.el).onclick = () => { done = true; origClose(); resolve(true); };
  });
}

function openCollectionEditor({ existing = null, name = "", kind = "manual", query = "", photoIds = [], onCreated } = {}) {
  const c = existing || {};
  let emoji = c.emoji || EMOJIS[Math.floor(Math.random() * 8)];
  let color = c.color || COLORS[0];
  const isEdit = !!existing;
  kind = c.kind || kind;
  const m = openModal(`
    <div class="modal-head"><div><h2>${isEdit ? "Edit collection" : "New collection"}</h2>
      <p>${isEdit ? "Rename it, change its look or what it's about." : photoIds.length ? `Starting with ${plural(photoIds.length, "selected photo")}.` : "Give it a name you'll recognise."}</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <form class="modal-body" id="ced">
      <div class="field"><label for="c-name">Name</label><input class="input" id="c-name" maxlength="120" required placeholder="e.g. Summer in Crete" value="${esc(c.name || name)}"></div>
      ${isEdit ? "" : `<div class="field"><label>How should it fill up?</label><div class="seg">
        <label><input type="radio" name="kind" value="manual" ${kind === "manual" ? "checked" : ""}><strong>🖐️ I'll pick photos</strong><span>Add exactly the ones you choose.</span></label>
        <label><input type="radio" name="kind" value="smart" ${kind === "smart" ? "checked" : ""}><strong>✨ Smart</strong><span>Describe it; matching photos join automatically.</span></label>
      </div></div>`}
      <div class="field" id="q-field"><label for="c-query">Describe what belongs in it</label>
        <textarea class="input" id="c-query" placeholder="e.g. sunsets over the sea, golden sky">${esc(c.query || query)}</textarea>
        <small id="q-count"></small><div class="preview-strip" id="q-prev"></div></div>
      <div class="field"><label>Icon</label><div class="emoji-grid">${EMOJIS.map((e) => `<button type="button" class="${e === emoji ? "on" : ""}">${e}</button>`).join("")}</div></div>
      <div class="field"><label>Colour</label><div class="swatches">${COLORS.map((x) => `<button type="button" aria-label="${x}" style="background:${x}" class="${x === color ? "on" : ""}" data-c="${x}"></button>`).join("")}</div></div>
      ${isEdit ? `<div class="field"><label for="c-desc">Note <span class="muted">(optional)</span></label><input class="input" id="c-desc" maxlength="300" value="${esc(c.description || "")}" placeholder="A few words about it"></div>` : ""}
    </form>
    <div class="modal-foot"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" form="ced" type="submit">${isEdit ? "Save" : "Create collection"}</button></div>`);
  const el = m.el;
  const qField = $("#q-field", el);
  const currentKind = () => (isEdit ? kind : $("input[name=kind]:checked", el).value);
  const syncKind = () => { qField.hidden = currentKind() !== "smart"; if (!qField.hidden) preview(); };
  $$("input[name=kind]", el).forEach((r) => (r.onchange = syncKind));
  $$(".emoji-grid button", el).forEach((b) => (b.onclick = () => { emoji = b.textContent; $$(".emoji-grid button", el).forEach((x) => x.classList.toggle("on", x === b)); }));
  $$(".swatches button", el).forEach((b) => (b.onclick = () => { color = b.dataset.c; $$(".swatches button", el).forEach((x) => x.classList.toggle("on", x === b)); }));
  const preview = debounce(async () => {
    const q = $("#c-query", el).value.trim();
    const box = $("#q-prev", el), count = $("#q-count", el);
    if (!q) { box.innerHTML = ""; count.textContent = "Lumen will keep it up to date as new photos arrive."; return; }
    try {
      const res = await api(`/api/search?q=${encodeURIComponent(q)}&limit=500`);
      const strong = res.items.filter((i) => i.tier !== "maybe");
      count.textContent = strong.length ? `≈ ${plural(strong.length, "photo")} match right now` : "No strong matches yet — try different words.";
      box.innerHTML = strong.slice(0, 12).map((i) => `<img src="${previewUrl(i.id)}" alt="">`).join("");
    } catch { /* ignore while typing */ }
  }, 450);
  $("#c-query", el).oninput = preview;
  syncKind();
  $("#ced", el).onsubmit = async (e) => {
    e.preventDefault();
    const body = { name: $("#c-name", el).value.trim(), emoji, color };
    if (currentKind() === "smart") body.query = $("#c-query", el).value.trim();
    try {
      let res;
      if (isEdit) {
        if ($("#c-desc", el)) body.description = $("#c-desc", el).value.trim() || null;
        res = await api(`/api/collections/${c.id}`, { method: "PATCH", body });
      } else {
        res = await api("/api/collections", { method: "POST", body: { ...body, kind: currentKind(), photo_ids: photoIds } });
      }
      m.close();
      if (onCreated) { onCreated(res); return; }
      toast(isEdit ? "Saved" : `Created ${esc(emoji)} <strong>${esc(res.name)}</strong>`);
      if (isEdit) route(); else go(`#/collection/${res.id}`);
    } catch (err) { fail(err); }
  };
}

async function openAddToCollection(ids) {
  const cols = (await api("/api/collections")).filter((c) => c.kind === "manual");
  const m = openModal(`
    <div class="modal-head"><div><h2>Add ${plural(ids.length, "photo")} to…</h2><p>Pick a collection, or start a new one.</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body">
      ${cols.length > 5 ? '<input class="input" id="pick-filter" placeholder="Filter collections…" style="margin-bottom:10px">' : ""}
      <div class="pick-list"></div>
    </div>
    <div class="modal-foot"><button class="btn primary" id="pick-new">${I.plus} New collection with these</button></div>`);
  const list = $(".pick-list", m.el);
  const draw = (filter = "") => {
    list.innerHTML = "";
    cols.filter((c) => c.name.toLowerCase().includes(filter.toLowerCase())).forEach((c) => {
      const media = c.preview_ids?.length ? `<img src="${previewUrl(c.preview_ids[0])}" alt="">` : `<span class="ph">${esc(c.emoji || "📁")}</span>`;
      const b = h(`<button class="pick">${media}<span class="t"><strong>${esc(c.emoji || "")} ${esc(c.name)}</strong><span>${plural(c.count, "photo")}</span></span>${I.plus}</button>`);
      b.onclick = async () => { m.close(); await addPhotosTo(c, ids); };
      list.append(b);
    });
    if (!cols.length) list.append(h('<p class="muted" style="text-align:center;margin:20px 0">You have no collections yet — create your first one below.</p>'));
  };
  draw();
  $("#pick-filter", m.el)?.addEventListener("input", (e) => draw(e.target.value));
  $("#pick-new", m.el).onclick = () => {
    m.close();
    openCollectionEditor({ photoIds: ids, onCreated: (res) => {
      approveFromSearch(ids);
      clearSelection();
      toast(`Created ${esc(res.emoji || "")} <strong>${esc(res.name)}</strong> with ${plural(res.count, "photo")}`, { action: "View", onAction: () => go(`#/collection/${res.id}`) });
      if (state.view === "collections" || state.view === "home") route();
    } });
  };
}

async function openFolderBrowser({ mode = "add", title, subfolder = "", onPick } = {}) {
  const added = [];
  const pick = mode === "pick";
  const m = openModal(`
    <div class="modal-head"><div><h2>${esc(title || "Choose photo folders")}</h2><p>${pick ? "Browse to where the copies should go. Your originals stay where they are." : "Browse to a folder and add it. You can then choose which of its subfolders to include, at any depth. Add as many folders as you like."}</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body">
      <div class="fb"><div class="fb-roots"></div>
        <div class="fb-main"><div class="crumbs"></div><div class="fb-dirs"></div>
          <div class="fb-here"><span class="here-text"></span><button class="btn primary small" id="fb-add">${pick ? I.copy + " Copy here" : I.plus + " Add this folder"}</button></div>
          ${pick ? `<label class="fb-sub"><input type="checkbox" id="fb-sub-on" ${subfolder ? "checked" : ""}> Put them in a new folder called <input class="input" id="fb-sub" value="${esc(subfolder)}"></label>` : ""}
          <form id="fb-path" style="display:flex;gap:8px;margin-top:10px"><input class="input" placeholder="…or paste a folder path" style="height:38px"><button class="btn small">Go</button></form>
          <div class="added-list"></div>
        </div></div>
    </div>
    <div class="modal-foot"><span class="muted" style="margin-right:auto;font-size:13px">${pick ? "Existing files are never overwritten." : "🔒 Lumen only reads your photos. Nothing leaves this computer."}</span><button class="btn" data-close>${pick ? "Cancel" : "Done"}</button></div>`, { wide: true });
  const el = m.el;
  let cur = null;
  const open = async (path) => {
    try {
      const d = await api(`/api/fs${path ? `?path=${encodeURIComponent(path)}` : ""}`);
      cur = d;
      $(".fb-roots", el).innerHTML = "";
      d.roots.forEach((r) => {
        const b = h(`<button title="${esc(r.path)}">${r.name === "Home" ? "🏠" : r.name === "Pictures" || r.name === "Photos" ? "🖼️" : "💽"} ${esc(r.name)}</button>`);
        b.onclick = () => open(r.path);
        if (r.name === "Apple Photos") b.innerHTML = "🌅 Apple Photos";
        $(".fb-roots", el).append(b);
      });
      const crumbs = $(".crumbs", el);
      crumbs.innerHTML = "";
      const sep = d.path.includes("\\") ? "\\" : "/";
      const segs = d.path.split(/[\\/]/).filter(Boolean);
      let acc = d.path.startsWith("/") ? "" : "";
      const rootBtn = h(`<button>${sep === "/" ? "/" : segs[0]}</button>`);
      rootBtn.onclick = () => open(sep === "/" ? "/" : segs[0] + "\\");
      crumbs.append(rootBtn);
      (sep === "/" ? segs : segs.slice(1)).forEach((s, i, arr) => {
        acc = sep === "/" ? acc + "/" + s : (i === 0 ? segs[0] + "\\" + s : acc + "\\" + s);
        const target = acc;
        const b = h(`<button>${esc(s)}</button>`);
        b.onclick = () => open(target);
        crumbs.append(h('<span class="muted">›</span>'), b);
      });
      const dirs = $(".fb-dirs", el);
      dirs.innerHTML = "";
      if (d.parent) { const up = h("<button>⬆️ ..</button>"); up.onclick = () => open(d.parent); dirs.append(up); }
      d.dirs.forEach((x) => {
        const label = x.library ? `🌅 ${esc(x.name.replace(/\.(photoslibrary|photolibrary|aplibrary)$/i, ""))} <span class="muted">· photo library, originals only</span>` : `📁 ${esc(x.name)}`;
        const b = h(`<button>${label}</button>`);
        b.onclick = () => open(x.path);
        dirs.append(b);
      });
      if (!d.dirs.length) dirs.append(h('<p class="muted" style="padding:10px">No subfolders here.</p>'));
      $(".here-text", el).innerHTML = `<strong>${esc(d.path.split(/[\\/]/).filter(Boolean).pop() || d.path)}</strong> · ${d.images ? plural(d.images, "photo") + " right here" : "no photos directly here"}${d.dirs.length ? `, ${plural(d.dirs.length, "subfolder")}` : ""}`;
    } catch (e) { fail(e); }
  };
  $("#fb-add", el).onclick = async () => {
    if (pick) {
      const sub = $("#fb-sub-on", el).checked ? $("#fb-sub", el).value.trim() : "";
      m.close();
      onPick(cur.path, sub);
      return;
    }
    try {
      let exclude = [];
      if (cur.dirs.length) {
        exclude = await openSubfolderChooser(cur.path);
        if (exclude === null) return;                       // cancelled
      }
      const r = await api("/api/folders", { method: "POST", body: { path: cur.path, exclude } });
      added.push(r.path);
      $(".added-list", el).append(h(`<span class="chip active">✓ ${esc(r.path.split(/[\\/]/).filter(Boolean).pop() || r.path)}</span>`));
      toast("Folder added — Lumen is scanning it now ✨");
      refreshStatus();
    } catch (e) { fail(e); }
  };
  $("#fb-path", el).onsubmit = (e) => { e.preventDefault(); const v = $("input", e.target).value.trim(); if (v) open(v); };
  const origClose = m.close;
  m.close = () => { origClose(); if (added.length && ["home", "sources"].includes(state.view)) route(); };
  $$("[data-close]", el).forEach((b) => (b.onclick = () => m.close()));
  const pics = (await api("/api/fs")).roots.find((r) => r.name === (pick ? "Desktop" : "Pictures"));
  open(pics?.path);
}

// ------------------------------------------------------------------ choosing subfolders
// A tree of a folder's subfolders with tick boxes, opened level by level. Everything is ticked to
// start with; what you untick (and everything inside it) is left out. Returns the unticked paths.
function openSubfolderChooser(root, { excluded = [], title, action = "Add folder" } = {}) {
  return new Promise((resolve) => {
    const sepOf = (p) => (p.includes("\\") ? "\\" : "/");
    const norm = (p) => p.replace(/[\\/]+$/, "");
    const inside = (child, parent) => { const c = norm(child), q = norm(parent); return c === q || c.startsWith(q + sepOf(q)); };
    let ex = excluded.map(norm);
    const kids = new Map();               // path -> [{name, path, images, subdirs}]
    const open = new Set();
    const name = norm(root).split(/[\\/]/).pop() || root;
    const m = openModal(`
      <div class="modal-head"><div><h2>${esc(title || `Which folders in “${name}”?`)}</h2><p>Lumen looks for photos in every folder you tick, all the way down. Untick a folder to leave it and everything inside it out. Click ▸ to look inside.</p></div>
        <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
      <div class="modal-body"><div class="sf-tools"><button class="link" data-sf="all">Tick all</button> · <button class="link" data-sf="none">Untick all</button> · <button class="link" data-sf="expand">Open all levels</button><span class="muted sf-summary"></span></div>
        <div class="sf-tree" role="tree"></div></div>
      <div class="modal-foot"><button class="btn" data-close>Cancel</button><button class="btn primary" data-sf="save">${esc(action)}</button></div>`, { wide: true });
    const tree = $(".sf-tree", m.el);
    let done = false;
    const finish = (v) => { if (!done) { done = true; resolve(v); } };
    const origClose = m.close;
    m.close = () => { origClose(); finish(null); };
    $$("[data-close]", m.el).forEach((b) => (b.onclick = () => m.close()));

    const load = async (path) => {
      if (!kids.has(path)) kids.set(path, (await api(`/api/fs/children?path=${encodeURIComponent(path)}`)).dirs);
      return kids.get(path);
    };
    const covered = (p) => ex.some((e) => inside(p, e));
    const mixed = (p) => !covered(p) && ex.some((e) => inside(e, p) && norm(e) !== norm(p));
    // Tick a folder that sits inside an unticked one: untick its siblings on the way down instead.
    const include = (p) => {
      const anc = ex.find((e) => inside(p, e));
      if (!anc) { ex = ex.filter((e) => !inside(e, p)); return; }
      ex = ex.filter((e) => e !== anc);
      let at = anc;
      while (norm(at) !== norm(p)) {
        const list = kids.get(at) || [];
        const next = list.find((k) => inside(p, k.path));
        if (!next) break;
        list.forEach((k) => { if (k !== next) ex.push(norm(k.path)); });
        at = next.path;
      }
      ex = ex.filter((e) => !inside(e, p));
    };
    const exclude = (p) => { ex = ex.filter((e) => !inside(e, p)); ex.push(norm(p)); };

    const row = (d, depth) => {
      const on = !covered(d.path), part = mixed(d.path);
      const isOpen = open.has(d.path);
      return `<div class="sf-row" style="padding-left:${depth * 22}px" role="treeitem" aria-expanded="${d.subdirs ? isOpen : ""}">
        ${d.subdirs ? `<button class="sf-twist" data-open="${esc(d.path)}" aria-label="${isOpen ? "Close" : "Open"} ${esc(d.name)}">${isOpen ? "▾" : "▸"}</button>` : '<span class="sf-twist"></span>'}
        <label><input type="checkbox" data-tick="${esc(d.path)}" ${on ? "checked" : ""} ${part ? 'data-mixed="1"' : ""}> 📁 ${esc(d.name)}</label>
        <span class="muted sf-n">${d.images ? plural(d.images, "photo") : ""}</span></div>`;
    };
    const draw = () => {
      const parts = [];
      const walk = (path, depth) => {
        for (const d of kids.get(path) || []) {
          parts.push(row(d, depth));
          if (open.has(d.path)) walk(d.path, depth + 1);
        }
      };
      walk(root, 0);
      tree.innerHTML = parts.join("") || '<p class="muted">No subfolders here: Lumen will look at the photos in this folder.</p>';
      $$("[data-mixed]", tree).forEach((c) => (c.indeterminate = true));
      $(".sf-summary", m.el).textContent = ex.length ? ` · ${plural(ex.length, "folder")} left out` : " · everything included";
    };
    tree.onclick = async (e) => {
      const o = e.target.closest("[data-open]")?.dataset.open;
      if (o) {
        if (open.has(o)) open.delete(o);
        else { try { await load(o); open.add(o); } catch (err) { fail(err); } }
        draw();
      }
    };
    tree.onchange = (e) => {
      const t = e.target.closest("[data-tick]")?.dataset.tick;
      if (!t) return;
      if (covered(t)) include(t); else exclude(t);
      draw();
    };
    m.el.addEventListener("click", async (e) => {
      const a = e.target.closest("[data-sf]")?.dataset.sf;
      if (a === "all") { ex = []; draw(); }
      if (a === "none") { ex = (kids.get(root) || []).map((k) => norm(k.path)); draw(); }
      if (a === "expand") {
        // Open every level (up to 400 folders, so a whole drive doesn't take forever).
        let queue = [root], n = 0;
        while (queue.length && n < 400) {
          const p = queue.shift();
          const list = await load(p).catch(() => []);
          for (const k of list) if (k.subdirs) { open.add(k.path); queue.push(k.path); n++; }
        }
        draw();
      }
      if (a === "save") { origClose(); finish(ex); }
    });
    load(root).then(draw).catch((e) => { fail(e); m.close(); });
  });
}

// ------------------------------------------------------------------ lightbox
const lb = { items: [], idx: 0, extra: null };

// "Face soft · eyes closed or looking down" under a face, when something is off (facecheck.py).
function faceCheckLine(p) {
  const bad = [];
  if (p.focus && p.focus !== "sharp") bad.push(`<span class="fc-warn">${p.focus === "soft" ? "⚠ face soft" : "face slightly soft"}</span>`);
  if (p.eyes && p.eyes !== "eyes open") bad.push(`<span class="fc-warn">⚠ ${esc(p.eyes)}</span>`);
  if (!bad.length && (p.focus || p.eyes)) bad.push(`<span class="fc-ok">${[p.focus === "sharp" ? "in focus" : "", p.eyes === "eyes open" ? "eyes open" : ""].filter(Boolean).join(" · ")}</span>`);
  return bad.length ? `<small class="fc">${bad.join(" · ")}</small>` : "";
}

// Bars for a result's component scores (z against your library: 0 typical, 2+ stands out).
function partBars(parts) {
  const names = { subject: "Subject", feeling: "Feeling", still: "Stillness", dynamic: "Dynamic" };
  const fams = { motion: "Movement", framing: "Framing", mood: "Atmosphere", comp: "Composition", style: "Style" };
  const label = (k) => names[k] || `${fams[k.split(":")[0]] || ""}: ${k.split(":")[1].replace(/_/g, " ")}`;
  // motion:still / motion:dynamic repeat the general stillness / dynamic bars
  const shown = Object.entries(parts).filter(([k]) => !(k === "motion:still" && "still" in parts) && !(k === "motion:dynamic" && "dynamic" in parts));
  return `<div class="part-bars">${shown.map(([k, v]) => {
    const w = Math.max(0, Math.min(100, (v + 1) / 4 * 100));
    return `<div class="part"><span>${esc(label(k))}</span><i><b style="width:${w}%" class="${v >= 2 ? "hi" : v >= 1 ? "mid" : ""}"></b></i><span class="muted">${v >= 2 ? "strong" : v >= 1 ? "some" : "weak"}</span></div>`;
  }).join("")}</div>`;
}

// The critique panel in the viewer: status pills, advice, and a preview of a suggested crop or
// straightening drawn over the photo.
async function loadCritique(det, it) {
  const body = $(".crit-body", det);
  let r;
  try { r = await api(`/api/photos/${it.id}/critique`); } catch (e) { body.textContent = e.message; return; }
  const icon = { good: "✓", check: "•", fix: "⚠" };
  const label = { exposure: "Exposure", alignment: "Alignment", sharpness: "Sharpness", edges: "Edges" };
  body.classList.toggle("muted", false);
  const bad = r.checks.filter((c) => c.status !== "good");
  body.innerHTML = `<div class="crit-pills">${r.checks.map((c) => `<span class="crit-pill ${c.status}">${icon[c.status]} ${label[c.check]}</span>`).join("")}</div>
    ${bad.map((c, k) => `<div class="crit-card ${c.status}"><strong>${label[c.check]}</strong> ${esc(c.text)}${c.advice ? `<br><span class="muted">${esc(c.advice)}</span>` : ""}
      ${c.edit ? `<br><button class="link" data-preview="${k}">Preview on the photo</button>` : ""}</div>`).join("") || '<p class="muted" style="margin:6px 0 0">Nothing to fix.</p>'}`;
  $$("[data-preview]", body).forEach((b) => (b.onclick = () => previewEdit(bad[Number(b.dataset.preview)].edit, b)));
}

function previewEdit(edit, button) {
  const stage = $("#lightbox .lb-stage");
  const img = stage && $("img", stage);
  if (!img) return;
  const on = !stage.classList.contains("previewing");
  stage.classList.toggle("previewing", on);
  $$(".crop-guide", stage).forEach((g) => g.parentNode.removeChild(g));
  img.style.transform = "";
  if (on && edit.straighten) img.style.transform = `rotate(${edit.straighten}deg) scale(${1 + Math.abs(edit.straighten) / 30})`;
  if (on && edit.crop) {
    const [x, y, w, hh] = edit.crop, r = img.getBoundingClientRect(), st = stage.getBoundingClientRect();
    stage.append(h(`<div class="crop-guide" style="left:${r.left - st.left + x * r.width}px;top:${r.top - st.top + y * r.height}px;width:${w * r.width}px;height:${hh * r.height}px"></div>`));
  }
  button.textContent = on ? "Hide the preview" : "Preview on the photo";
}

function openLightbox(items, idx) {
  lb.items = items;
  lb.idx = idx;
  $("#lightbox").hidden = false;
  document.body.style.overflow = "hidden";
  drawLightbox();
}
function closeLightbox() {
  $("#lightbox").hidden = true;
  $("#lightbox").innerHTML = "";  // stops any playing video
  document.body.style.overflow = "";
}
async function drawLightbox() {
  const it = lb.items[lb.idx];
  if (!it) return closeLightbox();
  const box = $("#lightbox");
  box.innerHTML = `
    <div class="lb-stage">
      ${it.kind === "video"
        ? `<video class="lb-video" src="/api/photos/${it.id}/original#t=${it.t || 0}" controls autoplay playsinline poster="${previewUrl(it.id)}"></video>`
        : `<img class="lb-low" src="${previewUrl(it.id)}" alt="">`}
      <button class="icon-btn lb-close" aria-label="Close (Esc)">${I.close}</button>
      ${lb.idx > 0 ? `<button class="lb-nav prev" aria-label="Previous">${I.left}</button>` : ""}
      ${lb.idx < lb.items.length - 1 ? `<button class="lb-nav next" aria-label="Next">${I.right}</button>` : ""}
    </div>
    <aside class="lb-side"><h3>${esc(it.name)}</h3><div class="lb-details muted">Loading…</div></aside>`;
  $(".lb-close", box).onclick = closeLightbox;
  $(".prev", box)?.addEventListener("click", () => step(-1));
  $(".next", box)?.addEventListener("click", () => step(1));
  $(".lb-stage", box).onclick = (e) => { if (e.target.classList.contains("lb-stage")) closeLightbox(); };
  const vid = $(".lb-video", box);
  if (vid) vid.onerror = () => vid.replaceWith(h(`<div class="lb-novideo"><img src="${previewUrl(it.id)}" alt=""><p>Your browser can't play this video format.</p><button class="btn primary small">Open in your video player</button></div>`));
  $(".lb-stage", box).addEventListener("click", (e) => { if (e.target.closest(".lb-novideo button")) api(`/api/photos/${it.id}/open`, { method: "POST" }).catch(fail); });
  const full = new Image();
  full.alt = it.name;
  full.onload = () => { const low = $(".lb-low", box); if (low && lb.items[lb.idx] === it) low.replaceWith(full); };
  if (!vid) full.src = `/api/photos/${it.id}/original`;

  const [d, sim] = await Promise.all([api(`/api/photos/${it.id}`), api(`/api/photos/${it.id}/similar?limit=9`).catch(() => [])]);
  if (lb.items[lb.idx] !== it) return;
  const side = $(".lb-side", box);
  const sel = isSelected(it.id);
  side.innerHTML = `
    <h3>${esc(d.name)}</h3>
    <div class="lb-actions">
      <button class="btn primary small" data-a="add">${I.collection} Add to collection</button>
      <button class="btn small ${it.fav ? "fav-on" : ""}" data-a="fav">${I.heart} ${it.fav ? "Favourite" : "Favourite"}</button>
      <button class="btn small" data-a="select">${sel ? "✓ Selected" : "Select"}</button>
      <button class="btn small" data-a="similar">${I.similar} Find similar</button>
      <button class="btn small" data-a="vibe" title="Photos that feel the same: emotion, movement, light, framing">〰 More with this vibe</button>
      <button class="btn small" data-a="counterpoint" title="The same kind of subject with the opposite feeling, for a diptych">◐ Counterpoint</button>
      <button class="btn small" data-a="reveal">${I.folder} Show in folder</button>
      <a class="btn small" href="/api/photos/${it.id}/download">${I.download} Download</a>
    </div>
    <div class="stars" role="radiogroup" aria-label="Rating">${[1, 2, 3, 4, 5].map((n) => `<button data-star="${n}" class="${(d.rating || 0) >= n ? "on" : ""}" aria-label="${n} star${n > 1 ? "s" : ""}">★</button>`).join("")}</div>
    <div class="lb-tags">${d.tags.map((t) => `<span class="chip"><a href="#/search?q=%23${encodeURIComponent(t)}">#${esc(t)}</a><button data-untag="${esc(t)}" aria-label="Remove tag">✕</button></span>`).join("")}<button class="chip" data-a="tag">${I.tag} Add tag</button></div>
    <dl>
      ${d.taken_at ? `<dt>📅</dt><dd>${new Date(d.taken_at * 1000).toLocaleString(undefined, { dateStyle: "full", timeStyle: "short" })}${d.date_source === "file" ? '<br><span class="muted">File date: this photo has no camera date, so it may be when it was saved or copied.</span>' : d.date_source === "filename" ? '<br><span class="muted">From the file name</span>' : ""}</dd>` : ""}
      ${d.camera ? `<dt>📷</dt><dd>${esc(d.camera)}</dd>` : ""}
      <dt>📁</dt><dd>${esc(d.folder)}</dd>
      ${d.lat != null ? `<dt>📍</dt><dd><a href="#/map?photo=${d.id}">${esc(d.place || `${d.lat.toFixed(4)}, ${d.lon.toFixed(4)}`)} · View on map</a></dd>` : ""}
      ${d.kind === "video" ? `<dt>🎬</dt><dd>Video · ${fmtClock(d.duration)}${it.t != null ? ` · best moment at ${fmtClock(it.t)}` : ""}</dd>` : ""}
      ${d.settings || d.lens ? `<dt>📷</dt><dd>${[d.settings, d.lens].filter(Boolean).map(esc).join(" · ")}</dd>` : ""}
      ${d.size ? `<dt>💾</dt><dd>${d.size >= 1048576 ? (d.size / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(d.size / 1024)) + " KB"}</dd>` : ""}
      ${d.quality != null ? `<dt>⭐</dt><dd>${d.quality >= 90 ? "One of your best shots · " : d.quality >= 70 ? "Looks great · " : ""}<span class="muted">Quality ${d.quality}/100</span></dd>` : ""}
      ${it.tier ? `<dt>🎯</dt><dd>${{ best: "Spot-on match", good: "Strong match", maybe: "Possible match" }[it.tier]}${it.reasons?.length ? `<div class="reasons">${it.reasons.map((r) => `<span class="chip small">${esc(r)}</span>`).join("")}</div>` : ""}</dd>` : ""}
    </dl>
    ${it.kind !== "video" ? `<details class="critique"><summary><h4 style="display:inline">Critique & edit suggestions</h4> ${helpQ("04-studio-and-critique#critique")}</summary><div class="crit-body muted">Looking…</div></details>` : ""}
    ${d.echoes ? `<div class="lb-echoes"><h4>Echoes across time (${d.echoes}) ${helpQ("04-studio-and-critique#echoes")}</h4><p class="muted" style="margin:0 0 6px">The same spot, photographed again on another day. Click one to compare.</p><div class="echo-thumbs" data-echoes="${it.id}"></div></div>` : ""}
    ${it.parts ? `<div><h4>Why it matched ${helpQ("02-emotion-movement-search#tiers")}</h4>${partBars(it.parts)}</div>` : ""}
    ${d.style?.length ? `<div data-style-box><h4>Style</h4><div class="spectrum">${d.style.map((x) => `<span style="flex:${x.percent}" title="${esc(x.name)} ${x.percent}%"></span>`).join("")}</div><p class="muted spectrum-legend">${styleLegend(d.style)}</p>${d.lineage?.length ? `<div class="chips">${d.lineage.map((x) => `<span class="chip small" title="Visual tradition">◐ ${esc(x.name)}</span>`).join("")}</div>` : ""}</div>` : ""}
    ${d.lumen_tags?.length ? `<div><h4>Lumen sees <span class="muted" style="font-weight:400">(automatic, kept apart from your tags)</span></h4><div class="chips">${d.lumen_tags.map((t) => `<span class="chip small lumen-tag">${esc(t)}</span>`).join("")}</div></div>` : ""}
    ${d.deep ? `<div><h4>✨ A closer description</h4><p class="lb-caption">${esc(d.deep.text)}</p></div>` : ""}
    ${d.alt ? `<div><h4>Alt text <button class="link" data-copy-alt title="Copy for a post or a website">Copy</button></h4><p class="lb-caption muted" data-alt-text>${esc(d.alt)}</p></div>` : ""}
    ${d.seen ? `<div class="seen-box" data-seen-box></div>` : ""}
    ${d.text ? `<div><h4>Text in this photo <button class="link" data-a="copytext">Copy</button></h4><pre class="lb-text">${esc(d.text)}</pre></div>` : ""}
    ${d.people.length ? `<div><h4>People${d.people.some((p) => p.kind === "pet") ? " & pets" : ""}</h4><div class="lb-people">${d.people.map((p) => `<a class="lb-person" href="${p.id ? `#/person/${p.id}` : "#/people"}"><span class="lb-face"><img src="${faceUrl(p.face_id)}" alt="">${p.expression_emoji ? `<i title="${esc(p.expression === "happiness" ? "smiling" : p.expression)}">${p.expression_emoji}</i>` : ""}</span><span>${p.kind === "pet" ? (p.species === "dog" ? "🐶 " : "🐱 ") : ""}${p.id ? esc(p.name || "Add a name") : "Not grouped yet"}${faceCheckLine(p)}</span></a>`).join("")}</div></div>` : ""}
    ${d.collections.length ? `<div><h4>In collections</h4><div class="chips">${d.collections.map((c) => `<a class="chip" href="#/collection/${c.id}">${esc(c.emoji || "📁")} ${esc(c.name)}</a>`).join("")}</div></div>` : ""}
    ${sim.length ? `<div><h4>Looks similar</h4><div class="lb-similar">${sim.map((s, i) => `<img src="${previewUrl(s.id)}" data-i="${i}" alt="${esc(s.name)}">`).join("")}</div></div>` : ""}
    <div class="muted" style="font-size:12px;margin-top:auto">← → to browse · Esc to close</div>`;
  const seenBox = $("[data-seen-box]", side);
  if (seenBox) drawSeen(seenBox, it.id, d.seen, false);
  side.onclick = async (e) => {
    const unstyle = e.target.closest("[data-unstyle]")?.dataset.unstyle;
    if (unstyle) {
      const r = await api(`/api/photos/${it.id}/seen`, { method: "POST", body: { tag: `style:${unstyle}`, verdict: -1 } }).catch(fail);
      if (r) {
        d.style = r.style;
        const box = $("[data-style-box]", side);
        $(".spectrum", box).innerHTML = r.style.map((x) => `<span style="flex:${x.percent}" title="${esc(x.name)} ${x.percent}%"></span>`).join("");
        $(".spectrum-legend", box).innerHTML = styleLegend(r.style);
        toast("Noted: not that style. Lumen won't show it for this photo.", { action: "Undo", onAction: async () => {
          const u = await api(`/api/photos/${it.id}/seen`, { method: "POST", body: { tag: `style:${unstyle}`, verdict: 0 } }).catch(fail);
          if (u) { $(".spectrum", box).innerHTML = u.style.map((x) => `<span style="flex:${x.percent}"></span>`).join(""); $(".spectrum-legend", box).innerHTML = styleLegend(u.style); }
        } });
      }
      return;
    }
    const a = e.target.closest("[data-a]")?.dataset.a;
    const simImg = e.target.closest(".lb-similar img");
    if (simImg) { openLightbox(sim, Number(simImg.dataset.i)); return; }
    if (a === "add") openAddToCollection([it.id]);
    const star = e.target.closest("[data-star]")?.dataset.star;
    if (star) {
      const n = Number(star) === d.rating ? 0 : Number(star);  // clicking the current rating clears it
      if (await setMarks([it], { rating: n })) { d.rating = n; $$(".stars button", side).forEach((b) => b.classList.toggle("on", Number(b.dataset.star) <= n)); }
    }
    const untag = e.target.closest("[data-untag]")?.dataset.untag;
    if (untag && await setMarks([it], { remove_tags: [untag] })) e.target.closest(".chip").remove();
    if (a === "tag") openTagger([it]);
    if (a === "fav") { if (await toggleFavourite([it], !it.fav)) { const b = e.target.closest("button"); b.classList.toggle("fav-on", it.fav); } }
    if (a === "copytext") navigator.clipboard?.writeText(d.text).then(() => toast("Text copied"));
    if (a === "similar") go(`#/similar/${it.id}`);
    if (a === "vibe") go(`#/vibe/${it.id}`);
    if (a === "counterpoint") go(`#/counterpoint/${it.id}`);
    if (a === "reveal") api(`/api/photos/${it.id}/reveal`, { method: "POST" }).then(() => toast("Opened in your file manager")).catch(fail);
    if (a === "select") { setSelected(it, !isSelected(it.id)); renderTray(); e.target.closest("button").textContent = isSelected(it.id) ? "✓ Selected" : "Select"; }
  };
}
function step(d) {
  const n = lb.idx + d;
  if (n >= 0 && n < lb.items.length) { lb.idx = n; drawLightbox(); }
}

// ------------------------------------------------------------------ sources
async function renderSources(view) {
  const [folders, settings] = await Promise.all([api("/api/folders"), api("/api/settings")]);
  view.append(h(`<div class="page-head fade-in"><div><h1>Sources</h1><p>The folders Lumen looks after, and how it's getting on.</p></div>
    <div class="row-actions"><button class="btn" id="rescan">${I.refresh} Check for new photos</button><button class="btn primary" id="add-folder">${I.folder} Add folders</button></div></div>`));
  const grid = h('<div class="two-col"></div>');
  const left = h(`<div class="panel fade-in"><h2>Photo folders</h2><p class="muted" style="margin:0">Every subfolder is included unless you untick it under <strong>Subfolders…</strong>. Removing a folder only forgets it — your files are never touched.</p><div class="folder-list"></div></div>`);
  const list = $(".folder-list", left);
  if (!folders.length) list.append(emptyState("🗂️", "No folders yet", "Add the folders where your photos live.", ""));
  for (const f of folders) {
    const pct = f.photos ? (100 * f.ready) / f.photos : 0;
    const row = h(`<div class="folder"><div class="ficon">${f.exists ? "📁" : "⚠️"}</div>
      <div class="meta"><strong>${esc(f.name)}</strong><div class="path" title="${esc(f.path)}">&lrm;${esc(f.path)}</div>
        ${f.blocked ? `<div class="blocked">🔒 ${esc(f.blocked)}</div>` : ""}
        <div class="muted" style="font-size:13px">${f.exists ? "" : "Not reachable right now (unplugged drive?) · "}${plural(f.photos, "photo")}${f.pending ? ` · ${fmt(f.pending)} to go` : ""}${f.errors ? ` · ${fmt(f.errors)} couldn't be read` : ""}${f.excluded?.length ? ` · ${plural(f.excluded.length, "subfolder")} left out` : ""}</div>
        ${f.pending ? `<div class="bar"><i style="width:${pct}%"></i></div>` : ""}</div>
      ${f.exists ? `<button class="btn small" data-subfolders title="Choose which subfolders to include">Subfolders…</button>` : ""}
      <button class="icon-btn" data-remove title="Remove folder" aria-label="Remove folder">${I.trash}</button></div>`);
    const sub = $("[data-subfolders]", row);
    if (sub) sub.onclick = async () => {
      const exclude = await openSubfolderChooser(f.path, { excluded: f.excluded || [], action: "Save" });
      if (exclude === null) return;
      const r = await api(`/api/folders/${f.id}/exclude`, { method: "PUT", body: { exclude } }).catch(fail);
      if (!r) return;
      toast(r.removed_photos ? `Saved. ${plural(r.removed_photos, "photo")} from the left-out folders forgotten (the files are untouched). Looking for new ones…` : "Saved. Lumen is looking for photos in the folders you ticked ✨", { ms: 6000 });
      route();
    };
    $("[data-remove]", row).onclick = async () => {
      if (!(await confirmDialog(`Stop watching “${f.name}”?`, `Lumen will forget its ${plural(f.photos, "photo")} and remove them from your collections. The files on disk are not touched.`, "Remove folder", true))) return;
      await api(`/api/folders/${f.id}`, { method: "DELETE" }).catch(fail);
      toast(`Removed “${esc(f.name)}”`);
      route();
    };
    list.append(row);
  }
  const right = h(`<div><div class="panel fade-in" id="index-panel"></div>
    <div class="panel fade-in"><h2>Understanding model</h2><p class="muted" style="margin:0">Runs entirely on this computer. Switching downloads the new model first, then re-reads every photo (previews are reused, so it's quicker than the first time).</p>
      <form id="model-form">${settings.models.map((x) => `<label class="model-opt"><input type="radio" name="model" value="${x.key}" ${x.key === settings.model ? "checked" : ""}><span><strong>${esc(x.label)}</strong><br><span class="muted">${esc(x.description)}</span></span></label>`).join("")}</form>
      <p class="muted" style="font-size:13px;margin:14px 0 0">🔒 Library and previews are stored in <code>${esc(settings.data_dir)}</code></p></div></div>`);
  $$("input[name=model]", right).forEach((r) => (r.onchange = async () => {
    const ok = await confirmDialog("Switch model?", "Lumen will re-index all photos with the new model. Search keeps working with the photos already done.", "Switch");
    if (!ok) { $(`input[value="${settings.model}"]`, right).checked = true; return; }
    await api("/api/settings", { method: "PUT", body: { model: r.value } }).catch(fail);
    toast("Downloading the new model. Your current one keeps working until it's ready, then Lumen re-reads your photos.", { ms: 9000 });
    route();
  }));
  grid.append(left, right);
  view.append(grid);
  view.append(await settingsPanels(settings));
  $("#add-folder").onclick = () => openFolderBrowser();
  $("#rescan").onclick = async () => { await api("/api/scan", { method: "POST" }); toast("Looking for new and changed photos…"); refreshStatus(); };
  drawIndexPanel();
}

function tasteLine(t) {
  if (!t) return "";
  const from = `${fmt(t.liked)} photos you like${t.disliked ? ` and ${fmt(t.disliked)} you don't` : ""} (favourites, 4–5 stars, collections, 👍/👎)`;
  if (t.method === "none") return `Lumen learns what you like from favourites, 4–5 stars, collections and 👍/👎. It needs ${t.needed} liked photos to start; you have ${fmt(t.liked)}.`;
  if (t.method === "trained") return `A model trained on ${from}. On examples it hadn't seen it ranked a liked photo above another ${Math.round(t.trained_auc * 100)}% of the time (the simple average managed ${Math.round(t.simple_auc * 100)}%). It shapes Best shots and nudges every search.`;
  return `Learned from ${from}, as an average of what you like.${t.trained_auc != null ? ` A trained model was tried and wasn't better (${Math.round(t.trained_auc * 100)}% vs ${Math.round(t.simple_auc * 100)}%), so it isn't used.` : ` A trained model is tried from ${t.needed_for_training} liked photos.`}`;
}

async function settingsPanels(settings) {
  const wrap = h('<div class="settings-grid"></div>');
  // Phone access
  const lanPanel = h('<div class="panel fade-in"></div>');
  const drawLan = (st, pin) => {
    lanPanel.innerHTML = `<h2>📱 Phone access</h2>
      <p class="muted" style="margin:0 0 12px">Browse and search your library from phones and tablets on the same Wi-Fi. They need a PIN, and can't delete photos or change settings.</p>
      <label class="switch"><input type="checkbox" ${st.enabled ? "checked" : ""}> <span>${st.enabled ? "On" : "Off"}</span></label>
      ${st.enabled ? `<div class="lan-box">${st.qr ? `<div class="qr">${st.qr}</div>` : ""}<div>
        <p style="margin:0">On your phone, open<br><strong class="lan-url">${esc(st.url)}</strong><br><span class="muted">or scan the code with the camera.</span></p>
        ${pin ? `<p class="pin-once">PIN: <strong>${esc(pin)}</strong><br><span class="muted">Shown once. Note it down.</span></p>` : ""}
        <button class="btn small" data-a="newpin">New PIN</button></div></div>` : ""}`;
    $("input", lanPanel).onchange = async (e) => {
      try { const r = await api("/api/lan", { method: "POST", body: { enabled: e.target.checked } }); drawLan(r, r.pin); } catch (err) { fail(err); }
    };
    $("[data-a=newpin]", lanPanel)?.addEventListener("click", async () => {
      if (!(await confirmDialog("Make a new PIN?", "Every phone that's signed in will need the new PIN.", "New PIN"))) return;
      const r = await api("/api/lan", { method: "POST", body: { new_pin: true } }).catch(fail);
      if (r) drawLan(r, r.pin);
    });
  };
  drawLan(await api("/api/lan").catch(() => ({ enabled: false })));
  // Speed & integrations
  const sys = h(`<div class="panel fade-in"><h2>⚙️ This computer</h2>
    <div class="setting"><div><strong>Hardware</strong><p class="muted">Using: ${esc(settings.device)}${settings.accelerators.length ? `<br>Available: ${settings.accelerators.map(esc).join(", ")}` : "<br>No GPU acceleration available. See the README for how to enable it."}</p></div>
      <label class="switch"><input type="checkbox" data-s="device" ${settings.device_setting !== "cpu" ? "checked" : ""}> <span>Use GPU when available</span></label></div>
    <div class="setting"><div><strong>Start Lumen with my computer</strong><p class="muted">It keeps your library up to date in the background.</p></div>
      <label class="switch"><input type="checkbox" data-s="autostart" ${settings.autostart ? "checked" : ""}> <span></span></label></div>
    <div class="setting"><div><strong>Write ratings & tags to XMP sidecars</strong><p class="muted">Lightroom, Bridge, Capture One and digiKam will see your stars, favourites and tags. Lumen writes small <code>.xmp</code> files next to your photos and never touches the photos themselves.</p></div>
      <label class="switch"><input type="checkbox" data-s="write_xmp" ${settings.write_xmp ? "checked" : ""}> <span></span></label></div>
    <div class="setting"><div><strong>Also write automatic tags as keywords</strong><p class="muted">The tags under <em>What Lumen sees</em> (beach, sunset, dog…) go into the sidecars as keywords, grouped under <em>Lumen</em> so you can tell them from your own. Needs the setting above. Lightroom reads sidecars for RAW files.</p></div>
      <label class="switch"><input type="checkbox" data-s="write_auto_keywords" ${settings.write_auto_keywords ? "checked" : ""}> <span></span></label></div>
    <div class="setting"><div><strong>🎯 Your taste</strong><p class="muted">${tasteLine(settings.taste)}</p></div></div>
    <div class="setting" id="calib"><div><strong>🎚️ Your feelings ${helpQ("06-faq#taste")}</strong><p class="muted calib-line">Loading…</p></div>
      <button class="btn small" data-a="calib-reset">Reset taste calibration</button></div>
    <p class="muted" style="font-size:13px;margin:10px 0 0">👀 Folder watching: ${esc(state.status?.watching || "—")}${state.status?.version ? ` · Lumen ${esc(state.status.version)}` : ""}</p></div>`);
  const drawCalib = (rows) => {
    const used = rows.filter((r) => r.approved);
    $(".calib-line", sys).textContent = used.length
      ? `Adjusted to the results you approved: ${used.map((r) => `${r.feeling} ${r.drift}% (${r.approved} 👍${r.rejected ? `, ${r.rejected} 👎` : ""})`).join(" · ")}. At most 20% of a feeling comes from you; the rest is what thousands of labelled photos show.`
      : "When you 👍, favourite, rate 4–5 stars or collect results of a search that names a feeling (melancholy, joy…), Lumen nudges that feeling toward what you approved, up to 20%.";
    $("[data-a=calib-reset]", sys).hidden = !used.length;
  };
  api("/api/calibration").then(drawCalib).catch(() => {});
  $("[data-a=calib-reset]", sys).onclick = async () => {
    if (!(await confirmDialog("Reset taste calibration?", "Feelings go back to what Lumen learned from labelled photos. Your 👍/👎, favourites and ratings stay, and still shape best shots.", "Reset"))) return;
    drawCalib(await api("/api/calibration/reset", { method: "POST" }).catch((e) => { fail(e); return []; }));
    toast("Feelings are back to their defaults");
  };
  $$("input[data-s]", sys).forEach((inp) => (inp.onchange = async () => {
    const key = inp.dataset.s;
    const body = key === "device" ? { device: inp.checked ? "auto" : "cpu" } : { [key]: inp.checked };
    try { await api("/api/settings", { method: "PUT", body }); toast("Saved"); } catch (e) { fail(e); inp.checked = !inp.checked; }
  }));
  // Closer look (vision-language re-ranking of the top results)
  const deep = h('<div class="panel fade-in"></div>');
  const drawDeep = async () => {
    const st = await api("/api/rerank").catch(() => ({ enabled: false, url: "", model: "", top: 12, detail: "" }));
    deep.innerHTML = `<h2>✨ Closer look</h2>
      <p class="muted" style="margin:0 0 12px">Optional. A vision-language model running on this computer (for example Qwen2.5-VL in <a href="https://ollama.com" target="_blank" rel="noopener">Ollama</a>) looks at the top results of a search one by one when you press <strong>Look closer</strong>, and re-orders them. Slower (seconds per photo), but it reads the whole scene: who is doing what, where, in what light. Indexing is not affected.</p>
      <label class="switch"><input type="checkbox" data-d="rerank" ${st.enabled ? "checked" : ""}> <span>${st.enabled ? "On" : "Off"}</span></label>
      ${st.enabled ? `<p style="margin:12px 0 8px">${st.available ? "✅ Ready" : "⚠️ " + esc(st.detail)}</p>` : `<p class="muted" style="margin:12px 0 8px">The model and server below are also used by Deep understanding.</p>`}
      ${`<div class="setting"><div><strong>Model</strong><p class="muted">With Ollama: <code>ollama pull ${esc(st.model)}</code></p></div><input class="input" data-d="rerank_model" value="${esc(st.model)}" style="width:190px"></div>
      <div class="setting"><div><strong>Model server</strong><p class="muted">Any OpenAI-compatible address (Ollama, LM Studio, llama.cpp).</p></div><input class="input" data-d="rerank_url" value="${esc(st.url)}" style="width:250px"></div>
      <div class="setting"><div><strong>Photos to look at</strong><p class="muted">More is slower. Each one is rated once per search and remembered.</p></div><input class="input" type="number" min="1" max="40" data-d="rerank_top" value="${st.top}" style="width:80px"></div>`}`;
    $$("[data-d]", deep).forEach((inp) => (inp.onchange = async () => {
      const k = inp.dataset.d;
      const v = k === "rerank" ? inp.checked : k === "rerank_top" ? Math.max(1, Math.min(40, parseInt(inp.value, 10) || 12)) : inp.value.trim();
      try { await api("/api/settings", { method: "PUT", body: { [k]: v } }); } catch (e) { fail(e); }
      drawDeep();
    }));
  };
  await drawDeep();
  // Deep understanding (descriptions of chosen photos)
  const und = h('<div class="panel fade-in"></div>');
  const folders = await api("/api/folders").catch(() => []);
  const drawUnd = async () => {
    const st = await api("/api/deep").catch(() => null);
    if (!st) return;
    und.innerHTML = `<h2>✨ Deep understanding</h2>
      <p class="muted" style="margin:0 0 12px">The same vision-language model can describe photos you choose, once each: who is in them, what they are doing together, expressions and emotions, colours and light, the mood. Searches like <em>two people laughing together</em> or <em>a tender moment</em> then find them. Slow, so it only runs on what you pick: a folder here, or <strong>Describe</strong> on a collection or a selection.</p>
      <p style="margin:0 0 10px"><strong>${fmt(st.described)}</strong> described${st.queued ? ` · <strong>${fmt(st.queued)}</strong> waiting${st.eta_seconds ? ` · ${fmtDuration(st.eta_seconds)} left` : ""}${st.seconds_per_photo ? ` (${st.seconds_per_photo} s per photo)` : ""}` : ""}${st.state === "paused" ? " · paused" : ""}</p>
      ${st.error ? `<p style="margin:0 0 10px">⚠️ ${esc(st.error)}</p>` : ""}
      <div class="row-actions" style="justify-content:flex-start;flex-wrap:wrap">
        <select class="input" style="height:36px;width:auto;max-width:260px" aria-label="Folder to describe">${folders.map((x) => `<option value="${x.id}">${esc(x.name)} (${fmt(x.count ?? x.photos ?? 0)})</option>`).join("")}</select>
        <button class="btn small" data-u="queue">✨ Describe this folder</button>
        ${st.queued ? `<button class="btn small" data-u="pause">${st.paused ? "Resume" : "Pause"}</button><button class="btn small" data-u="clear">Clear queue</button>` : ""}
      </div>`;
    $("[data-u=queue]", und).onclick = async () => {
      const sel = $("select", und);
      if (!sel.value) return;
      if (!(await confirmDialog("Describe this folder?", "The model looks at every photo in it, one at a time. This can take hours for a large folder; you can pause it, and it continues where it stopped.", "Describe"))) return;
      await describePhotos({ folder_id: Number(sel.value) }, sel.selectedOptions[0].textContent); drawUnd();
    };
    $("[data-u=pause]", und)?.addEventListener("click", async () => { await api("/api/deep/pause", { method: "POST", body: { paused: !st.paused } }).catch(fail); drawUnd(); });
    $("[data-u=clear]", und)?.addEventListener("click", async () => { await api("/api/deep/clear", { method: "POST" }).catch(fail); drawUnd(); });
  };
  await drawUnd();
  const undTimer = setInterval(() => (und.isConnected ? drawUndIfIdle() : clearInterval(undTimer)), 5000);
  const drawUndIfIdle = () => { if (!und.contains(document.activeElement)) drawUnd(); };
  wrap.append(lanPanel, sys, deep, und);
  return wrap;
}

function drawIndexPanel() {
  const p = $("#index-panel");
  const s = state.status;
  if (!p || !s) return;
  const pct = s.total ? Math.round((100 * s.ready) / s.total) : 0;
  const label = { idle: s.pending || s.enrich_pending ? "Waiting" : "All caught up ✓", scanning: "Looking for photos…", indexing: "Learning your photos…", enriching: "Finding faces & places…", reading: "Reading text & looking for pets…", paused: "Paused" }[s.state] || s.state;
  p.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:10px"><h2>${label}</h2>
      ${s.pending || s.enrich_pending || s.state === "paused" ? `<button class="btn small" id="pp">${s.state === "paused" ? I.play + " Resume" : I.pause + " Pause"}</button>` : ""}</div>
    <div class="bar" style="height:10px"><i style="width:${pct}%"></i></div>
    <div class="stats">
      <div class="stat"><b>${fmt(s.ready)}</b><span>photos understood</span></div>
      <div class="stat"><b>${fmt(s.pending)}</b><span>still to go</span></div>
      ${s.enrich_pending ? `<div class="stat"><b>${fmt(s.enrich_pending)}</b><span>to check for faces & places</span></div>` : ""}
      <div class="stat"><b>${fmt(s.people)}</b><span>${s.faces_state === "ready" || s.faces_state === "not loaded" ? "people recognised" : esc(s.faces_state.startsWith("downloading") ? "people · downloading face models" : s.faces_state === "off" ? "people · face grouping off" : "people · faces " + s.faces_state)}</span></div>
      <div class="stat"><b>${s.rate ? s.rate.toFixed(1) + "/s" : "—"}</b><span>${s.eta_seconds ? fmtDuration(s.eta_seconds) + " left" : "speed"}</span></div>
      ${s.errors ? `<div class="stat"><b>${fmt(s.errors)}</b><span>unreadable · <button class="link" id="retry">retry</button></span></div>` : ""}
    </div>
    <p class="muted" style="font-size:13px;margin:12px 0 0;word-break:break-all">${s.state === "scanning" ? `Scanned ${fmt(s.scanned_files)} files · ` : ""}${s.current ? esc(s.current) : ""}${s.model_state !== "ready" ? ` · Model: ${esc(s.model_state)}` : ""}${Object.entries(s.model_download || {}).map(([k, d]) => `<br>⏬ Downloading the image model: ${fmt(d.mb)} MB${d.of_gb ? ` of about ${fmt(Math.round(d.of_gb * 1000))} MB` : ""}. Only the first time; photos are read as soon as it's ready.`).join("")}${s.model_switch?.to ? `<br>⏬ Getting the new model ready — search keeps using the current one until then.` : ""}${s.model_switch?.error ? `<br>⚠️ ${esc(s.model_switch.error)}` : ""}${s.last_error ? `<br>⚠️ ${esc(s.last_error)}` : ""}</p>`;
  $("#pp", p)?.addEventListener("click", async () => {
    state.status = await api(`/api/index/${s.state === "paused" ? "resume" : "pause"}`, { method: "POST" });
    refreshStatus();
  });
  $("#retry", p)?.addEventListener("click", async () => { await api("/api/index/retry-errors", { method: "POST" }); refreshStatus(); });
}

// ------------------------------------------------------------------ colour & picture search
const SWATCHES = ["e53935", "fb8c00", "fdd835", "43a047", "00897b", "26c6da", "1e88e5", "3949ab", "8e24aa",
  "ec407a", "f5f5f5", "9e9e9e", "212121", "6d4c41", "d7ccc8", "ffccbc"];

function openColourPicker(current, onDone) {
  const chosen = [...current];
  const m = openModal(`
    <div class="modal-head"><div><h2>Search by colour</h2><p>Pick up to five colours. Photos made mostly of them come first.</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body"><div class="swatch-grid">${SWATCHES.map((c) => `<button style="background:#${c}" data-c="${c}" aria-label="#${c}"></button>`).join("")}
      <label class="custom-swatch" title="Any colour">+<input type="color" value="#ff7a59"></label></div>
      <div class="chosen"></div></div>
    <div class="modal-foot"><button class="btn ghost" id="col-clear">Clear</button><button class="btn primary" id="col-go">Search</button></div>`);
  const draw = () => {
    $(".chosen", m.el).innerHTML = chosen.length ? chosen.map((c) => `<button class="chip" data-x="${c}"><i class="swatch" style="background:#${c}"></i> #${c} ✕</button>`).join("") : '<span class="muted">No colours chosen yet</span>';
    $$(".swatch-grid button", m.el).forEach((b) => b.classList.toggle("on", chosen.includes(b.dataset.c)));
  };
  m.el.addEventListener("click", (e) => {
    const c = e.target.closest("[data-c]")?.dataset.c, x = e.target.closest("[data-x]")?.dataset.x;
    if (c) { chosen.includes(c) ? chosen.splice(chosen.indexOf(c), 1) : chosen.length < 5 && chosen.push(c); draw(); }
    if (x) { chosen.splice(chosen.indexOf(x), 1); draw(); }
  });
  $("input[type=color]", m.el).onchange = (e) => { const c = e.target.value.slice(1); if (!chosen.includes(c) && chosen.length < 5) chosen.push(c); draw(); };
  $("#col-clear", m.el).onclick = () => { chosen.length = 0; draw(); };
  $("#col-go", m.el).onclick = () => { m.close(); onDone(chosen); };
  draw();
}

async function searchByPicture(file) {
  if (!file || !file.type.startsWith("image/")) { toast("That isn't an image", { error: true }); return; }
  const fd = new FormData();
  fd.append("file", file);
  toast("Looking for photos like that…", { ms: 1800 });
  try {
    const res = await fetch("/api/search/image", { method: "POST", body: fd }).then(async (r) => {
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Search failed");
      return d;
    });
    state.picture = { res, url: URL.createObjectURL(file), name: file.name };
    go("#/picture");
  } catch (e) { fail(e); }
}

async function renderPicture(view) {
  const p = state.picture;
  if (!p) { view.append(emptyState("📷", "Search with a picture", "Drop any image onto Lumen, or use the camera button next to the search box.")); return; }
  view.append(h(`<div class="page-head fade-in"><div style="display:flex;gap:16px;align-items:center">
    <img src="${p.url}" alt="" style="width:84px;height:84px;object-fit:cover;border-radius:16px;box-shadow:var(--shadow)">
    <div><h1>Looks like your picture</h1><p>${esc(p.name)} · searched among ${fmt(p.res.indexed)} photos</p></div></div></div>`));
  renderTiered(view, p.res.items, emptyState("🌫️", "Nothing similar", "Try another picture."));
}

// ------------------------------------------------------------------ sharing
function openShare(endpoint, title) {
  const m = openModal(`
    <div class="modal-head"><div><h2>Share “${esc(title)}”</h2><p>Made on this computer. Nothing is uploaded anywhere.</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body"><div class="pick-list">
      <button class="pick" data-k="gallery"><span class="ph">🖼️</span><span class="t"><strong>Web gallery</strong><span>A zip with a beautiful page and your photos. Send it, or put it on any website.</span></span></button>
      <button class="pick" data-k="video"><span class="ph">🎬</span><span class="t"><strong>Slideshow video</strong><span>An MP4 with gentle zooms and crossfades. Plays on any phone or TV.</span></span></button>
    </div><div class="share-progress" hidden><div class="bar" style="height:10px"><i style="width:2%"></i></div><p class="muted"></p></div></div>`);
  m.el.addEventListener("click", async (e) => {
    const k = e.target.closest("[data-k]")?.dataset.k;
    if (!k) return;
    $(".pick-list", m.el).hidden = true;
    const prog = $(".share-progress", m.el);
    prog.hidden = false;
    try {
      const { job_id } = await api(endpoint, { method: "POST", body: { kind: k } });
      for (;;) {
        await new Promise((ok) => setTimeout(ok, 600));
        const j = await api(`/api/jobs/${job_id}`);
        $(".bar i", prog).style.width = `${Math.max(2, (100 * j.done) / Math.max(1, j.total))}%`;
        $("p", prog).textContent = j.state === "running" ? `${k === "video" ? "Rendering" : "Preparing"} ${j.done} of ${j.total}…` : "";
        if (j.state === "failed") throw new Error(j.error);
        if (j.state === "done") {
          prog.append(h(`<a class="btn primary" href="/api/jobs/${job_id}/download" download>${I.download} Download ${k === "video" ? "video" : "gallery"}</a>`));
          $("p", prog).textContent = `Ready: ${plural(j.result.count, "photo")}.`;
          return;
        }
      }
    } catch (err) { fail(err); m.close(); }
  });
}

// ------------------------------------------------------------------ copy to folder
async function copyCollection(c, dest, subfolder) {
  try {
    const r = await api(`/api/collections/${c.id}/copy`, { method: "POST", body: { dest, subfolder: subfolder || null } });
    toast(`Copying ${plural(r.total, "photo")} to <strong>${esc(r.dest)}</strong>…`);
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 700));
      const j = await api(`/api/jobs/${r.job_id}`);
      if (j.state === "done") {
        const miss = j.result.missing ? ` (${j.result.missing} originals were missing)` : "";
        toast(`✅ Copied ${plural(j.result.copied, "photo")} to <strong>${esc(j.result.dest)}</strong>${miss}`, { ms: 7000 });
        return;
      }
      if (j.state === "failed") throw new Error(j.error);
    }
  } catch (e) { fail(e); }
}

// ------------------------------------------------------------------ people
function personChip(p) {
  return h(`<a class="person fade-in" href="#/person/${p.id}">
    <span class="avatar">${p.face_id ? `<img loading="lazy" src="${faceUrl(p.face_id)}" alt="">` : I.person}</span>
    <strong class="${p.name ? "" : "muted"}">${esc(p.name || "Add a name")}</strong>
    <span class="muted">${plural(p.count, "photo")}</span></a>`);
}

async function renderPeople(view, params) {
  const hidden = params.get("hidden") === "1";
  const kind = params.get("kind") === "pet" ? "pet" : "person";
  const pets = kind === "pet";
  const [people, st, petList] = await Promise.all([
    api(`/api/people?kind=${kind}${hidden ? "&hidden=true" : ""}`), refreshStatus(), api("/api/people?kind=pet"),
  ]);
  view.append(h(`<div class="page-head fade-in"><div><h1>${hidden ? (pets ? "Hidden pets" : "Hidden people") : pets ? "Pets" : "People"}</h1>
    <p>${hidden ? "Hidden from People. Open one to bring them back." : pets
      ? "Your cats and dogs, recognised across your photos. Name them, then search: “Luna in the snow”."
      : "Lumen groups faces it recognises across your photos. Give them names, then search for them: “Maria at the beach”."}</p></div>
    <div class="row-actions"><a class="btn small" href="#/people?kind=${kind}${hidden ? "" : "&hidden=1"}">${hidden ? "Back" : I.eyeoff + " Hidden"}</a></div></div>`));
  if (!hidden && (petList.length || pets)) {
    view.append(h(`<div class="chips" style="margin-bottom:20px"><a class="chip ${!pets ? "active" : ""}" href="#/people">🙂 People</a><a class="chip ${pets ? "active" : ""}" href="#/people?kind=pet">🐾 Pets <span class="n">${petList.length}</span></a></div>`));
  }
  if (!people.length) {
    const busy = st.enrich_pending || st.pending;
    const off = st.faces_state === "off" || st.faces_state.startsWith("unavailable");
    view.append(hidden ? emptyState("🙈", "Nobody is hidden", "")
      : pets ? emptyState("🐾", "No pets yet", "Cats and dogs that appear in two or more photos show up here.")
      : off ? emptyState("🙂", "Face grouping is unavailable", esc(st.faces_state === "off" ? "It was switched off (LUMEN_FACES=0)." : st.faces_state))
      : emptyState(busy ? "⏳" : "🙂", busy ? "Looking for faces…" : "No people yet", busy
        ? `Lumen is still going through your photos (${fmt(st.enrich_pending + st.pending)} to go). People appear here as soon as someone shows up in two or more photos.`
        : "Nobody appears in more than one photo yet. As you add more folders, people will show up here."));
    return;
  }
  const named = people.filter((p) => p.name), unnamed = people.filter((p) => !p.name);
  for (const [title, list] of [["Named", named], [named.length ? "Who are they?" : "", unnamed]]) {
    if (!list.length) continue;
    const sec = h(`<section class="section fade-in" style="margin-top:0">${title && named.length ? `<div class="section-head"><h2>${title}</h2></div>` : ""}<div class="people-grid"></div></section>`);
    list.forEach((p) => $(".people-grid", sec).append(personChip(p)));
    view.append(sec);
  }
}

async function renderPerson(view, id) {
  const p = await api(`/api/people/${id}`);
  const head = h(`<section class="person-hero fade-in">
      <span class="avatar big">${p.face_id ? `<img src="${faceUrl(p.face_id)}" alt="">` : I.person}</span>
      <div class="person-meta">
        <input class="name-input" maxlength="80" placeholder="Who is this?" value="${esc(p.name || "")}" aria-label="Name">
        <p class="muted">${p.kind === "pet" ? (p.species === "dog" ? "🐶 Dog · " : "🐱 Cat · ") : ""}${plural(p.count, "photo")}${p.hidden ? " · hidden" : ""} · <span class="save-hint">${p.name ? "Click the name to rename" : "Type a name and press Enter"}</span></p>
      </div>
      <div class="row-actions"></div></section>`);
  const input = $(".name-input", head);
  let saving = null;
  const save = () => (saving ||= saveName().finally(() => { saving = null; }));
  const saveName = async () => {
    const name = input.value.trim();
    if (name === (p.name || "")) return;
    try {
      await api(`/api/people/${id}`, { method: "PATCH", body: { name } });
      p.name = name;
      $(".save-hint", head).textContent = name ? "Click the name to rename" : "Type a name and press Enter";
      toast(name ? `Saved. Try searching “${esc(name)} smiling” ✨` : "Name removed");
    } catch (e) {
      if (e.status === 409) {
        const other = (await api(`/api/people?kind=${p.kind || "person"}`)).find((x) => (x.name || "").toLowerCase() === name.toLowerCase());
        if (other && (await confirmDialog(`Merge with ${name}?`, `Someone is already called “${name}”. Are these the same person?`, "Yes, merge"))) {
          await api("/api/people/merge", { method: "POST", body: { into: other.id, person_ids: [id] } });
          go(`#/person/${other.id}`);
          return;
        }
        input.value = p.name || "";
      } else fail(e);
    }
  };
  input.onkeydown = (e) => {
    if (e.isComposing) return;                       // Enter that confirms an accented letter or IME text
    if (e.key === "Enter") { e.preventDefault(); save().then(() => input.blur()); }
    if (e.key === "Escape") { input.value = p.name || ""; input.blur(); }
  };
  input.onblur = save;
  const actions = $(".row-actions", head);
  const btn = (label, icon, fn) => { const b = h(`<button class="btn small">${icon} ${label}</button>`); b.onclick = fn; actions.append(b); };
  btn("Same as…", I.merge, () => openMergePeople(p));
  btn(p.hidden ? "Unhide" : "Hide", I.eyeoff, async () => {
    await api(`/api/people/${id}`, { method: "PATCH", body: { hidden: !p.hidden } }).catch(fail);
    toast(p.hidden ? "Back in People" : "Hidden. Find them under People → Hidden");
    go(p.hidden ? `#/person/${id}` : p.kind === "pet" ? "#/people?kind=pet" : "#/people");
  });
  if (p.name && p.kind !== "pet") {
    const moods = [["😊", "smiling"], ["😂", "laughing"], ["😮", "surprised"], ["😐", "serious"], ["😢", "sad"]];
    $(".person-meta", head).append(h(`<div class="chips" style="margin-top:10px">${moods.map(([e, w]) =>
      `<a class="chip" href="#/search?q=${encodeURIComponent(p.name + " " + w)}">${e} ${esc(p.name)} ${w}</a>`).join("")}</div>`));
  }
  view.append(head);
  if (!p.name) setTimeout(() => input.focus(), 50);
  if (p.kind !== "pet") renderSuggestions(view, p);

  const sub = h(`<div class="section-head"><span class="muted">Spotted someone else? Select those photos and choose <strong>Not them</strong>.</span><button class="link">Select all</button></div>`);
  const grid = new JGrid(p.items);
  $(".link", sub).onclick = () => grid.selectAll();
  view.append(sub, grid.el);
  state.trayActions = [{ label: "Not them", icon: I.close, run: async (ids) => {
    const mine = ids.filter((i) => p.items.some((x) => x.id === i));
    const r = await api(`/api/people/${id}/remove-photos`, { method: "POST", body: { photo_ids: mine } }).catch(fail);
    clearSelection();
    toast(`Removed ${plural(mine.length, "photo")} from ${esc(p.name || "this person")}`);
    if (r && !r.remaining) go("#/people"); else route();
  } }];
}

// "Is this them too?": faces just under the bar for automatic grouping, answered one click at a time.
async function renderSuggestions(view, p) {
  const sugg = await api(`/api/people/${p.id}/suggestions`).catch(() => []);
  if (!sugg.length) return;
  const who = esc(p.name || "this person");
  const box = h(`<section class="suggest fade-in">
      <div class="section-head"><h2>${p.name ? `Is this ${who} too?` : "Is this the same person?"}</h2><button class="link">Yes to all</button></div>
      <p class="muted">These faces look a little like ${who}, but not enough for Lumen to be sure.</p>
      <div class="suggest-row"></div></section>`);
  const row = $(".suggest-row", box);
  const answer = async (ids, accept) => {
    await api(`/api/people/${p.id}/faces`, { method: "POST", body: { face_ids: ids, accept } }).catch(fail);
    ids.forEach((fid) => $(`[data-face="${fid}"]`, row)?.remove());
    if (accept) { toast(`Added ${plural(ids.length, "photo")} to ${who}`); route(); }
    else if (!row.children.length) box.remove();
  };
  sugg.forEach((s) => {
    const card = h(`<div class="suggest-face" data-face="${s.face_id}">
        <button class="avatar" title="Show the photo"><img src="${faceUrl(s.face_id)}" alt=""></button>
        <div class="suggest-actions"><button class="icon-btn yes" aria-label="Yes, it's ${who}">${I.check.replace("<svg ", "<svg class=\"icon\" ")}</button>
        <button class="icon-btn no" aria-label="No, someone else">${I.close}</button></div></div>`);
    $(".avatar", card).onclick = async () => openLightbox(await api("/api/photos/batch", { method: "POST", body: { photo_ids: [s.photo_id] } }), 0);
    $(".yes", card).onclick = () => answer([s.face_id], true);
    $(".no", card).onclick = () => answer([s.face_id], false);
    row.append(card);
  });
  $(".link", box).onclick = () => answer(sugg.map((s) => s.face_id).filter((fid) => $(`[data-face="${fid}"]`, row)), true);
  $(".person-hero", view).after(box);
}

async function openMergePeople(p) {
  const others = (await api(`/api/people?kind=${p.kind || "person"}`)).filter((x) => x.id !== p.id);
  const chosen = new Set();
  const m = openModal(`
    <div class="modal-head"><div><h2>Who else is ${esc(p.name || "this")}?</h2><p>Pick the groups that are the same person. Lumen sometimes splits one person into several groups (e.g. as a child and as an adult).</p></div>
      <button class="icon-btn" data-close aria-label="Close">${I.close}</button></div>
    <div class="modal-body"><div class="people-grid small"></div></div>
    <div class="modal-foot"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="do-merge" disabled>Merge</button></div>`, { wide: true });
  const grid = $(".people-grid", m.el);
  if (!others.length) grid.append(h('<p class="muted">There is nobody else to merge with yet.</p>'));
  others.forEach((o) => {
    const c = personChip(o);
    c.removeAttribute("href");
    c.onclick = () => {
      chosen.has(o.id) ? chosen.delete(o.id) : chosen.add(o.id);
      c.classList.toggle("on", chosen.has(o.id));
      $("#do-merge", m.el).disabled = !chosen.size;
      $("#do-merge", m.el).textContent = chosen.size ? `Merge ${chosen.size + 1} groups` : "Merge";
    };
    grid.append(c);
  });
  $("#do-merge", m.el).onclick = async () => {
    await api("/api/people/merge", { method: "POST", body: { into: p.id, person_ids: [...chosen] } }).catch(fail);
    m.close();
    toast("Merged ✨");
    route();
  };
}

// ------------------------------------------------------------------ places (map)
let leafletReady = null;
function loadLeaflet() {
  leafletReady ||= new Promise((resolve, reject) => {
    for (const href of ["vendor/leaflet/leaflet.css", "vendor/leaflet/MarkerCluster.css"]) {
      document.head.append(h(`<link rel="stylesheet" href="${href}">`));
    }
    const s1 = document.createElement("script");
    s1.src = "vendor/leaflet/leaflet.js";
    s1.onload = () => {
      const s2 = document.createElement("script");
      s2.src = "vendor/leaflet/leaflet.markercluster.js";
      s2.onload = resolve;
      s2.onerror = reject;
      document.head.append(s2);
    };
    s1.onerror = reject;
    document.head.append(s1);
  });
  return leafletReady;
}

function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}

async function renderMap(view, params) {
  const [{ points }] = await Promise.all([api("/api/map"), loadLeaflet()]);
  view.append(h(`<div class="page-head fade-in"><div><h1>Places</h1><p>${points.length ? `${plural(points.length, "photo")} with a location. Zoom in to explore; the photos below follow the map.` : ""}</p></div></div>`));
  if (!points.length) {
    const st = state.status || {};
    view.append(emptyState("🗺️", st.enrich_pending ? "Still reading locations…" : "No locations yet",
      st.enrich_pending ? `Lumen is reading where your photos were taken (${fmt(st.enrich_pending)} to go).`
        : "None of your photos has GPS information. Phones usually add it when location is enabled for the camera."));
    return;
  }
  const placeList = await api("/api/places").catch(() => []);
  const chips = h('<div class="chips" style="margin-bottom:14px"></div>');
  view.append(chips);
  const mapEl = h('<div class="map fade-in" id="map"></div>');
  const below = h(`<section class="section"><div class="group-head"><h3>In this area</h3><span class="sub"></span><span style="flex:1"></span><button class="link">Select all</button></div><div class="area"></div></section>`);
  view.append(mapEl, below);
  const map = L.map(mapEl, { zoomControl: true, worldCopyJump: true });
  // OpenStreetMap's own tiles (no key needed); dark mode darkens them with a CSS filter.
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, className: "osm-tiles",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);
  const thumbIcon = (id, count) => L.divIcon({
    className: "map-pin",
    html: `<div class="map-thumb"><img src="${previewUrl(id)}" alt="">${count > 1 ? `<b>${count > 999 ? Math.round(count / 1000) + "k" : count}</b>` : ""}</div>`,
    iconSize: [52, 52], iconAnchor: [26, 26],
  });
  const cluster = L.markerClusterGroup({
    showCoverageOnHover: false, maxClusterRadius: 60,
    iconCreateFunction: (c) => thumbIcon(c.getAllChildMarkers()[0].options.photoId, c.getChildCount()),
  });
  for (const [id, lat, lon] of points) {
    const mk = L.marker([lat, lon], { icon: thumbIcon(id, 1), photoId: id });
    mk.on("click", async () => openLightbox(await api("/api/photos/batch", { method: "POST", body: { photo_ids: [id] } }), 0));
    cluster.addLayer(mk);
  }
  map.addLayer(cluster);
  placeList.slice(0, 16).forEach((pl) => {
    const c = h(`<button class="chip">${esc(pl.city)}${pl.country ? ` <span class="n">${esc(pl.country)}</span>` : ""} <span class="n">${fmt(pl.n)}</span></button>`);
    c.onclick = () => map.flyTo([pl.lat, pl.lon], 12);
    chips.append(c);
  });
  const focus = Number(params.get("photo"));
  const fp = focus && points.find((p) => p[0] === focus);
  if (fp) map.setView([fp[1], fp[2]], 15);
  else map.fitBounds(L.latLngBounds(points.map((p) => [p[1], p[2]])), { padding: [40, 40], maxZoom: 13 });

  let grid = null;
  const refresh = debounce(async () => {
    if (!mapEl.isConnected) return;
    const b = map.getBounds();
    const inside = points.filter((p) => b.contains([p[1], p[2]])).map((p) => p[0]);
    $(".sub", below).textContent = inside.length > 300 ? `${fmt(inside.length)} photos · showing the 300 most recent` : plural(inside.length, "photo");
    const items = inside.length ? await api("/api/photos/batch", { method: "POST", body: { photo_ids: inside.slice(0, 300) } }) : [];
    const area = $(".area", below);
    area.innerHTML = "";
    grid = new JGrid(items);
    area.append(items.length ? grid.el : h('<p class="muted">Move the map to see photos here.</p>'));
  }, 350);
  $(".link", below).onclick = () => grid?.selectAll();
  map.on("moveend", refresh);
  refresh();
}

// ------------------------------------------------------------------ tidy up (duplicates & similar shots)
async function renderTidy(view, params) {
  const kind = params.get("kind") === "bursts" ? "bursts" : "duplicates";
  const res = await api(`/api/duplicates?kind=${kind}`);
  const sm = res.summary;
  view.append(h(`<div class="page-head fade-in"><div><h1>Tidy up</h1>
    <p>Copies and near-identical shots, with the best one picked for you. Anything you remove goes to your computer's Trash / Recycle Bin, so you can always get it back.</p></div></div>`));
  view.append(h(`<div class="chips" style="margin-bottom:22px">
    <a class="chip ${kind === "duplicates" ? "active" : ""}" href="#/tidy">🧬 Duplicates <span class="n">${fmt(sm.duplicate_groups)}</span></a>
    <a class="chip ${kind === "bursts" ? "active" : ""}" href="#/tidy?kind=bursts">🎞️ Similar shots <span class="n">${fmt(sm.burst_groups)}</span></a></div>`));
  if (!res.groups.length) {
    view.append(emptyState("✨", kind === "duplicates" ? "No duplicates" : "No similar shots",
      kind === "duplicates" ? "Every photo in your library is one of a kind." : "No bursts of near-identical photos found."));
    return;
  }
  // Which photos are marked for removal. Duplicates default to "keep the best"; similar shots to nothing.
  const marked = new Set();
  if (kind === "duplicates") res.groups.forEach((g) => g.photo_ids.slice(1).forEach((i) => marked.add(i)));
  const bar = h(`<div class="tidy-bar panel"><span class="tidy-count"></span><button class="btn primary small" id="trash-all">${I.trash} Move to Trash</button></div>`);
  const syncBar = () => {
    $(".tidy-count", bar).innerHTML = marked.size ? `<strong>${plural(marked.size, "photo")}</strong> marked to remove` : "Click photos to mark the ones you don't need";
    $("#trash-all", bar).disabled = !marked.size;
  };
  view.append(bar);
  const list = h('<div class="tidy-list"></div>');
  view.append(list);
  for (const g of res.groups) {
    const card = h(`<div class="tidy-group panel fade-in">
      <div class="tidy-head"><strong>${g.kind === "identical" ? "Identical copies" : g.kind === "near" ? "Same photo, different versions" : "Similar shots"}</strong>
        <span class="muted">${plural(g.photos.length, "photo")}${g.photos[0]?.taken_at ? " · " + fmtDate(g.photos[0].taken_at) : ""}</span>
        <span style="flex:1"></span><button class="link" data-a="ignore">${kind === "duplicates" ? "Not duplicates" : "Keep all"}</button></div>
      <div class="tidy-row"></div></div>`);
    const row = $(".tidy-row", card);
    g.photos.forEach((p, idx) => {
      const t = h(`<button class="tidy-photo ${marked.has(p.id) ? "remove" : ""}" title="${esc(p.name)}">
        <img loading="lazy" src="${previewUrl(p.id)}" alt="">
        ${idx === 0 ? '<span class="best">★ Best</span>' : ""}
        <span class="verdict"></span>
        <span class="info"><b>${esc(p.name)}</b><span>${fmtBytes(p.size)} · ${esc(p.dir)}</span></span></button>`);
      const sync = () => { t.classList.toggle("remove", marked.has(p.id)); $(".verdict", t).textContent = marked.has(p.id) ? "Remove" : "Keep"; };
      sync();
      t.onclick = () => {
        if (marked.has(p.id)) marked.delete(p.id);
        else if (g.photo_ids.filter((i) => !marked.has(i)).length > 1) marked.add(p.id);
        else { toast("Keep at least one photo from each group"); return; }
        sync(); syncBar();
      };
      t.ondblclick = () => openLightbox(g.photos, idx);
      row.append(t);
    });
    $("[data-a=ignore]", card).onclick = async () => {
      await api("/api/duplicates/ignore", { method: "POST", body: { key: g.key } }).catch(fail);
      g.photo_ids.forEach((i) => marked.delete(i));
      card.remove();
      syncBar();
    };
    list.append(card);
  }
  if (res.total_groups > res.groups.length) list.append(h(`<p class="muted">Showing the first ${res.groups.length} of ${fmt(res.total_groups)} groups. Clear these to see more.</p>`));
  $("#trash-all", bar).onclick = async () => {
    const ids = [...marked];
    if (!(await confirmDialog(`Move ${plural(ids.length, "photo")} to the Trash?`, "The files go to your computer's Trash / Recycle Bin, where you can restore them. Lumen will forget them.", "Move to Trash", true))) return;
    try {
      const r = await api("/api/photos/trash", { method: "POST", body: { photo_ids: ids } });
      toast(`🧹 Moved ${plural(r.trashed, "photo")} to the Trash${r.failed.length ? ` · ${r.failed.length} couldn't be moved` : ""}`);
      route();
    } catch (e) { fail(e); }
  };
  syncBar();
}

// ------------------------------------------------------------------ memories (trips & events)
function memoryCard(m) {
  const ids = m.covers.map((c) => c.id);
  return h(`<a class="memory fade-in" href="#/memory/${m.key}">
    <div class="memory-media mosaic n${Math.min(ids.length, 3)}">${ids.slice(0, 3).map((id) => `<img loading="lazy" src="${previewUrl(id)}" alt="">`).join("")}</div>
    <span class="badge">${m.kind === "trip" ? "🧳 Trip" : "✨ Event"}</span>
    <div class="memory-body"><strong>${esc(m.title)}</strong><span>${esc(m.when)} · ${plural(m.count, "photo")}</span></div></a>`);
}

async function renderMemories(view, params) {
  const kind = params.get("kind") || "";
  const res = await api(`/api/memories?limit=200${kind ? `&kind=${kind}` : ""}`);
  view.append(h(`<div class="page-head fade-in"><div><h1>Memories</h1><p>Your library, told as trips and days out. Lumen builds these from when and where photos were taken, and who is in them.</p></div></div>`));
  view.append(h(`<div class="chips" style="margin-bottom:22px">
    <a class="chip ${!kind ? "active" : ""}" href="#/memories">All</a>
    <a class="chip ${kind === "trip" ? "active" : ""}" href="#/memories?kind=trip">🧳 Trips</a>
    <a class="chip ${kind === "event" ? "active" : ""}" href="#/memories?kind=event">✨ Events</a></div>`));
  if (!res.items.length) {
    view.append(emptyState("🧳", "No memories yet", "Memories appear once there are groups of photos taken close together in time. Trips need photos with locations."));
    return;
  }
  let year = null, grid = null;
  for (const m of res.items) {
    const y = new Date(m.start * 1000).getFullYear();
    if (y !== year) {
      year = y;
      view.append(h(`<div class="group-head"><h3>${y}</h3></div>`));
      grid = h('<div class="memory-grid"></div>');
      view.append(grid);
    }
    grid.append(memoryCard(m));
  }
}

async function renderMemory(view, key) {
  const m = await api(`/api/memories/${key}`);
  const cover = m.covers[0]?.id;
  const heroEl = h(`<section class="c-hero fade-in ${cover ? "" : "noimg"}">
      ${cover ? `<img class="bg" src="${previewUrl(cover)}" alt="">` : ""}
      <div class="c-hero-inner"><div><div class="e">${m.kind === "trip" ? "🧳" : "✨"}</div><h1>${esc(m.title)}</h1>
        <p>${esc(m.when)} · ${plural(m.count, "photo")}${m.place ? ` · ${esc(m.place)}` : ""}</p></div>
        <div class="row-actions"></div></div></section>`);
  const actions = $(".row-actions", heroEl);
  const play = h(`<button class="btn small">${I.slides} Play</button>`);
  play.onclick = () => playSlideshow(m.items, m.title, m.when);
  const cullM = h('<button class="btn small">✓ Cull</button>');
  cullM.onclick = () => openCull(m.items, m.title);
  actions.append(cullM);
  const save = h(`<button class="btn small">${I.collection} Save as collection</button>`);
  save.onclick = async () => {
    try {
      const c = await api(`/api/memories/${key}/save`, { method: "POST" });
      toast(`Saved as <strong>${esc(c.name)}</strong>`, { action: "Open", onAction: () => go(`#/collection/${c.id}`) });
    } catch (e) { fail(e); }
  };
  const shareBtn = h(`<button class="btn small">${I.share} Share</button>`);
  shareBtn.onclick = () => openShare(`/api/memories/${key}/share`, m.title);
  actions.append(play, shareBtn, save);
  view.append(heroEl);
  const head = h('<div class="section-head"><span class="muted">Photos in order, as the day unfolded.</span><button class="link">Select all</button></div>');
  const grid = new JGrid(m.items);
  $(".link", head).onclick = () => grid.selectAll();
  view.append(head, grid.el);
}

// ------------------------------------------------------------------ slideshow
function playSlideshow(items, title = "", subtitle = "") {
  items = items.filter(Boolean);
  if (!items.length) return;
  const el = h(`<div class="slideshow" role="dialog" aria-label="Slideshow">
      <div class="ss-stage"></div>
      <div class="ss-title"><h2>${esc(title)}</h2>${subtitle ? `<p>${esc(subtitle)}</p>` : ""}</div>
      <div class="ss-bar"><i></i></div>
      <div class="ss-controls">
        <button class="icon-btn" data-a="prev" aria-label="Previous">${I.left}</button>
        <button class="icon-btn" data-a="pause" aria-label="Pause">${I.pause}</button>
        <button class="icon-btn" data-a="next" aria-label="Next">${I.right}</button>
        <span class="ss-count"></span>
        <button class="icon-btn" data-a="close" aria-label="Close">${I.close}</button>
      </div></div>`);
  document.body.append(el);
  document.body.style.overflow = "hidden";
  el.requestFullscreen?.().catch(() => {});
  const stage = $(".ss-stage", el);
  const SLIDE_MS = 5000;
  let i = -1, timer = null, paused = false;
  const src = (it) => (it.kind === "video" ? previewUrl(it.id) : `/api/photos/${it.id}/original`);
  const preload = (k) => { if (items[k]) { const im = new Image(); im.src = src(items[k]); } };
  const show = (k) => {
    i = (k + items.length) % items.length;
    // A real document element: images inside a <template> don't load until adopted.
    const img = document.createElement("img");
    img.className = "ss-img";
    img.alt = "";
    // Ken Burns: a slow zoom towards a random corner.
    const ox = 30 + Math.random() * 40, oy = 30 + Math.random() * 40;
    img.style.transformOrigin = `${ox}% ${oy}%`;
    img.style.animationDuration = `${SLIDE_MS + 1500}ms`;
    img.onload = () => {
      stage.append(img);
      requestAnimationFrame(() => img.classList.add("in"));
      [...stage.children].slice(0, -1).forEach((old) => { old.classList.remove("in"); setTimeout(() => old.remove(), 1400); });
    };
    img.onerror = () => { img.src = previewUrl(items[i].id); };
    img.src = src(items[i]);
    $(".ss-count", el).textContent = `${i + 1} / ${items.length}`;
    const bar = $(".ss-bar i", el);
    bar.style.transition = "none";
    bar.style.width = "0";
    requestAnimationFrame(() => { bar.style.transition = paused ? "none" : `width ${SLIDE_MS}ms linear`; bar.style.width = paused ? "0" : "100%"; });
    preload(i + 1);
    clearTimeout(timer);
    if (!paused) timer = setTimeout(() => show(i + 1), SLIDE_MS);
  };
  const close = () => {
    clearTimeout(timer);
    document.removeEventListener("keydown", onKey, true);
    if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
    el.remove();
    document.body.style.overflow = "";
  };
  const toggle = () => {
    paused = !paused;
    $("[data-a=pause]", el).innerHTML = paused ? I.play : I.pause;
    show(i);
  };
  const onKey = (e) => {
    const k = { Escape: close, ArrowRight: () => show(i + 1), ArrowLeft: () => show(i - 1), " ": toggle }[e.key];
    if (k) { e.preventDefault(); e.stopPropagation(); k(); }
  };
  document.addEventListener("keydown", onKey, true);
  el.onclick = (e) => {
    const a = e.target.closest("[data-a]")?.dataset.a;
    if (a === "close") close();
    if (a === "next") show(i + 1);
    if (a === "prev") show(i - 1);
    if (a === "pause") toggle();
  };
  let idle;
  el.onmousemove = () => { el.classList.add("show-ui"); clearTimeout(idle); idle = setTimeout(() => el.classList.remove("show-ui"), 2200); };
  setTimeout(() => $(".ss-title", el).classList.add("gone"), 2600);
  show(0);
}

// ------------------------------------------------------------------ status polling
let pollTimer = null;
async function refreshStatus() {
  clearTimeout(pollTimer);
  const prev = state.status;
  try {
    state.status = await api("/api/status");
  } catch {
    pollTimer = setTimeout(refreshStatus, 5000);
    return prev;
  }
  const s = state.status;
  const pill = $("#index-pill");
  const busy = ["scanning", "indexing", "enriching", "paused"].includes(s.state) || s.pending > 0 || s.enrich_pending > 0;
  pill.hidden = !busy;
  if (busy) {
    const enriching = !s.pending && s.enrich_pending > 0;
    const pct = enriching ? 1 - s.enrich_pending / Math.max(s.total, 1) : s.total ? s.ready / s.total : 0;
    pill.classList.toggle("spinning", s.state === "scanning" || (s.model_state !== "ready" && s.state === "indexing"));
    $(".ring-fill", pill).style.strokeDashoffset = 94.25 * (1 - pct);
    $(".index-pill-text", pill).textContent = s.state === "scanning" ? `Scanning… ${fmt(s.scanned_files)}`
      : s.state === "paused" ? `Paused · ${fmt(s.ready)} / ${fmt(s.total)}`
      : enriching ? `Faces & places · ${fmt(s.enrich_pending)} left`
      : `${fmt(s.ready)} / ${fmt(s.total)}${s.eta_seconds ? " · " + fmtDuration(s.eta_seconds) : ""}`;
  }
  drawIndexPanel();
  // First photos became searchable, or a big batch finished: refresh home if the user isn't typing.
  if (prev && state.view === "home" && !document.activeElement?.matches("input") &&
      ((prev.ready === 0 && s.ready > 0) || (prev.pending > 0 && s.pending === 0) || prev.folders !== s.folders ||
       (prev.enrich_pending > 0 && s.enrich_pending === 0))) route();
  pollTimer = setTimeout(refreshStatus, busy ? 2000 : 10000);
  return s;
}

// ------------------------------------------------------------------ theme & global keys
function applyTheme(t) {
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  const dark = t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  $("#theme-toggle").innerHTML = dark ? I.sun : I.moon;
}
$("#theme-toggle").onclick = () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  const t = dark ? "light" : "dark";
  store.set("theme", t);
  applyTheme(t);
};

$("#top-search").onsubmit = (e) => {
  e.preventDefault();
  const q = $("#top-search-input").value.trim();
  if (q) go(`#/search?q=${encodeURIComponent(q)}`);
};
$("#tray-clear").onclick = () => { clearSelection(); };

// ------------------------------------------------------------------ culling
// Full-screen, keyboard-first culling over any list of photos: pick (P), reject (X), unflag (U),
// stars (0-5), compare side by side (C, Shift+C for four), zoom to faces (Z), filter (F).
// Lumen only hints (best of a burst, eyes closed, face soft); it never flags anything itself.
const CULL_KEYS = [["←/→", "previous / next"], ["P", "pick"], ["X", "reject"], ["U", "unflag"], ["0–5", "stars"],
  ["C", "compare 2 · Shift+C 4"], ["Z", "zoom to faces"], ["F", "filter"], ["Esc", "close"]];

function faceCropStyle(f, it) {
  // A square around the face (with some margin), cut from the full photo with CSS.
  const ar = (it.w || 4) / (it.h || 3);
  const side = Math.min(1, Math.max(f.w, f.h / ar) * 1.7);        // in fractions of the photo's width
  const sideH = Math.min(1, side * ar);                          // the same square, in fractions of its height
  const cx = f.x + f.w / 2, cy = f.y + f.h / 2;
  const left = Math.min(Math.max(cx - side / 2, 0), 1 - side), top = Math.min(Math.max(cy - sideH / 2, 0), 1 - sideH);
  const px = side >= 1 ? 0 : (left / (1 - side)) * 100, py = sideH >= 1 ? 0 : (top / (1 - sideH)) * 100;
  return `background-image:url('/api/photos/${it.id}/original');background-size:${100 / side}% auto;background-position:${px}% ${py}%`;
}

// ctx = { q } when culling the results of a search: a rejected photo also leaves that search.
async function openCull(allItems, title = "Cull", ctx = null) {
  const items = allItems.filter((i) => i.kind !== "video");
  if (!items.length) return toast("Nothing to cull here.");
  const info = new Map();
  const loadInfo = (ids) => api("/api/cull/info", { method: "POST", body: { ids } })
    .then((r) => r.items.forEach((x) => info.set(x.id, x))).catch(() => {});
  await loadInfo(items.map((i) => i.id).slice(0, 5000));
  let filter = "all", idx = 0, compare = 0, faces = false, anchor = null, leftSearch = 0;
  const chosen = new Set();               // photos picked out in the strip (Shift/⌘-click) to mark together
  const el = h(`<div class="cull" role="dialog" aria-label="Cull">
      <div class="cull-top"><strong class="cull-title"></strong><span class="cull-count muted"></span>
        <span class="seg cull-filter">${["all", "picked", "rejected", "unflagged"].map((f) => `<button type="button" data-f="${f}">${f[0].toUpperCase() + f.slice(1)}</button>`).join("")}</span>
        <span class="cull-tools"><button type="button" class="btn small" data-a="compare">Compare</button><button type="button" class="btn small" data-a="faces">Faces</button><button type="button" class="btn small" data-a="help">Keys</button><button type="button" class="icon-btn" data-a="close" aria-label="Close">${I.close || "✕"}</button></span></div>
      <div class="cull-stage"></div>
      <div class="cull-actions">
        <span class="cull-chosen muted"></span>
        <span class="cull-rate" role="group" aria-label="Rating">${[1, 2, 3, 4, 5].map((n) => `<button type="button" data-rate="${n}" title="${n} star${n > 1 ? "s" : ""} (${n})">★</button>`).join("")}</span>
        <button type="button" class="btn small cull-pick" data-m="pick" title="Pick (P)">👍 Pick</button>
        <button type="button" class="btn small cull-reject" data-m="reject" title="${ctx ? "Reject: also removes it from this search" : "Reject"} (X)">👎 ${ctx ? "Not a match" : "Reject"}</button>
        <button type="button" class="btn small" data-m="clear" title="Clear the flag (U)">Clear</button>
        <button type="button" class="btn small" data-m="all" title="Select every photo in the strip">Select all</button>
      </div>
      <div class="cull-keys" hidden>${CULL_KEYS.map(([k, v]) => `<span><kbd>${k}</kbd> ${v}</span>`).join("")}</div>
      <div class="cull-strip"></div></div>`);
  $(".cull-title", el).textContent = title;
  document.body.append(el);
  document.body.style.overflow = "hidden";
  const visible = () => items.filter((it) => filter === "all" || (filter === "picked" ? it.pick === 1 : filter === "rejected" ? it.pick === -1 : !it.pick));
  const strip = $(".cull-strip", el), stage = $(".cull-stage", el);

  const flagBadge = (it) => it.pick === 1 ? '<span class="cull-flag pick">✓ Pick</span>' : it.pick === -1 ? '<span class="cull-flag reject">✕ Reject</span>' : "";
  const pane = (it, current) => {
    const inf = info.get(it.id) || { hints: [], faces: [] };
    const hints = inf.hints.map((t) => `<span class="cull-hint ${t.startsWith("Best") ? "good" : "warn"}">${t.startsWith("Best") ? "★" : "⚠"} ${esc(t)}</span>`).join("");
    const faceTiles = faces && inf.faces.length ? `<div class="cull-faces">${inf.faces.slice(0, 6).map((f) => `<figure><div class="cface" style="${faceCropStyle(f, it)}"></div><figcaption>${[f.name, f.focus && f.focus !== "sharp" ? `⚠ ${f.focus}` : f.focus, f.eyes && f.eyes !== "eyes open" ? `⚠ ${f.eyes}` : f.eyes].filter(Boolean).map(esc).join(" · ")}</figcaption></figure>`).join("")}</div>` : "";
    return `<div class="cull-pane ${current ? "current" : ""}" data-id="${it.id}">
      <div class="cull-img"><img src="/api/photos/${it.id}/original" alt="${esc(it.name)}" loading="eager"></div>
      <div class="cull-meta">${flagBadge(it)}<span class="cull-stars">${"★".repeat(it.rating || 0)}<span class="muted">${"★".repeat(5 - (it.rating || 0))}</span></span>${hints}<span class="muted cull-name">${esc(it.name)}${inf.quality != null ? ` · quality ${inf.quality}` : ""}</span></div>
      ${faceTiles}</div>`;
  };
  const draw = () => {
    const list = visible();
    $$(".cull-filter button", el).forEach((b) => b.classList.toggle("active", b.dataset.f === filter));
    $("[data-a=compare]", el).classList.toggle("active", !!compare);
    $("[data-a=faces]", el).classList.toggle("active", faces);
    if (!list.length) {
      stage.innerHTML = `<div class="cull-empty">No ${filter} photos.</div>`;
      strip.innerHTML = "";
      $(".cull-count", el).textContent = "";
      return;
    }
    idx = Math.max(0, Math.min(idx, list.length - 1));
    const shown = compare ? list.slice(idx, idx + compare) : [list[idx]];
    stage.className = `cull-stage n${shown.length}`;
    stage.innerHTML = shown.map((it, k) => pane(it, k === 0)).join("");
    $$(".cull-pane", stage).forEach((p, k) => (p.onclick = () => { idx += k; draw(); }));
    $(".cull-count", el).textContent = `${idx + 1} / ${list.length}${filter === "all" ? "" : ` ${filter}`} · ✓ ${items.filter((i) => i.pick === 1).length} · ✕ ${items.filter((i) => i.pick === -1).length}`;
    strip.innerHTML = list.map((it, k) => `<button type="button" class="cull-thumb ${k === idx ? "current" : ""} ${chosen.has(it.id) ? "chosen" : ""} ${it.pick === 1 ? "pick" : it.pick === -1 ? "reject" : ""}" data-k="${k}"><img src="${previewUrl(it.id)}" alt="" loading="lazy"></button>`).join("");
    $$(".cull-thumb", strip).forEach((b) => (b.onclick = (e) => {
      const k = Number(b.dataset.k);
      if (e.shiftKey && anchor != null) {           // a range, from the last one clicked
        const [a, z] = anchor < k ? [anchor, k] : [k, anchor];
        list.slice(a, z + 1).forEach((it) => chosen.add(it.id));
      } else if (e.metaKey || e.ctrlKey || e.shiftKey) {
        const id = list[k].id;
        chosen.has(id) ? chosen.delete(id) : chosen.add(id);
        anchor = k;
      } else { idx = k; anchor = k; }
      draw();
    }));
    const n = chosen.size;
    $(".cull-chosen", el).textContent = n ? `${n} selected · ` : "Shift or ⌘-click to select several · ";
    $$(".cull-rate button", el).forEach((b) => b.classList.toggle("on", !n && Number(b.dataset.rate) <= (list[idx]?.rating || 0)));
    $("[data-m=all]", el).textContent = n ? "Select none" : "Select all";
    strip.children[idx]?.scrollIntoView({ block: "nearest", inline: "center" });
    // Warm up the next photos so moving on is instant.
    list.slice(idx + shown.length, idx + shown.length + 2).forEach((it) => { new Image().src = `/api/photos/${it.id}/original`; });
  };
  const current = () => visible()[idx];
  const mark = async (change, advance) => {
    const many = chosen.size > 0;
    const targets = many ? items.filter((i) => chosen.has(i.id)) : [current()].filter(Boolean);
    if (!targets.length) return;
    const it = targets[0];
    targets.forEach((t) => Object.assign(t, change));
    const ids = targets.map((t) => t.id);
    try {
      await api("/api/photos/marks", { method: "POST", body: { photo_ids: ids, ...change } });
      if (ctx?.q && change.pick) {
        // 👍 teaches Lumen what this search meant; 👎 takes the photo out of it for good.
        await api("/api/feedback/many", { method: "POST", body: { q: ctx.q, photo_ids: ids, verdict: change.pick } });
      }
    } catch (e) { fail(e); }
    if (ctx?.q && change.pick === -1) {
      const before = visible().indexOf(it);
      for (const t of targets) items.splice(items.indexOf(t), 1);
      leftSearch += targets.length;
      chosen.clear();
      idx = Math.max(0, many ? idx - targets.filter((t) => visible().indexOf(t) < idx).length : before);
      toast(`${plural(targets.length, "photo")} removed from “${esc(ctx.q)}”`);
      draw();
      return;
    }
    if (many) { chosen.clear(); draw(); return; }
    // In a filtered view the photo may drop out of the list; otherwise move on to the next.
    const stillShown = visible().includes(it);
    if (advance && stillShown) idx += 1;
    draw();
  };
  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    el.remove();
    document.body.style.overflow = "";
    const p = items.filter((i) => i.pick === 1).length, x = items.filter((i) => i.pick === -1).length;
    if (p || x || leftSearch) toast(`Picked ${p}, rejected ${x + leftSearch}.`, { action: "Show picks", onAction: () => go("#/library?pick=1") });
    if (leftSearch) route();                // the search, without the photos you rejected
  };
  const onKey = (e) => {
    if (e.target.matches("input, textarea, select")) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const acts = {
      Escape: () => { if (chosen.size) { chosen.clear(); draw(); } else close(); }, ArrowRight: () => { idx += 1; draw(); }, ArrowLeft: () => { idx -= 1; draw(); },
      p: () => mark({ pick: 1 }, true), x: () => mark({ pick: -1 }, true), u: () => mark({ pick: 0 }, false),
      c: () => { compare = compare ? 0 : (e.shiftKey ? 4 : 2); draw(); },
      z: () => { faces = !faces; draw(); },
      f: () => { const fs = ["all", "picked", "rejected", "unflagged"]; filter = fs[(fs.indexOf(filter) + 1) % 4]; idx = 0; draw(); },
      "?": () => { $(".cull-keys", el).hidden = !$(".cull-keys", el).hidden; },
    };
    if (/^[0-5]$/.test(key)) acts[key] = () => mark({ rating: Number(key) }, false);
    const fn = acts[key];
    if (fn) { e.preventDefault(); e.stopPropagation(); fn(); }
  };
  document.addEventListener("keydown", onKey, true);
  el.onclick = (e) => {
    const f = e.target.closest("[data-f]")?.dataset.f;
    if (f) { filter = f; idx = 0; draw(); return; }
    const r = e.target.closest("[data-rate]")?.dataset.rate;
    if (r) { const n = Number(r); const t = chosen.size ? null : current(); mark({ rating: t && t.rating === n ? 0 : n }, false); return; }
    const m = e.target.closest("[data-m]")?.dataset.m;
    if (m === "pick") return mark({ pick: 1 }, true);
    if (m === "reject") return mark({ pick: -1 }, true);
    if (m === "clear") return mark({ pick: 0 }, false);
    if (m === "all") { if (chosen.size) chosen.clear(); else visible().forEach((i) => chosen.add(i.id)); draw(); return; }
    const a = e.target.closest("[data-a]")?.dataset.a;
    if (a === "close") close();
    if (a === "compare") { compare = compare ? 0 : 2; draw(); }
    if (a === "faces") { faces = !faces; draw(); }
    if (a === "help") $(".cull-keys", el).hidden = !$(".cull-keys", el).hidden;
  };
  $(".cull-keys", el).hidden = !!store.get("cull-keys-seen", false);
  store.set("cull-keys-seen", true);
  draw();
}

document.addEventListener("keydown", (e) => {
  const typing = e.target.matches("input, textarea, select");
  if (!$("#lightbox").hidden) {
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") step(-1);
    if (e.key === "ArrowRight") step(1);
    return;
  }
  if (e.key === "/" && !typing) {
    e.preventDefault();
    (state.view === "home" ? $(".hero-search input") : $("#top-search-input"))?.focus();
  }
  if (e.key === "Escape" && !typing && state.selection.size) clearSelection();
});

// Search by picture: the camera button, or drop an image anywhere.
const picInput = h('<input type="file" accept="image/*" hidden>');
document.body.append(picInput);
picInput.onchange = () => { searchByPicture(picInput.files[0]); picInput.value = ""; };
$("#pic-search").onclick = () => picInput.click();
let dragDepth = 0;
const dropHint = h('<div class="drop-hint" hidden><div>📷<strong>Drop a picture</strong><span>to find photos that look like it</span></div></div>');
document.body.append(dropHint);
window.addEventListener("dragenter", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { dragDepth++; dropHint.hidden = false; } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; dropHint.hidden = true; } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropHint.hidden = true;
  const f = e.dataTransfer?.files?.[0];
  if (f) searchByPicture(f);
});

window.addEventListener("hashchange", route);
applyTheme(store.get("theme", null));
refreshStatus().then(route);

// Load a photo's critique the first time its panel is opened.
document.addEventListener("toggle", (e) => {
  const det = e.target;
  if (!(det instanceof HTMLDetailsElement) || !det.classList.contains("critique") || !det.open || det.dataset.loaded) return;
  det.dataset.loaded = "1";
  const it = lb.items[lb.idx];
  if (it) loadCritique(det, it);
}, true);

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy-alt]");
  if (!b) return;
  const text = b.closest("div").querySelector(".lb-caption")?.textContent || "";
  navigator.clipboard?.writeText(text).then(() => toast("Alt text copied"), () => toast("Couldn't copy"));
});

// Fill the echoes strip whenever the viewer shows a photo that has some.
new MutationObserver(() => {
  const box = document.querySelector("[data-echoes]:not([data-loaded])");
  if (box) { box.dataset.loaded = "1"; loadEchoThumbs(box); }
}).observe(document.body, { childList: true, subtree: true });

// ------------------------------------------------------------------ help centre (manual in static/manual)
const MANUAL = ["01-getting-started", "02-emotion-movement-search", "03-xmp-and-external-editors",
  "04-studio-and-critique", "05-curation-and-zines", "06-faq"];
const help = { sections: null, el: null };

function mdInline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<kbd>$1</kbd>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, t, href) => href.startsWith("#/")
      ? `<a href="${href}" data-run>${t}</a>` : `<a href="#" data-help="${href.replace(/^#/, "")}">${t}</a>`);
}

// Markdown subset: # / ## headings with {#id}, paragraphs, "- " lists, `code`, **bold**, [links](...).
function parseManual(name, text) {
  const out = [];
  let cur = null, title = name;
  const flush = (buf) => buf.length && cur && (cur.html += buf.splice(0).join(""));
  const buf = [];
  let list = false, para = [];
  const endPara = () => { if (para.length) { buf.push(`<p>${mdInline(para.join(" "))}</p>`); para = []; } };
  const endList = () => { if (list) { buf.push("</ul>"); list = false; } };
  for (const line of text.split("\n")) {
    const hm = line.match(/^(#{1,2}) (.+?)(?: \{#([\w-]+)\})?\s*$/);
    if (hm) {
      endPara(); endList(); flush(buf);
      if (hm[1] === "#") { title = hm[2]; cur = { chapter: name, chapterTitle: title, id: "", title, html: "" }; out.push(cur); continue; }
      cur = { chapter: name, chapterTitle: title, id: hm[3] || hm[2].toLowerCase().replace(/\W+/g, "-"), title: hm[2], html: "" };
      out.push(cur);
      continue;
    }
    if (/^- /.test(line)) { endPara(); if (!list) { buf.push("<ul>"); list = true; } buf.push(`<li>${mdInline(line.slice(2))}</li>`); continue; }
    if (!line.trim()) { endPara(); endList(); continue; }
    if (list && /^\s+/.test(line)) { buf[buf.length - 1] = buf[buf.length - 1].replace(/<\/li>$/, ` ${mdInline(line.trim())}</li>`); continue; }
    endList(); para.push(line.trim());
  }
  endPara(); endList(); flush(buf);
  for (const s of out) s.text = s.html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").toLowerCase() + " " + s.title.toLowerCase();
  return out;
}

async function loadManual() {
  if (!help.sections) {
    const texts = await Promise.all(MANUAL.map((n) => fetch(`/manual/${n}.md`).then((r) => r.text())));
    help.sections = MANUAL.flatMap((n, k) => parseManual(n, texts[k]));
  }
  return help.sections;
}

async function openHelp(target = "") {
  const sections = await loadManual();
  if (!help.el) {
    help.el = h(`<aside class="help-drawer" role="dialog" aria-label="Help">
      <div class="help-head"><strong>Help</strong><input class="input" type="search" placeholder="Search the manual…" aria-label="Search the manual">
        <button class="icon-btn" data-a="close" aria-label="Close help">${I.close}</button></div>
      <div class="help-body"><nav class="help-toc"></nav><article class="help-page"></article></div></aside>`);
    document.body.append(help.el);
    $(".help-toc", help.el).innerHTML = MANUAL.map((n) => {
      const ch = sections.filter((s) => s.chapter === n);
      return `<a href="#" data-help="${n}" class="toc-ch">${esc(ch[0].chapterTitle)}</a>${ch.filter((s) => s.id).map((s) => `<a href="#" data-help="${n}#${s.id}" class="toc-sec">${esc(s.title)}</a>`).join("")}`;
    }).join("");
    $("input", help.el).oninput = (e) => searchHelp(e.target.value);
    help.el.addEventListener("click", (e) => {
      const a = e.target.closest("[data-help]");
      if (a) { e.preventDefault(); showHelp(a.dataset.help); return; }
      if (e.target.closest("[data-run]")) { if (innerWidth < 900) closeHelp(); return; }   // an example search: let the link run it
      if (e.target.closest("[data-a=close]")) closeHelp();
    });
  }
  help.el.hidden = false;
  document.body.classList.add("help-open");
  showHelp(target || MANUAL[0]);
}

function closeHelp() {
  if (help.el) help.el.hidden = true;
  document.body.classList.remove("help-open");
}

function showHelp(target) {
  const [chapter, anchor] = target.split("#");
  const page = $(".help-page", help.el);
  page.innerHTML = help.sections.filter((s) => s.chapter === chapter)
    .map((s) => s.id ? `<section id="help-${s.id}"><h3>${esc(s.title)}</h3>${s.html}</section>` : `<h2>${esc(s.title)}</h2>${s.html}`).join("");
  const at = anchor && page.querySelector(`#help-${CSS.escape(anchor)}`);
  if (at) { at.scrollIntoView({ block: "start" }); at.classList.add("flash"); setTimeout(() => at.classList.remove("flash"), 1200); } else page.scrollTop = 0;
}

function searchHelp(q) {
  const words = q.toLowerCase().split(/\s+/).filter((w) => w.length > 1);
  if (!words.length) return showHelp(MANUAL[0]);
  const hits = help.sections.filter((s) => s.id && words.every((w) => s.text.includes(w)));
  const page = $(".help-page", help.el);
  page.innerHTML = hits.length
    ? `<p class="muted">${plural(hits.length, "section")} about “${esc(q)}”</p>` + hits.map((s) => {
      const i = s.text.indexOf(words[0]);
      const snip = s.text.slice(Math.max(0, i - 60), i + 140);
      return `<a href="#" class="help-hit" data-help="${s.chapter}#${s.id}"><strong>${esc(s.title)}</strong><span class="muted">${esc(s.chapterTitle)}</span><span>…${esc(snip)}…</span></a>`;
    }).join("")
    : `<p class="muted">Nothing in the manual about “${esc(q)}”.</p>`;
}

// A small "?" that opens the manual at the right section, for complex panels.
const helpQ = (target) => `<button type="button" class="help-q" data-help-open="${target}" title="What is this?" aria-label="Help">?</button>`;

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-help-open]");
  if (b) { e.preventDefault(); e.stopPropagation(); openHelp(b.dataset.helpOpen); }
  if (e.target.closest("#help-toggle")) (help.el && !help.el.hidden) ? closeHelp() : openHelp();
}, true);

document.addEventListener("keydown", (e) => {
  const typing = e.target.matches("input, textarea, select");
  if (e.key === "F1" || (e.key === "?" && !typing && !document.querySelector(".cull"))) { e.preventDefault(); openHelp(); }
  else if (e.key === "Escape" && help.el && !help.el.hidden && !typing) closeHelp();
});
