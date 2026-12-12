"use strict";
const $ = (id) => document.getElementById(id);
const FPS = 10, JPEG_QUALITY = 0.7, SIDE = 320, LIVE_HISTORY = 30;
const EMOJI = {
  happy: "😄", sad: "😢", neutral: "😐", angry: "😠", surprise: "😮", disgust: "🤢", fear: "😨",
  calm: "😌", contempt: "😒", anxiety: "😰", helplessness: "😩", disappointment: "😞",
};
const NO_EXPLAIN = "Explanations are available for the main model only.";
let stream = null, socket = null, timer = null, file = null;
let models = {}, model = { id: "main", explain: true };

/* ---------- helpers ---------- */
const color = (cls) => `var(--${cls}, var(--neutral))`;
function setStatus(text, kind = "") {
  $("status").textContent = text;
  $("status").parentElement.classList.toggle("err", kind === "err");
  $("status-dot").className = "sdot" + (kind ? ` ${kind}` : "");
}

/* ---------- current emotion card ---------- */
function renderEmotion(probs, label, meta) {
  $("emoji").textContent = EMOJI[label] || "·";
  $("emotion-label").textContent = label;
  $("emotion-label").style.color = color(label);
  $("emotion-meta").textContent = meta;
  const bars = $("bars");
  bars.replaceChildren();
  for (const [name, p] of Object.entries(probs).sort((a, b) => b[1] - a[1])) {
    const li = document.createElement("li");
    const pct = Math.round(p * 100);
    const n = document.createElement("span"); n.textContent = name; n.title = name;
    const bar = document.createElement("span"); bar.className = "bar"; bar.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span"); fill.style.width = `${pct}%`; fill.style.background = color(name);
    bar.append(fill);
    const v = document.createElement("span"); v.className = "pct"; v.textContent = `${pct}%`;
    li.append(n, bar, v);
    li.setAttribute("aria-label", `${name} ${pct} percent`);
    bars.append(li);
  }
}

/* ---------- expression timeline ---------- */
function legend(classes) {
  const ul = $("legend"); ul.replaceChildren();
  for (const c of classes) { const li = document.createElement("li"); li.textContent = c; li.style.setProperty("--c", color(c)); ul.append(li); }
}
function segmentButton(seg, text) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = EMOJI[seg.label] || "·";
  b.style.setProperty("--c", color(seg.label));
  b.setAttribute("aria-pressed", "false");
  b.setAttribute("aria-label", `${text}: ${seg.label} ${Math.round(100 * seg.probs[seg.label])} percent`);
  b.title = `${text} · ${seg.label}`;
  b.addEventListener("click", () => {
    for (const x of $("timeline").children) x.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-pressed", "true");
    renderEmotion(seg.probs, seg.label, `${text} · ${Math.round(100 * seg.probs[seg.label])}% confidence`);
  });
  return b;
}
function pushLive(out) {
  const tl = $("timeline");
  tl.append(segmentButton(out, new Date().toLocaleTimeString()));
  while (tl.children.length > LIVE_HISTORY) tl.firstChild.remove();
  tl.scrollLeft = tl.scrollWidth;
}
function showVideoTimeline(out) {
  const tl = $("timeline"); tl.replaceChildren();
  for (const s of out.timeline || []) tl.append(segmentButton(s, `${s.start.toFixed(1)}–${s.end.toFixed(1)} s`));
  if (out.overall) {
    $("overall").hidden = false;
    $("overall").textContent = `${EMOJI[out.overall.label] || ""} Overall: ${out.overall.label}`;
  }
  $("timeline-meta").textContent = `${(out.timeline || []).length} segments of about 2 s · select a segment to see its scores`;
}

/* ---------- why this prediction ---------- */
function renderExplain(ex) {
  const target = $("explain");
  target.replaceChildren();
  const left = document.createElement("div");
  const img = document.createElement("img");
  img.src = ex.image;
  img.alt = `Heatmap on the face, apex frame ${ex.apex_frame}; outlined: the most attended face regions`;
  const cap = document.createElement("p"); cap.className = "note";
  const toggle = document.createElement("button"); toggle.type = "button"; toggle.className = "secondary";
  let full = false;
  const caption = () => {
    cap.textContent = full
      ? "Full heatmap, including the attention outside the face."
      : ex.on_face_share === null
        ? "Full heatmap (no face landmarks found, so nothing is hidden)."
        : `Heat shown on the face only. ${Math.round(100 * (1 - ex.on_face_share))}% of the model's attention fell outside the face and is hidden here.`;
    toggle.textContent = full ? "Show face only" : "Show full heatmap";
  };
  toggle.addEventListener("click", () => { full = !full; img.src = full ? ex.image_full : ex.image; caption(); });
  caption();
  left.append(img, cap);
  if (ex.on_face_share !== null) left.append(toggle);

  const right = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = `Why "${ex.label}" (${Math.round(ex.probability * 100)}%)?`;
  const p1 = document.createElement("p");
  p1.textContent = ex.face_found
    ? `Face regions the model attended to most (${Math.round(100 * ex.on_face_share)}% of its attention fell on the face):`
    : "No face landmarks found; region analysis is not available for this clip.";
  const list = document.createElement("ul");
  for (const r of ex.top_regions) {
    const li = document.createElement("li");
    li.textContent = `${r.name}: ${r.attention}× the face average. Movements in this region: `;
    for (const a of r.aus) {
      const tag = document.createElement("span");
      tag.className = "tag" + (a.in_prototype ? " match" : "");
      tag.textContent = `${a.au} ${a.name}` + (a.in_prototype ? ` (typical of ${ex.label})` : "");
      li.append(tag);
    }
    list.append(li);
  }
  const p2 = document.createElement("p");
  const proto = ex.prototype_aus.map((a) => `${a.au} ${a.name}`).join(", ");
  p2.textContent = proto
    ? `FACS prototype of ${ex.label}: ${proto}.` + (ex.facs_alignment !== null ? ` Attention on these regions: ${ex.facs_alignment}× chance.` : "")
    : `${ex.label} has no FACS prototype action units.`;
  const lbl = document.createElement("p"); lbl.className = "small"; lbl.textContent = `Frame importance (most important: frame ${ex.apex_frame})`;
  const fr = document.createElement("div"); fr.className = "frames";
  fr.setAttribute("aria-label", `Importance of each of ${ex.timeline.length} frames; most important: frame ${ex.apex_frame}`);
  const max = Math.max(...ex.timeline, 1e-6);
  ex.timeline.forEach((v, i) => {
    const bar = document.createElement("span");
    bar.style.height = `${Math.max(5, (100 * v) / max)}%`;
    if (i + 1 === ex.apex_frame) bar.className = "apex";
    fr.append(bar);
  });
  const note = document.createElement("p"); note.className = "note"; note.textContent = ex.note;
  right.append(h, p1, list, p2, lbl, fr, note);
  target.append(left, right);
}

/* ---------- tabs ---------- */
function selectTab(which) {
  for (const t of ["camera", "file"]) {
    const on = t === which;
    $(`tab-${t}`).setAttribute("aria-selected", on);
    $(`tab-${t}`).tabIndex = on ? 0 : -1;
    $(`pane-${t}`).hidden = !on;
  }
  $("explain-live").hidden = which !== "camera";
}

/* ---------- model choice ---------- */
function modelNote(m) {
  if (m.id === "main") return "AU-MambaFER v2 trained on DFEW fold 1. Supports “Why this prediction?”.";
  const pick = m.selection === "test"
    ? "epoch picked on the test set (v1 protocol), so these numbers are optimistic"
    : "epoch picked on validation, test set used once";
  return `AU-MambaFER v1, ${m.run}. Test UAR ${m.test_uar.toFixed(2)} / WAR ${m.test_war.toFixed(2)}; ${pick}. ` +
    `${m.classes.length} classes. No explanation for this model.`;
}
function chooseModel(id) {
  model = models[id] || model;
  $("model-note").textContent = modelNote(model);
  legend(model.classes);
  $("want-explain").disabled = !model.explain;
  $("want-explain").checked = model.explain;
  $("explain-hint").hidden = !model.explain;
  $("explain").textContent = model.explain ? "" : NO_EXPLAIN;
  $("bars").replaceChildren(); $("emoji").textContent = "·"; $("emotion-label").textContent = "Waiting for a clip";
  $("emotion-meta").textContent = ""; $("emotion-label").style.color = "";
  $("timeline").replaceChildren(); $("overall").hidden = true;
  if (stream) connect();
}
$("model").addEventListener("change", (e) => chooseModel(e.target.value));
$("tab-camera").addEventListener("click", () => selectTab("camera"));
$("tab-file").addEventListener("click", () => { stopCamera(); selectTab("file"); });
$("tab-camera").addEventListener("keydown", (e) => { if (e.key === "ArrowRight") { $("tab-file").focus(); $("tab-file").click(); } });
$("tab-file").addEventListener("keydown", (e) => { if (e.key === "ArrowLeft") { $("tab-camera").focus(); $("tab-camera").click(); } });

/* ---------- camera ---------- */
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("This browser cannot open the camera here (HTTPS is required). Use the File tab.", "err");
    return selectTab("file");
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 } }, audio: false });
  } catch (e) {
    setStatus(e.name === "NotAllowedError" ? "Camera permission was denied. You can use the File tab instead." : "The camera could not be opened. You can use the File tab instead.", "err");
    return selectTab("file");
  }
  $("video").srcObject = stream;
  $("stage").classList.add("on");
  $("cam-start").disabled = true; $("cam-stop").disabled = false;
  $("timeline").replaceChildren(); $("overall").hidden = true;
  $("timeline-meta").textContent = `Latest ${LIVE_HISTORY} predictions, newest on the right · select one to see its scores`;
  connect();
}
function connect() {
  clearInterval(timer);
  socket?.close();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const s = new WebSocket(`${proto}://${location.host}/ws?model=${encodeURIComponent(model.id)}`);
  socket = s;
  s.binaryType = "arraybuffer";
  $("explain-live").disabled = true;
  setStatus("Connecting…", "ok");
  s.onopen = () => { setStatus("Collecting frames…", "ok"); timer = setInterval(sendFrame, 1000 / FPS); };
  s.onmessage = (ev) => {
    if (s !== socket) return;
    const msg = JSON.parse(ev.data);
    if (msg.loading) setStatus("Loading the selected model (a few seconds)…", "ok");
    else if (msg.error) setStatus(`Server: ${msg.error}`, "err");
    else if (msg.buffering !== undefined) setStatus(`Collecting frames ${msg.buffering} of ${msg.of}…`, "ok");
    else if (msg.explain) { renderExplain(msg.explain); $("explain-live").disabled = false; }
    else if (msg.explain_error) { $("explain").textContent = msg.explain_error; $("explain-live").disabled = false; }
    else {
      setStatus(`Live · updated ${new Date().toLocaleTimeString()} (${msg.latency_ms} ms)`, "ok");
      renderEmotion(msg.probs, msg.label, `${Math.round(100 * msg.probs[msg.label])}% confidence` + (msg.face_found ? "" : " · no face found, centre used"));
      pushLive(msg);
      $("explain-live").disabled = !model.explain;
    }
  };
  s.onclose = (ev) => {
    if (s !== socket) return;
    clearInterval(timer);
    if (stream) setStatus(ev.reason || "Connection closed.", ev.reason ? "err" : "");
  };
  s.onerror = () => { if (s === socket) setStatus("Connection error.", "err"); };
}
const canvas = document.createElement("canvas");
function sendFrame() {
  const v = $("video");
  if (!socket || socket.readyState !== WebSocket.OPEN || !v.videoWidth || socket.bufferedAmount > 1e6) return;
  const scale = SIDE / Math.max(v.videoWidth, v.videoHeight);
  canvas.width = Math.round(v.videoWidth * scale); canvas.height = Math.round(v.videoHeight * scale);
  canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((b) => b && socket?.readyState === WebSocket.OPEN && socket.send(b), "image/jpeg", JPEG_QUALITY);
}
function stopCamera() {
  clearInterval(timer);
  socket?.close(); socket = null;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  $("stage").classList.remove("on");
  $("cam-start").disabled = false; $("cam-stop").disabled = true; $("explain-live").disabled = true;
}
$("cam-start").addEventListener("click", startCamera);
$("cam-stop").addEventListener("click", () => { stopCamera(); setStatus("Camera stopped.", "ok"); });
$("explain-live").addEventListener("click", () => {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  $("explain-live").disabled = true;
  $("explain").textContent = "Computing the explanation…";
  socket.send("explain");
});

/* ---------- file ---------- */
function setFile(f) {
  file = f || null;
  $("run").disabled = !file;
  $("drop").classList.toggle("has-file", !!file);
  $("drop-text").textContent = file ? `${file.name} · ${(file.size / 1e6).toFixed(1)} MB` : "Choose or drop a short video with one face (up to 30 MB)";
}
$("file").addEventListener("change", () => setFile($("file").files[0]));
for (const ev of ["dragenter", "dragover"]) $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.add("over"); });
for (const ev of ["dragleave", "drop"]) $("drop").addEventListener(ev, () => $("drop").classList.remove("over"));
$("drop").addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
$("run").addEventListener("click", async () => {
  if (!file) return;
  if (file.size > 30e6) return setStatus("The file is larger than 30 MB.", "err");
  $("run").disabled = true;
  setStatus(model.id === "main" ? "Uploading and predicting…" : "Uploading, loading the model if needed, and predicting…", "ok");
  $("explain").textContent = model.explain ? "" : NO_EXPLAIN;
  try {
    const body = new FormData(); body.append("file", file);
    const explain = model.explain && $("want-explain").checked ? "&explain=true" : "";
    const r = await fetch(`/predict-video?timeline=true${explain}&model=${encodeURIComponent(model.id)}`, { method: "POST", body });
    const out = await r.json();
    if (!r.ok) throw new Error(out.detail || r.statusText);
    setStatus("Done.", "ok");
    renderEmotion(out.probs, out.label, `whole clip · ${Math.round(100 * out.probs[out.label])}% confidence` + (out.face_found ? "" : " · no face found, centre used"));
    showVideoTimeline(out);
    if (out.explain) renderExplain(out.explain);
    else if (out.explain_error) $("explain").textContent = out.explain_error;
  } catch (e) {
    setStatus(`Prediction failed: ${e.message}`, "err");
  } finally { $("run").disabled = !file; }
});

/* ---------- start ---------- */
$("accept").addEventListener("click", () => {
  $("consent").hidden = true;
  $("workspace").hidden = false;
  $("tab-camera").focus();
});
fetch("/health").then((r) => r.json()).then((h) => {
  legend(h.classes);
  models.main = { id: "main", explain: true, classes: h.classes };
  setStatus(h.model_loaded ? "Model ready" : "Model not loaded", h.model_loaded ? "ok" : "err");
  return fetch("/models").then((r) => (r.ok ? r.json() : { models: [] }));
}).then((list) => {
  if (!list) return;
  const sel = $("model"); sel.replaceChildren();
  for (const m of list.models) {
    models[m.id] = m;
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = m.label;  // the numbers are in the note below, so the label fits a phone
    sel.append(o);
  }
  sel.disabled = list.models.length < 2;
  model = models.main;
}).catch(() => setStatus("Server unreachable", "err"));

/* ---------- installable app (PWA) ---------- */
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
window.addEventListener("offline", () => setStatus("Offline: predictions need an internet connection.", "err"));
window.addEventListener("online", () => setStatus("Back online.", "ok"));
