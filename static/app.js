"use strict";
const $ = (id) => document.getElementById(id);
let lastMode = null, lastEventId = null, streaming = false, students = [], liveCount = 0;
let selectedDate = new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD in local time

// ---------------------------------------------------------------- helpers
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return node;
}
const pct = (v) => (v == null ? "" : (v * 100).toFixed(1) + "%");
const timeOf = (s) => (s ? s.split(" ")[1] : "");

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" }, ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function toast(text, level = "info") {
  const t = el("div", { class: `toast ${level}` }, text);
  $("toasts").append(t);
  setTimeout(() => t.remove(), level === "error" ? 8000 : 4500);
}

function emptyRow(tbody, cols, text) {
  tbody.replaceChildren(el("tr", {}, el("td", { colspan: cols, class: "muted" }, text)));
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => showTab(tab.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  for (const n of ["live", "students", "reports"]) $(`tab-${n}`).hidden = n !== name;
  if (name === "reports") loadReports();
  if (name === "students") loadStudents();
}

// ---------------------------------------------------------------- camera stream
function setStream(on) {
  if (on === streaming) return;
  streaming = on;
  const img = $("video");
  if (on) img.src = `/video_feed?t=${Date.now()}`;
  else img.removeAttribute("src");
  img.hidden = !on;
  $("placeholder").hidden = on;
}

// ---------------------------------------------------------------- status polling
const MODE_LABEL = { idle: "Idle", register: "Capturing faces", training: "Training", attendance: "Attendance LIVE" };

function render(status) {
  const mode = status.mode;
  $("modePill").textContent = MODE_LABEL[mode] || mode;
  $("modePill").className = "pill" + (mode === "attendance" ? " live" : mode === "idle" ? "" : " busy");
  $("modelPill").textContent = status.model_ready ? "Model: ready" : "Model: not trained";
  $("modelPill").className = "pill " + (status.model_ready ? "ok" : "bad");
  $("statusMsg").textContent = status.message;

  $("idleActions").hidden = mode !== "idle";
  $("attendanceActions").hidden = mode !== "attendance";
  $("registerActions").hidden = mode !== "register";
  $("trainingActions").hidden = mode !== "training";
  $("liveBadge").hidden = mode !== "attendance";
  setStream(mode === "register" || mode === "attendance");

  const p = status.progress;
  $("progressWrap").hidden = !p;
  if (p) {
    $("progressBar").style.width = `${Math.min(100, (p.done / p.total) * 100)}%`;
    $("progressText").textContent = `${p.done} / ${p.total} images`;
  }

  renderSession(status.session);
  renderEvents(status.events);

  if (lastMode && lastMode !== "idle" && mode === "idle") {
    loadStudents(); loadReports();
  }
  lastMode = mode;
}

function renderSession(s) {
  const info = $("sessionInfo");
  if (!s) {
    if (!info.classList.contains("empty")) {
      info.className = "session-info empty";
      info.textContent = "No attendance session running. Last session's results are in Reports.";
    }
    return;
  }
  const mins = String(Math.floor(s.elapsed / 60)).padStart(2, "0");
  const secs = String(s.elapsed % 60).padStart(2, "0");
  const stat = (value, label) => el("div", { class: "stat" }, el("b", {}, String(value)), el("span", {}, label));
  info.className = "session-info";
  info.replaceChildren(
    stat(s.course, "Course"),
    stat(`${s.present_count} / ${s.enrolled}`, "Present / enrolled"),
    stat(s.started_at, "Started"),
    stat(s.remaining != null ? `${Math.max(0, s.remaining)}s left` : `${mins}:${secs}`, "Elapsed"),
  );
  const tbody = $("liveRows");
  if (!s.present.length) { emptyRow(tbody, 6, "Waiting for recognised faces…"); liveCount = 0; return; }
  if (s.present.length === liveCount) return;
  tbody.replaceChildren(...s.present.map((r, i) =>
    el("tr", { class: i >= liveCount ? "flash" : "" },
      el("td", {}, String(i + 1)), el("td", {}, r.student_id), el("td", {}, r.name),
      el("td", {}, r.course), el("td", {}, r.time), el("td", {}, pct(r.confidence)))));
  liveCount = s.present.length;
}

function renderEvents(events) {
  const list = $("activity");
  const fresh = lastEventId == null ? [] : events.filter((e) => e.id > lastEventId);
  if (lastEventId == null || fresh.length) {
    list.replaceChildren(...events.slice().reverse().map((e) =>
      el("li", { class: e.level }, el("time", {}, e.time), e.text)));
  }
  fresh.forEach((e) => toast(e.text, e.level));
  if (events.length) lastEventId = events[events.length - 1].id;
  else if (lastEventId == null) lastEventId = 0;
}

async function poll() {
  try { render(await api("/api/status")); }
  catch (e) { $("statusMsg").textContent = "Lost connection to the app - is python app.py still running?"; }
  setTimeout(poll, 700);
}

// ---------------------------------------------------------------- students
async function loadStudents() {
  const data = await api("/api/students");
  students = data.students;
  $("studentCount").textContent = students.length;
  $("courseList").replaceChildren(...data.courses.map((c) => el("option", { value: c })));
  const select = $("courseSelect"), current = select.value;
  select.replaceChildren(el("option", { value: "" }, "All courses"),
    ...data.courses.map((c) => el("option", { value: c }, c)));
  select.value = data.courses.includes(current) ? current : "";
  renderStudents();
}

function renderStudents() {
  const q = $("studentSearch").value.trim().toLowerCase();
  const rows = students.filter((s) =>
    !q || [s.student_id, s.name, s.course, s.batch].join(" ").toLowerCase().includes(q));
  const tbody = $("studentRows");
  if (!rows.length) return emptyRow(tbody, 7, students.length ? "No match." : "No students yet - click “Add New Student”.");
  tbody.replaceChildren(...rows.map((s) => el("tr", {},
    el("td", {}, s.student_id), el("td", {}, s.name), el("td", {}, s.course), el("td", {}, s.batch),
    el("td", {}, String(s.image_count)), el("td", {}, s.registered_at.slice(0, 10)),
    el("td", {}, el("button", { class: "btn icon", title: "Delete student and face images",
      onclick: () => deleteStudent(s) }, "🗑")))));
}
$("studentSearch").addEventListener("input", renderStudents);

async function deleteStudent(s) {
  if (!confirm(`Delete ${s.name} (${s.student_id})?\n\nTheir face images are removed and the model is retrained. Past attendance records are kept.`)) return;
  try { await api(`/api/students/${encodeURIComponent(s.student_id)}`, { method: "DELETE" }); loadStudents(); }
  catch (e) { toast(e.message, "error"); }
}

$("btnRetrain").addEventListener("click", async () => {
  try { await api("/api/train", { method: "POST" }); } catch (e) { toast(e.message, "error"); }
});

// ---------------------------------------------------------------- reports
async function loadReports() {
  const { dates } = await api("/api/dates");
  const chips = $("dateChips");
  chips.replaceChildren(...dates.slice(0, 14).map((d) =>
    el("button", { class: "chip" + (d.date === selectedDate ? " active" : ""),
      onclick: () => { selectedDate = d.date; $("reportDate").value = d.date; loadReports(); } },
      `${d.date} · ${d.sessions} session${d.sessions > 1 ? "s" : ""}`)));
  if (!dates.length) chips.append(el("span", { class: "muted" }, "No attendance recorded yet."));
  $("reportDate").value = selectedDate;
  await loadRecords();
}

async function loadRecords() {
  const tbody = $("reportRows");
  try {
    const { records, sessions } = await api(`/api/records?date=${selectedDate}`);
    const present = records.filter((r) => r.status === "Present").length;
    $("reportSummary").textContent = sessions.length
      ? `${selectedDate}: ${sessions.length} session(s) · ${present} present · ${records.length - present} absent`
      : `${selectedDate}: no attendance sessions.`;
    $("btnDownloadDate").disabled = !sessions.length;
    if (!records.length) return emptyRow(tbody, 7, "Nothing recorded for this date.");
    tbody.replaceChildren(...records.map((r) => el("tr", {},
      el("td", {}, `#${r.session_id} ${timeOf(r.started_at)}`), el("td", {}, r.student_id),
      el("td", {}, r.name), el("td", {}, r.course),
      el("td", {}, el("span", { class: `badge ${r.status.toLowerCase()}` }, r.status)),
      el("td", {}, timeOf(r.marked_at)), el("td", {}, pct(r.confidence)))));
  } catch (e) { toast(e.message, "error"); }
}

$("reportDate").addEventListener("change", (e) => { if (e.target.value) { selectedDate = e.target.value; loadReports(); } });
$("btnDownloadDate").addEventListener("click", () => { window.location = `/download?date=${selectedDate}`; });
$("btnDownloadAll").addEventListener("click", () => { window.location = "/download?date=all"; });
$("btnDownload").addEventListener("click", () => showTab("reports"));

// ---------------------------------------------------------------- dialogs
document.querySelectorAll("[data-close]").forEach((b) =>
  b.addEventListener("click", () => b.closest("dialog").close()));

$("btnAdd").addEventListener("click", () => {
  $("addForm").reset(); $("addError").hidden = true; $("addDialog").showModal();
});
$("addForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target));
  try {
    await api("/api/students", { method: "POST", body });
    $("addDialog").close(); showTab("live");
  } catch (err) { $("addError").textContent = err.message; $("addError").hidden = false; }
});

$("btnStart").addEventListener("click", async () => {
  await loadStudents();
  if (!students.length) return toast("Add at least one student first.", "warning");
  $("startError").hidden = true; $("startDialog").showModal();
});
$("startForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target));
  try {
    liveCount = 0;
    await api("/api/attendance/start", { method: "POST", body });
    $("startDialog").close(); showTab("live");
  } catch (err) { $("startError").textContent = err.message; $("startError").hidden = false; }
});

$("btnStop").addEventListener("click", () => api("/api/stop", { method: "POST", body: {} }));
$("btnFinish").addEventListener("click", () => api("/api/stop", { method: "POST", body: {} }));
$("btnCancel").addEventListener("click", () => {
  if (confirm("Cancel registration? Captured images will be discarded.")) api("/api/stop", { method: "POST", body: { cancel: true } });
});

// ---------------------------------------------------------------- start
loadStudents();
poll();
