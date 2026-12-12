// Backend endpoint (served by api.py, same origin)
const API_URL = location.port === "8000" ? "/api/predict" : "http://127.0.0.1:8000/api/predict";
const $ = id => document.getElementById(id);

const NUM = ["Age","RestingBP","Cholesterol","MaxHR","Oldpeak"];
const SEL = ["ChestPainType","RestingECG","ST_Slope"];
const TOG = ["Sex","FastingBS","ExerciseAngina"];
const SAMPLE = {Age:54,Sex:"M",ChestPainType:"ASY",RestingBP:140,Cholesterol:0,FastingBS:"0",
  RestingECG:"Normal",MaxHR:150,ExerciseAngina:"Y",Oldpeak:1.2,ST_Slope:"Flat"};
let csvRows = [];

// ---------- form helpers ----------
const togEl = n => document.querySelector(`.toggle[data-name="${n}"]`);
function setToggle(n, v){ togEl(n).querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === String(v))); }
function getToggle(n){ const b = togEl(n).querySelector(".on"); return b ? b.dataset.v : ""; }
TOG.forEach(n => togEl(n).addEventListener("click", e => { const b = e.target.closest("button"); if (b) setToggle(n, b.dataset.v); }));

function setForm(d){
  NUM.forEach(k => $(k).value = d[k] ?? "");
  SEL.forEach(k => $(k).value = d[k] ?? "");
  TOG.forEach(k => setToggle(k, d[k] ?? ""));
}
const clearForm = () => setForm({});
function readForm(){
  const o = {};
  NUM.forEach(k => o[k] = $(k).value === "" ? null : +$(k).value);
  SEL.forEach(k => o[k] = $(k).value || null);
  TOG.forEach(k => o[k] = getToggle(k) || null);
  return o;
}

// ---------- CSV ----------
const HEADERS = {Age:["age"],Sex:["sex"],ChestPainType:["chestpaintype","cp"],RestingBP:["restingbp","restbp","trestbps"],
  Cholesterol:["cholesterol","chol"],FastingBS:["fastingbs","fbs"],RestingECG:["restingecg","restecg"],
  MaxHR:["maxhr","thalach"],ExerciseAngina:["exerciseangina","exang"],Oldpeak:["oldpeak"],ST_Slope:["stslope","slope"]};
const OPTS = {ChestPainType:["TA","ATA","NAP","ASY"],RestingECG:["Normal","ST","LVH"],ST_Slope:["Up","Flat","Down"]};
const YN = {m:"M",male:"M",1:"M",f:"F",female:"F",0:"F"};
function clean(k, raw){
  const v = String(raw ?? "").trim(); if (v === "") return "";
  if (NUM.includes(k)) return isNaN(+v) ? "" : +v;
  if (k === "Sex") return YN[v.toLowerCase()] ?? "";
  if (k === "FastingBS") return {0:"0",1:"1",n:"0",no:"0",y:"1",yes:"1"}[v.toLowerCase()] ?? "";
  if (k === "ExerciseAngina") return {0:"N",1:"Y",n:"N",no:"N",y:"Y",yes:"Y"}[v.toLowerCase()] ?? "";
  if (/^\d+$/.test(v)) return OPTS[k][+v] ?? "";   // numeric codes, e.g. cp = 0..3
  return OPTS[k].find(o => o.toLowerCase() === v.toLowerCase()) ?? "";
}

// ---------- synthetic fill for empty CSV fields (single-patient view only) ----------
const rnd = (a, b) => Math.floor(Math.random() * (b - a + 1)) + a;
const pick = arr => arr[Math.floor(Math.random() * arr.length)];
const SYNTH = {
  Age: () => rnd(35, 75),
  Sex: () => pick(["M", "F"]),
  ChestPainType: () => pick(OPTS.ChestPainType),
  RestingBP: () => rnd(100, 170),
  Cholesterol: () => rnd(150, 320),
  FastingBS: () => pick(["0", "0", "0", "1"]),
  RestingECG: () => pick(OPTS.RestingECG),
  MaxHR: () => rnd(100, 185),
  ExerciseAngina: () => pick(["N", "N", "Y"]),
  Oldpeak: () => rnd(0, 30) / 10,
  ST_Slope: () => pick(OPTS.ST_Slope)
};
const fieldEl = k => TOG.includes(k) ? togEl(k) : $(k);
function clearSynth(k){ if (k) fieldEl(k).classList.remove("synth"); else Object.keys(SYNTH).forEach(clearSynth); }

// load one CSV row into the form, filling any empty field with synthetic data
function loadRow(row){
  clearSynth();
  const filled = [], r = { ...row };
  Object.keys(SYNTH).forEach(k => { if (r[k] === "" || r[k] == null) { r[k] = SYNTH[k](); filled.push(k); } });
  setForm(r);
  filled.forEach(k => fieldEl(k).classList.add("synth"));
  const note = $("synth-note");
  note.hidden = !filled.length;
  note.textContent = filled.length
    ? `Filled ${filled.length} empty field(s) with synthetic values (highlighted): ${filled.join(", ")}. Edit them before relying on the result.`
    : "";
}
// editing a highlighted field turns it into a real value
NUM.concat(SEL).forEach(k => ["input", "change"].forEach(ev => $(k).addEventListener(ev, () => clearSynth(k))));
TOG.forEach(k => togEl(k).addEventListener("click", () => clearSynth(k)));

function parseCsv(text){
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) throw new Error("The CSV needs a header row and at least one patient row.");
  const head = lines[0].split(",").map(h => h.trim().toLowerCase().replace(/[^a-z]/g,""));
  const idx = {}; Object.keys(HEADERS).forEach(k => idx[k] = head.findIndex(h => HEADERS[k].includes(h)));
  const missing = Object.keys(idx).filter(k => idx[k] < 0);
  if (missing.length) throw new Error("Missing columns: " + missing.join(", "));
  return lines.slice(1).map(l => { const c = l.split(","); const r = {}; Object.keys(idx).forEach(k => r[k] = clean(k, c[idx[k]])); return r; });
}
$("csv-btn").onclick = () => $("csv-input").click();
$("csv-input").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  hideError();
  try { csvRows = parseCsv(await f.text()); }
  catch (err) { removeCsv(); return showError(err.message); }
  $("csv-name").textContent = f.name;
  $("csv-file").hidden = false;
  const sel = $("csv-row");
  sel.innerHTML = csvRows.map((_, i) => `<option value="${i}">Row ${i + 1} of ${csvRows.length}</option>`).join("");
  $("csv-row-wrap").hidden = csvRows.length < 2;
  loadRow(csvRows[0]); resetResults();
  buildReport(csvRows, f.name);          // cohort PDF for all patients
};
$("csv-row").onchange = e => { loadRow(csvRows[+e.target.value]); resetResults(); };
$("csv-remove").onclick = removeCsv;
function removeCsv(){
  csvRows = []; $("csv-input").value = "";
  $("csv-file").hidden = true; $("csv-row-wrap").hidden = true; $("csv-name").textContent = "";
  clearSynth(); $("synth-note").hidden = true;
  clearReport();
  clearForm(); resetResults(); hideError();
}

// POST patients to the API and return parsed JSON, with a readable error if the reply is not JSON
async function postPatients(patients){
  const res = await fetch(API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patients })
  });
  const text = await res.text();
  let out;
  try { out = JSON.parse(text); }
  catch { throw new Error(`Server returned ${res.status}, not JSON: ${text.slice(0, 150)}`); }
  if (!res.ok) throw new Error(out.error || "Server returned " + res.status);
  return out;
}

// ---------- predict (single patient) ----------
const CP_MAP = { TA: 0, ATA: 1, NAP: 2, ASY: 3 };
const ECG_MAP = { Normal: 0, ST: 1, LVH: 2 };
const SLOPE_MAP = { Up: 0, Flat: 1, Down: 2 };

// form values -> the numeric codes the API expects
function toApiPatient(d){
  return {
    age: d.Age,
    sex: d.Sex === "M" ? 1 : 0,
    cp: CP_MAP[d.ChestPainType],
    trestbps: d.RestingBP,
    chol: d.Cholesterol,
    fbs: d.FastingBS === "1" ? 1 : 0,
    restecg: ECG_MAP[d.RestingECG],
    thalach: d.MaxHR,
    exang: d.ExerciseAngina === "Y" ? 1 : 0,
    oldpeak: d.Oldpeak,
    slope: SLOPE_MAP[d.ST_Slope]
  };
}

$("risk-form").addEventListener("submit", async e => {
  e.preventDefault(); hideError();
  const data = readForm();
  const empty = Object.keys(data).filter(k => data[k] === null);
  if (empty.length) return showError("Fill in every field first, or load a CSV file. Missing: " + empty.join(", "));
  const btn = $("calc-btn"); btn.disabled = true; btn.textContent = "Calculating…";
  try {
    const out = await postPatients([toApiPatient(data)]);
    render(out.results[0]);   // API returns { results: [ {risk, contributions, models} ] }
  } catch (err) { showError("Could not calculate the risk. " + err.message); }
  finally { btn.disabled = false; btn.textContent = "Calculate risk"; }
});

// ---------- cohort report (PDF for all patients in the CSV) ----------
const BATCH = 500;                                   // API accepts at most 1000 per request
const bandOf = r => r < .33 ? "Low" : r < .66 ? "Moderate" : "High";
const BAND_RGB = { Low: [42,157,143], Moderate: [233,162,59], High: [214,69,69] };
const isComplete = r => Object.keys(SYNTH).every(k => r[k] !== "" && r[k] != null);
let reportUrl = null, reportJob = 0;

function clearReport(){
  reportJob++;                                       // cancels any report still being built
  if (reportUrl) URL.revokeObjectURL(reportUrl);
  reportUrl = null;
  $("report-frame").removeAttribute("src");
  $("report-download").hidden = true;
  $("report-card").hidden = true;
}

// score every complete row; incomplete rows are skipped, never filled with synthetic data
async function scoreRows(rows){
  const ok = rows.map((r, i) => ({ r, n: i + 1 })).filter(x => isComplete(x.r));
  const scored = [];
  for (let i = 0; i < ok.length; i += BATCH){
    const chunk = ok.slice(i, i + BATCH);
    const out = await postPatients(chunk.map(x => toApiPatient(x.r)));
    out.results.forEach((o, j) => scored.push({ ...chunk[j], risk: o.risk, contrib: o.contributions }));
  }
  return { scored, skipped: rows.length - ok.length };
}

// one patient's "what pushed the risk up or down" chart, drawn as vectors (same logic as the web chart)
function drawPatientCard(doc, s, x0, y0, w, h){
  const band = bandOf(s.risk), rgb = BAND_RGB[band];
  doc.setDrawColor(223, 230, 236); doc.setLineWidth(0.2);
  doc.roundedRect(x0, y0, w, h, 2, 2, "S");

  // header: patient number, risk, band bar
  doc.setFont("helvetica", "bold"); doc.setFontSize(9); doc.setTextColor(11, 60, 93);
  doc.text(`Patient #${s.n}`, x0 + 3, y0 + 6);
  doc.setTextColor(...rgb);
  doc.text(`${Math.round(s.risk * 100)}% - ${band}`, x0 + w - 3, y0 + 6, { align: "right" });
  doc.setFillColor(232, 237, 241); doc.rect(x0 + 3, y0 + 8.5, w - 6, 1.5, "F");
  doc.setFillColor(...rgb); doc.rect(x0 + 3, y0 + 8.5, (w - 6) * s.risk, 1.5, "F");

  // scale (same idea as the web chart, with headroom on both sides)
  const items = [...s.contrib].sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const vals = items.map(i => i.value);
  const min = Math.min(-0.5, ...vals) * 1.25, max = Math.max(1, ...vals) * 1.25, range = max - min;
  const labW = 30, valW = 9;
  const nameX = x0 + 3 + labW - 1;
  const tx = x0 + 3 + labW, tw = w - 6 - labW - valW - 2;
  const zx = tx + (-min / range) * tw;
  const top = y0 + 13, rowH = 6.2;

  doc.setDrawColor(184, 196, 206); doc.setLineWidth(0.2);
  doc.line(zx, top - 1, zx, top + items.length * rowH);

  items.forEach((it, k) => {
    const ry = top + k * rowH, up = it.value > 0;
    doc.setFont("helvetica", "bold"); doc.setFontSize(6.5); doc.setTextColor(22, 50, 74);
    doc.text(String(it.feature), nameX, ry + 2.6, { align: "right" });
    doc.setFont("helvetica", "normal"); doc.setFontSize(5); doc.setTextColor(107, 127, 144);
    doc.text(String(it.detail || ""), nameX, ry + 5, { align: "right" });
    const bw = Math.abs(it.value) / range * tw;
    const bc = up ? [214, 69, 69] : [58, 124, 165];
    if (bw > 0){ doc.setFillColor(...bc); doc.rect(up ? zx : zx - bw, ry + 0.8, bw, 3.6, "F"); }
    doc.setFont("helvetica", "bold"); doc.setFontSize(6.5); doc.setTextColor(...bc);
    doc.text((it.value >= 0 ? "+" : "") + it.value.toFixed(2), x0 + w - 3, ry + 3.4, { align: "right" });
  });

  doc.setFont("helvetica", "normal"); doc.setFontSize(5.5); doc.setTextColor(107, 127, 144);
  doc.text("lowers risk", tx, y0 + h - 2.5);
  doc.text("raises risk", tx + tw, y0 + h - 2.5, { align: "right" });
}

function makePdf(scored, skipped, fileName){
  if (!window.jspdf) throw new Error("The PDF library did not load. Check your internet connection and refresh.");
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF({ unit: "mm", format: "a4", compress: true });
  const W = 210, M = 15, CW = W - 2 * M;
  const n = scored.length;
  const counts = { Low: 0, Moderate: 0, High: 0 };
  scored.forEach(s => counts[bandOf(s.risk)]++);
  const mean = scored.reduce((a, s) => a + s.risk, 0) / n;
  const sorted = [...scored].sort((a, b) => b.risk - a.risk);

  // header
  doc.setFont("helvetica", "bold"); doc.setFontSize(18); doc.setTextColor(11, 60, 93);
  doc.text("CardioAudit - Cohort risk report", M, 20);
  doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(107, 127, 144);
  doc.text(`File: ${fileName}   |   Generated: ${new Date().toLocaleString()}   |   Model: logistic regression`, M, 26);

  // summary boxes
  const boxes = [
    ["Patients scored", String(n), [11, 60, 93]],
    ["Low risk", `${counts.Low} (${Math.round(counts.Low / n * 100)}%)`, BAND_RGB.Low],
    ["Moderate risk", `${counts.Moderate} (${Math.round(counts.Moderate / n * 100)}%)`, BAND_RGB.Moderate],
    ["High risk", `${counts.High} (${Math.round(counts.High / n * 100)}%)`, BAND_RGB.High]
  ];
  const bw4 = (CW - 3 * 4) / 4;
  boxes.forEach(([label, value, rgb], i) => {
    const x = M + i * (bw4 + 4);
    doc.setFillColor(243, 246, 249); doc.roundedRect(x, 32, bw4, 20, 2, 2, "F");
    doc.setFont("helvetica", "normal"); doc.setFontSize(8); doc.setTextColor(107, 127, 144);
    doc.text(label, x + 4, 39);
    doc.setFont("helvetica", "bold"); doc.setFontSize(13); doc.setTextColor(...rgb);
    doc.text(value, x + 4, 47);
  });
  doc.setFont("helvetica", "normal"); doc.setFontSize(9); doc.setTextColor(22, 50, 74);
  doc.text(`Mean estimated risk: ${(mean * 100).toFixed(1)}%`, M, 58);

  // chart 1: distribution of estimated risk
  const cx = M + 8, cw = CW - 8, ch = 45;
  let cy = 74;
  doc.setFont("helvetica", "bold"); doc.setFontSize(11); doc.setTextColor(11, 60, 93);
  doc.text("Distribution of estimated risk", M, cy - 8);
  const bins = Array(10).fill(0);
  scored.forEach(s => bins[Math.min(9, Math.floor(s.risk * 10))]++);
  const maxB = Math.max(...bins);
  doc.setDrawColor(184, 196, 206); doc.setLineWidth(0.2);
  doc.line(cx, cy + ch, cx + cw, cy + ch); doc.line(cx, cy, cx, cy + ch);
  doc.setFont("helvetica", "normal"); doc.setFontSize(7);
  bins.forEach((b, i) => {
    const bw = cw / 10, bh = ch * b / maxB;
    doc.setFillColor(58, 124, 165);
    doc.rect(cx + i * bw + 1, cy + ch - bh, bw - 2, bh, "F");
    doc.setTextColor(22, 50, 74);
    doc.text(String(b), cx + i * bw + bw / 2, cy + ch - bh - 1, { align: "center" });
    doc.setTextColor(107, 127, 144);
    doc.text(`${i * 10}-${i * 10 + 10}%`, cx + i * bw + bw / 2, cy + ch + 4, { align: "center" });
  });
  doc.text("Number of patients", M, cy + ch / 2, { angle: 90 });

  // chart 2: every patient, ranked by risk
  cy = 148;
  doc.setFont("helvetica", "bold"); doc.setFontSize(11); doc.setTextColor(11, 60, 93);
  doc.text("Estimated risk of every patient (ranked, highest first)", M, cy - 8);
  doc.setDrawColor(184, 196, 206);
  doc.line(cx, cy + ch, cx + cw, cy + ch); doc.line(cx, cy, cx, cy + ch);
  const pw = cw / n;
  sorted.forEach((s, i) => {
    const bh = ch * s.risk;
    doc.setFillColor(...BAND_RGB[bandOf(s.risk)]);
    doc.rect(cx + i * pw, cy + ch - bh, Math.max(pw, 0.12), bh, "F");
  });
  doc.setDrawColor(90, 90, 90); doc.setLineDashPattern([1, 1], 0);
  [.33, .66].forEach(t => doc.line(cx, cy + ch - ch * t, cx + cw, cy + ch - ch * t));
  doc.setLineDashPattern([], 0);
  doc.setFont("helvetica", "normal"); doc.setFontSize(7); doc.setTextColor(107, 127, 144);
  [[0, "0%"], [.33, "33%"], [.66, "66%"], [1, "100%"]].forEach(([t, lab]) =>
    doc.text(lab, cx - 1.5, cy + ch - ch * t + 1, { align: "right" }));
  doc.text(`Patients ranked by risk (1 to ${n})`, cx + cw / 2, cy + ch + 5, { align: "center" });
  // legend
  let lx = cx;
  ["Low", "Moderate", "High"].forEach(b => {
    doc.setFillColor(...BAND_RGB[b]); doc.rect(lx, cy + ch + 9, 3, 3, "F");
    doc.setTextColor(22, 50, 74); doc.text(b, lx + 5, cy + ch + 11.5); lx += 28;
  });

  // notes
  doc.setFontSize(8); doc.setTextColor(107, 127, 144);
  const notes = [];
  if (skipped) notes.push(`${skipped} row(s) were skipped because at least one field was empty.`);
  notes.push("Estimated chance of heart disease from the model's own patterns. It is a research output, not a diagnosis.");
  doc.text(doc.splitTextToSize(notes.join(" "), CW), M, 262);

  // page 2: highest-risk patients
  doc.addPage();
  doc.setFont("helvetica", "bold"); doc.setFontSize(13); doc.setTextColor(11, 60, 93);
  doc.text("Highest-risk patients (top 25)", M, 20);
  const cols = [["CSV row", M], ["Age", M + 22], ["Sex", M + 38], ["Chest pain", M + 52], ["BP", M + 88],
                ["Chol", M + 106], ["Max HR", M + 126], ["Risk", M + 148], ["Band", M + 164]];
  let y = 30;
  doc.setFontSize(8.5); doc.setTextColor(22, 50, 74);
  cols.forEach(([t, x]) => doc.text(t, x, y));
  doc.setDrawColor(184, 196, 206); doc.line(M, y + 2, W - M, y + 2);
  doc.setFont("helvetica", "normal");
  sorted.slice(0, 25).forEach(s => {
    y += 7;
    const r = s.r;
    doc.setTextColor(22, 50, 74);
    [String(s.n), String(r.Age), r.Sex, r.ChestPainType, String(r.RestingBP), String(r.Cholesterol),
     String(r.MaxHR), Math.round(s.risk * 100) + "%"].forEach((t, i) => doc.text(t, cols[i][1], y));
    const b = bandOf(s.risk);
    doc.setTextColor(...BAND_RGB[b]); doc.text(b, cols[8][1], y);
  });
  doc.setFontSize(8); doc.setTextColor(107, 127, 144);
  doc.text("CSV row = position of the patient in the uploaded file (header excluded). Cholesterol 0 means not measured.", M, y + 12);

  // per-patient pages: the same contribution chart as the single-patient view, 6 patients per page
  const PER_PAGE = 6, CARD_W = 88, CARD_H = 86;
  const pages = Math.ceil(sorted.length / PER_PAGE);
  sorted.forEach((s, i) => {
    const slot = i % PER_PAGE;
    if (slot === 0){
      doc.addPage();
      doc.setFont("helvetica", "bold"); doc.setFontSize(11); doc.setTextColor(11, 60, 93);
      doc.text("What pushed each patient's risk up or down", M, 12);
      doc.setFont("helvetica", "normal"); doc.setFontSize(7); doc.setTextColor(107, 127, 144);
      doc.text(`Patients ranked by risk, highest first. Page ${Math.floor(i / PER_PAGE) + 1} of ${pages}.`, M, 16);
      doc.setFillColor(214, 69, 69); doc.rect(W - M - 50, 9.5, 2.5, 2.5, "F"); doc.text("Raises risk", W - M - 46.5, 11.6);
      doc.setFillColor(58, 124, 165); doc.rect(W - M - 24, 9.5, 2.5, 2.5, "F"); doc.text("Lowers risk", W - M - 20.5, 11.6);
    }
    drawPatientCard(doc, s, M + (slot % 2) * (CARD_W + 4), 19 + Math.floor(slot / 2) * (CARD_H + 2), CARD_W, CARD_H);
  });

  return doc.output("blob");
}

async function buildReport(rows, name){
  const job = ++reportJob;
  const status = $("report-status");
  $("report-card").hidden = false;
  $("report-download").hidden = true;
  $("report-frame").removeAttribute("src");
  status.textContent = `Scoring ${rows.length} patients…`;
  try {
    const { scored, skipped } = await scoreRows(rows);
    if (job !== reportJob) return;                   // CSV was removed or replaced meanwhile
    if (!scored.length) throw new Error("No complete rows to score: every row has an empty field.");
    status.textContent = `Drawing PDF for ${scored.length} patients…`;
    await new Promise(r => setTimeout(r, 50));
    if (job !== reportJob) return;
    const blob = makePdf(scored, skipped, name);
    if (reportUrl) URL.revokeObjectURL(reportUrl);
    reportUrl = URL.createObjectURL(blob);
    $("report-frame").src = reportUrl;
    const dl = $("report-download"); dl.href = reportUrl; dl.hidden = false;
    status.textContent = `${scored.length} patients scored` + (skipped ? `, ${skipped} skipped (incomplete rows).` : ".");
  } catch (err) {
    if (job === reportJob) status.textContent = "Could not build the report. " + err.message;
  }
}

// ---------- results ----------
function render({risk, contributions}){
  const pct = Math.round(risk * 100);
  const band = bandOf(risk);
  const color = {Low:"#2a9d8f", Moderate:"#e9a23b", High:"#d64545"}[band];
  $("gauge-pct").textContent = pct + "%";
  $("gauge-arc").setAttribute("stroke", color);
  $("gauge-arc").setAttribute("stroke-dasharray", `${157.08 * risk} 157.08`);
  $("risk-title").textContent = `${pct}% estimated risk`;
  const pill = $("risk-pill"); pill.hidden = false; pill.querySelector("b").textContent = band;
  pill.style.color = color; pill.style.background = color + "22";
  ["low","mod","high"].forEach((k,i) => $("seg-"+k).style.background = ["Low","Moderate","High"][i] === band ? color : "");
  drawChart(contributions);
}
function resetResults(){
  $("gauge-pct").textContent = "–";
  $("gauge-arc").setAttribute("stroke-dasharray", "0 157.08");
  $("risk-title").textContent = "Awaiting calculation";
  $("risk-pill").hidden = true;
  ["low","mod","high"].forEach(k => $("seg-"+k).style.background = "");
  $("chart").innerHTML = '<p class="empty">Click “Calculate risk” to see the feature contributions.</p>';
}
function drawChart(items){
  const sorted = [...items].sort((a,b) => Math.abs(b.value) - Math.abs(a.value));
  const min = Math.min(-0.5, ...items.map(i => i.value)), max = Math.max(1, ...items.map(i => i.value)) * 1.25;
  const range = max - min, zero = (-min / range) * 100;
  $("chart").innerHTML = sorted.map(i => {
    const w = Math.abs(i.value) / range * 100, up = i.value > 0;
    const fmt = (i.value >= 0 ? "+" : "") + i.value.toFixed(2);
    const left = up ? zero : zero - w, valLeft = w > 0 ? (up ? zero + w + 1 : zero - w - 7) : zero + 1;
    return `<div class="row"><div class="name">${i.feature}<small>${i.detail || ""}</small></div>
      <div class="track" style="--zero:${zero}%">${w > 0 ? `<div class="bar ${up ? "up" : "down"}" style="left:${left}%;width:${w}%"></div>` : ""}
      <span class="val" style="left:${valLeft}%">${fmt}</span></div></div>`;
  }).join("");
}
function showError(m){ const e = $("error"); e.textContent = m; e.hidden = false; }
function hideError(){ $("error").hidden = true; }

setForm(SAMPLE); resetResults();