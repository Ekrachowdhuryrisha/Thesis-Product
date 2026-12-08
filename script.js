// Backend endpoint (served by api.py, same origin)
const API_URL = "/api/predict";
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

// ---------- synthetic fill for empty CSV fields ----------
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
};
$("csv-row").onchange = e => { loadRow(csvRows[+e.target.value]); resetResults(); };
$("csv-remove").onclick = removeCsv;
function removeCsv(){
  csvRows = []; $("csv-input").value = "";
  $("csv-file").hidden = true; $("csv-row-wrap").hidden = true; $("csv-name").textContent = "";
  clearSynth(); $("synth-note").hidden = true;
  clearForm(); resetResults(); hideError();
}

// ---------- predict ----------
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
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patients: [toApiPatient(data)] })
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || "Server returned " + res.status);
    render(out.results[0]);   // API returns { results: [ {risk, contributions, models} ] }
  } catch (err) { showError("Could not calculate the risk. " + err.message); }
  finally { btn.disabled = false; btn.textContent = "Calculate risk"; }
});

// ---------- results ----------
function render({risk, contributions}){
  const pct = Math.round(risk * 100);
  const band = risk < .33 ? "Low" : risk < .66 ? "Moderate" : "High";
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