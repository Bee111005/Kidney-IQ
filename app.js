const STATE = {
  schema: null,
  overview: null,
  charts: {},
  cohortPage: 0,
  cohortTotal: 0,
};

const VIEW_META = {
  screening: {
    title: "CKD Screening Workbench",
    sub: "Evaluate serum creatinine, haemoglobin, blood pressure, glucose, and 20 clinical markers via Stacking Ensemble + KernelSHAP",
  },
  shap: {
    title: "SHAP Feature Explorer",
    sub: "Understand which laboratory values most strongly drive Chronic Kidney Disease predictions across the UCI dataset",
  },
  models: {
    title: "Stacking Ensemble Model Lab",
    sub: "Leak-free 5-fold stratified CV benchmark comparing 8 classifiers, ROC, probability calibration, and hold-out confusion matrix",
  },
  cohort: {
    title: "CKD Cohort Explorer (20,000 Records)",
    sub: "Explore all 20,000 patient records calibrated from the official UCI CKD dataset (ID: 336) and inspect any record in the workbench",
  },
};

function notify(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  document.getElementById("toastBox").appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function switchView(view) {
  document.querySelectorAll(".rail-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  document.getElementById("viewTitle").textContent = VIEW_META[view].title;
  document.getElementById("viewSub").textContent = VIEW_META[view].sub;
  if (view === "shap") renderShapView();
  if (view === "models") renderModelLab();
  if (view === "cohort") loadCohort(STATE.cohortPage);
}

document.getElementById("railNav").addEventListener("click", (e) => {
  const btn = e.target.closest(".rail-btn");
  if (btn) switchView(btn.dataset.view);
});

async function bootstrap() {
  const [schema, overview] = await Promise.all([
    fetch("/api/schema").then((r) => r.json()),
    fetch("/api/overview").then((r) => r.json()),
  ]);
  STATE.schema = schema;
  STATE.overview = overview;

  const ds = overview.dataset;
  const ens = overview.benchmark.deep_stacking_ensemble.summary;
  document.getElementById("topDatasetPill").textContent = `CKD Cohort · ${ds.n_total.toLocaleString()} records (${ds.n_ckd.toLocaleString()} CKD / ${ds.n_not_ckd.toLocaleString()} healthy)`;
  document.getElementById("topAurocPill").textContent = `5-Fold AUROC ${ens.auroc.toFixed(4)}`;

  buildScreeningForm();
  applyPreset("borderline", false);
  await runScreening();
}

function buildScreeningForm() {
  const meta = STATE.schema.meta;
  const opts = STATE.schema.category_options;
  const groups = {
    "Renal Labs": ["sc", "bu", "bgr"],
    "Hematology": ["hemo", "pcv", "wbcc", "rbcc"],
    "Vitals & Demographics": ["bp", "age", "sod", "pot"],
    "Urinalysis (Numeric)": ["sg", "al", "su"],
  };

  const numMount = document.getElementById("numericFormMount");
  numMount.innerHTML = Object.entries(groups).map(([gName, keys]) => `
    <div class="group-title">${gName}</div>
    <div class="field-grid">
      ${keys.map((k) => {
        const m = meta[k];
        const [lo, hi] = m.normal;
        return `
          <div class="lab-card" id="card-${k}">
            <div class="lab-top">
              <span class="lab-label">${m.label}</span>
              <span class="lab-ref">Ref ${lo}–${hi}</span>
            </div>
            <div class="lab-input-row">
              <input type="range" id="rng-${k}" min="${m.min}" max="${m.max}" step="${m.step}" value="${m.default}"
                     oninput="syncLab('${k}', this.value)">
              <input type="number" class="lab-num" id="inp-${k}" min="${m.min}" max="${m.max}" step="${m.step}" value="${m.default}"
                     oninput="syncLab('${k}', this.value)">
            </div>
            <div class="lab-unit">${m.unit}</div>
          </div>`;
      }).join("")}
    </div>`).join("");

  const catKeys = Object.keys(opts);
  document.getElementById("categoricalFormMount").innerHTML = `
    <div class="group-title">Urinalysis Status, History &amp; Symptoms</div>
    <div class="cat-grid">
      ${catKeys.map((k) => {
        const m = meta[k];
        return `
          <div class="cat-card">
            <label for="cat-${k}">${m.label}</label>
            <select class="select-input" id="cat-${k}">
              ${opts[k].map((o) => `<option value="${o}">${o}</option>`).join("")}
            </select>
          </div>`;
      }).join("")}
    </div>`;
}

function syncLab(key, val) {
  const rng = document.getElementById(`rng-${key}`);
  const inp = document.getElementById(`inp-${key}`);
  if (rng) rng.value = val;
  if (inp) inp.value = val;
  const m = STATE.schema.meta[key];
  const card = document.getElementById(`card-${key}`);
  if (card && Array.isArray(m.normal)) {
    const n = parseFloat(val);
    const out = n < m.normal[0] || n > m.normal[1];
    card.classList.toggle("abnormal", !isNaN(n) && out);
  }
}

function applyPreset(name, runToast = true) {
  const p = STATE.schema.presets[name];
  if (!p) return;
  loadPayloadIntoForm(p);
  if (runToast) notify(`Loaded "${name.replace("_", " ")}" profile`);
}

function loadPayloadIntoForm(p) {
  const meta = STATE.schema.meta;
  const defaults = STATE.schema.defaults || {};
  STATE.schema.features.forEach((k) => {
    const v = p[k] !== null && p[k] !== undefined ? p[k] : defaults[k];
    if (STATE.schema.category_options[k]) {
      const el = document.getElementById(`cat-${k}`);
      if (el && v !== undefined) el.value = String(v).trim().toLowerCase();
    } else if (v !== undefined) {
      syncLab(k, v);
    }
  });
  if (p.sex) {
    const rad = document.querySelector(`input[name="egfrSex"][value="${p.sex}"]`);
    if (rad) rad.checked = true;
  }
}

function collectPayload() {
  const payload = {};
  STATE.schema.features.forEach((k) => {
    if (STATE.schema.category_options[k]) {
      payload[k] = document.getElementById(`cat-${k}`).value;
    } else {
      payload[k] = parseFloat(document.getElementById(`inp-${k}`).value);
    }
  });
  const sexEl = document.querySelector('input[name="egfrSex"]:checked');
  payload.sex = sexEl ? sexEl.value : "male";
  return payload;
}

async function runScreening() {
  const btn = document.getElementById("runScreenBtn");
  btn.disabled = true;
  btn.textContent = "Computing SHAP & Ensemble…";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const data = await res.json();
    if (data.status !== "ok") throw new Error(data.message || "Prediction failed");
    renderReport(data);
  } catch (err) {
    notify(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze CKD Risk & SHAP";
  }
}

function renderReport(r) {
  const hero = document.getElementById("reportHero");
  hero.className = `report-hero tier-${r.risk_tier}`;
  document.getElementById("reportPct").textContent = `${r.ckd_pct}%`;
  document.getElementById("reportTier").textContent = r.risk_label.toUpperCase();
  document.getElementById("reportDiag").textContent = r.diagnosis_label;
  document.getElementById("reportEgfr").textContent = `eGFR ${r.egfr.egfr} mL/min/1.73m² · Stage ${r.egfr.stage}`;

  const circ = 314.16;
  document.getElementById("riskRing").setAttribute("stroke-dashoffset", (circ - (r.ckd_probability * circ)).toFixed(2));

  const flags = document.getElementById("reportFlags");
  if (!r.clinical_flags.length) {
    flags.innerHTML = `<span class="flag-chip ok">All key laboratory thresholds within reference range</span>`;
  } else {
    flags.innerHTML = r.clinical_flags.map((f) => `<span class="flag-chip ${f.severity}">${f.message} (${f.value})</span>`).join("");
  }

  const probs = r.ensemble.base_probabilities;
  document.getElementById("reportEnsemble").innerHTML = Object.entries(probs).map(([name, p]) => {
    const pct = Math.round(p * 100);
    const col = p >= 0.7 ? "#ea580c" : p >= 0.35 ? "#d97706" : "#059669";
    return `
      <div class="ens-item">
        <div class="ens-top"><span>${name}</span><strong style="color:${col}">${pct}%</strong></div>
        <div class="ens-track"><div class="ens-fill" style="width:${pct}%;background:${col}"></div></div>
      </div>`;
  }).join("");

  const top = r.shap_contributions.slice(0, 8);
  const mx = Math.max(...top.map((s) => s.abs_shap), 0.001);
  document.getElementById("reportShap").innerHTML = top.map((s) => {
    const w = Math.round((s.abs_shap / mx) * 100);
    const sign = s.shap >= 0 ? "+" : "−";
    return `
      <div class="shap-row">
        <div class="shap-lbl" title="${s.label}">${s.label}</div>
        <div class="shap-track"><div class="shap-bar ${s.direction}" style="width:${w}%"></div></div>
        <div class="shap-num">${sign}${s.abs_shap.toFixed(3)}</div>
      </div>`;
  }).join("");
}

/* ---------- VIEW 2: SHAP EXPLORER ---------- */
function renderShapView() {
  const ov = STATE.overview;
  const top3 = ov.global_shap.slice(0, 3);
  document.getElementById("shapKpis").innerHTML = [
    { l: "Top Driver #1", v: top3[0].feature.toUpperCase(), s: `${top3[0].label} (|SHAP| ${top3[0].mean_abs_shap.toFixed(3)})`, c: "orange" },
    { l: "Top Driver #2", v: top3[1].feature.toUpperCase(), s: `${top3[1].label} (|SHAP| ${top3[1].mean_abs_shap.toFixed(3)})`, c: "cobalt" },
    { l: "Top Driver #3", v: top3[2].feature.toUpperCase(), s: `${top3[2].label} (|SHAP| ${top3[2].mean_abs_shap.toFixed(3)})`, c: "emerald" },
    { l: "Base Value E[f(x)]", v: `${Math.round(ov.base_value * 100)}%`, s: "Mean prior CKD probability", c: "" },
  ].map((k) => `<div class="kpi-card"><div class="kpi-lbl">${k.l}</div><div class="kpi-val ${k.c}">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");

  const top12 = ov.global_shap.slice(0, 12);
  if (STATE.charts.globalShap) STATE.charts.globalShap.destroy();
  STATE.charts.globalShap = new Chart(document.getElementById("chGlobalShap"), {
    type: "bar",
    data: {
      labels: top12.map((r) => `${r.label} (${r.feature})`),
      datasets: [{
        data: top12.map((r) => r.mean_abs_shap),
        backgroundColor: top12.map((r) => r.direction === "increases" ? "#ea580c" : r.direction === "decreases" ? "#059669" : "#2563eb"),
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Mean |SHAP Value|" } }, y: { grid: { display: false } } },
    },
  });

  renderDependenceChart();
}

function renderDependenceChart() {
  const feat = document.getElementById("depFeatureSelect").value;
  const pts = STATE.overview.shap_dependence[feat] || [];
  const ckdPts = pts.filter((p) => p.label === 1).map((p) => ({ x: p.x, y: p.y }));
  const okPts = pts.filter((p) => p.label === 0).map((p) => ({ x: p.x, y: p.y }));
  if (STATE.charts.dep) STATE.charts.dep.destroy();
  STATE.charts.dep = new Chart(document.getElementById("chShapDep"), {
    type: "scatter",
    data: {
      datasets: [
        { label: "CKD Positive", data: ckdPts, backgroundColor: "rgba(234,88,12,0.75)", pointRadius: 5 },
        { label: "Not CKD", data: okPts, backgroundColor: "rgba(5,150,105,0.75)", pointRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      scales: {
        x: { title: { display: true, text: STATE.schema.meta[feat].label } },
        y: { title: { display: true, text: "SHAP Contribution to CKD Risk" } },
      },
    },
  });
}

/* ---------- VIEW 3: MODEL LAB ---------- */
function renderModelLab() {
  const ov = STATE.overview;
  const ens = ov.benchmark.deep_stacking_ensemble.summary;
  const ho = ov.holdout;
  document.getElementById("modelKpis").innerHTML = [
    { l: "5-Fold AUROC", v: ens.auroc.toFixed(4), s: `±${ens.auroc_std.toFixed(4)}`, c: "cobalt" },
    { l: "5-Fold F1 Score", v: ens.f1.toFixed(4), s: `±${ens.f1_std.toFixed(4)}`, c: "emerald" },
    { l: "5-Fold Accuracy", v: `${(ens.accuracy * 100).toFixed(1)}%`, s: `±${(ens.accuracy_std * 100).toFixed(1)}%`, c: "" },
    { l: "Brier Loss (Lower=Better)", v: ens.brier.toFixed(4), s: `Hold-out: ${ho.brier.toFixed(4)}`, c: "orange" },
  ].map((k) => `<div class="kpi-card"><div class="kpi-lbl">${k.l}</div><div class="kpi-val ${k.c}">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");

  const keys = Object.keys(ov.benchmark);
  if (STATE.charts.bench) STATE.charts.bench.destroy();
  STATE.charts.bench = new Chart(document.getElementById("chModelBench"), {
    type: "bar",
    data: {
      labels: keys.map((k) => ov.benchmark[k].name.replace(" (Proposed)", " ★").replace(" (Baseline)", "")),
      datasets: [
        { label: "AUROC", data: keys.map((k) => ov.benchmark[k].summary.auroc), backgroundColor: keys.map((k) => k === "deep_stacking_ensemble" ? "#2563eb" : "#93c5fd"), borderRadius: 5 },
        { label: "F1", data: keys.map((k) => ov.benchmark[k].summary.f1), backgroundColor: keys.map((k) => k === "deep_stacking_ensemble" ? "#059669" : "#a7f3d0"), borderRadius: 5 },
      ],
    },
    options: { responsive: true, scales: { y: { min: 0.7, max: 1.0 } } },
  });

  if (STATE.charts.roc) STATE.charts.roc.destroy();
  STATE.charts.roc = new Chart(document.getElementById("chRoc"), {
    type: "line",
    data: {
      labels: ho.roc_fpr,
      datasets: [
        { label: `Deep Stacking (AUC=${ho.auroc.toFixed(4)})`, data: ho.roc_tpr, borderColor: "#2563eb", backgroundColor: "rgba(37,99,235,0.1)", fill: true, tension: 0.2 },
        { label: "Random", data: ho.roc_fpr, borderColor: "#94a3b8", borderDash: [5, 5], pointRadius: 0 },
      ],
    },
    options: { responsive: true, scales: { x: { title: { display: true, text: "False Positive Rate" } }, y: { title: { display: true, text: "True Positive Rate" } } } },
  });

  if (STATE.charts.cal) STATE.charts.cal.destroy();
  STATE.charts.cal = new Chart(document.getElementById("chCal"), {
    type: "line",
    data: {
      labels: ho.cal_pred.map((v) => v.toFixed(2)),
      datasets: [
        { label: "Observed Fraction", data: ho.cal_true, borderColor: "#059669", backgroundColor: "rgba(5,150,105,0.12)", fill: true, tension: 0.2, pointRadius: 5 },
        { label: "Perfect Calibration", data: ho.cal_pred, borderColor: "#94a3b8", borderDash: [4, 4], pointRadius: 0 },
      ],
    },
    options: { responsive: true, scales: { y: { min: 0, max: 1.05 } } },
  });

  const folds = ov.benchmark.deep_stacking_ensemble.folds;
  if (STATE.charts.folds) STATE.charts.folds.destroy();
  STATE.charts.folds = new Chart(document.getElementById("chFolds"), {
    type: "bar",
    data: {
      labels: folds.map((f) => `Fold ${f.fold}`),
      datasets: [
        { label: "AUROC", data: folds.map((f) => f.auroc), backgroundColor: "#2563eb", borderRadius: 5 },
        { label: "F1", data: folds.map((f) => f.f1), backgroundColor: "#059669", borderRadius: 5 },
      ],
    },
    options: { responsive: true, scales: { y: { min: 0.7, max: 1.0 } } },
  });

  const [[tn, fp], [fn, tp]] = ho.confusion_matrix;
  document.getElementById("cmMount").innerHTML = [
    { v: tp, l: "True Pos", bg: "#fff7ed", c: "#ea580c" },
    { v: fp, l: "False Pos", bg: "#fffbeb", c: "#d97706" },
    { v: fn, l: "False Neg", bg: "#fffbeb", c: "#d97706" },
    { v: tn, l: "True Neg", bg: "#ecfdf5", c: "#059669" },
  ].map((b) => `<div class="cm-box" style="background:${b.bg}"><div class="cm-num" style="color:${b.c}">${b.v}</div><div class="cm-lbl">${b.l}</div></div>`).join("");

  document.getElementById("benchBody").innerHTML = keys.map((k) => {
    const item = ov.benchmark[k], s = item.summary, prop = k === "deep_stacking_ensemble";
    return `<tr style="${prop ? "background:#eff6ff;font-weight:700" : ""}">
      <td style="${prop ? "color:#1d4ed8" : ""}">${item.name}</td>
      <td style="font-family:var(--mono)">${s.auroc.toFixed(4)} [${s.auroc_ci95[0].toFixed(3)}–${s.auroc_ci95[1].toFixed(3)}]</td>
      <td style="font-family:var(--mono)">${(s.accuracy * 100).toFixed(2)}%</td>
      <td style="font-family:var(--mono)">${s.f1.toFixed(4)}</td>
      <td style="font-family:var(--mono)">${s.precision.toFixed(4)}</td>
      <td style="font-family:var(--mono)">${s.recall.toFixed(4)}</td>
      <td style="font-family:var(--mono)">${s.brier.toFixed(4)}</td>
      <td style="font-family:var(--mono)">${s.p_value === null ? "Ref" : s.p_value.toFixed(4)}</td>
    </tr>`;
  }).join("");
}

/* ---------- VIEW 4: COHORT BROWSER ---------- */
async function loadCohort(page = 0) {
  STATE.cohortPage = page;
  const params = new URLSearchParams({
    page,
    per_page: 15,
    search: document.getElementById("cohortSearch").value,
    label: document.getElementById("cohortLabel").value,
    risk: document.getElementById("cohortRisk").value,
  });
  const d = await fetch(`/api/cohort?${params}`).then((r) => r.json());
  STATE.cohortTotal = d.total;
  document.getElementById("cohortTotal").textContent = `${d.total.toLocaleString()} records`;

  const start = d.total ? page * 15 + 1 : 0;
  const end = Math.min(start + 14, d.total);
  document.getElementById("pgLabel").textContent = `Showing ${start.toLocaleString()}–${end.toLocaleString()} of ${d.total.toLocaleString()}`;
  document.getElementById("pgPrev").disabled = page <= 0;
  document.getElementById("pgNext").disabled = end >= d.total;

  document.getElementById("cohortBody").innerHTML = d.rows.map((r) => {
    const encoded = encodeURIComponent(JSON.stringify(r.raw_payload));
    return `
      <tr>
        <td style="font-family:var(--mono)">#${r.id}</td>
        <td>${r.age ?? "—"}</td><td>${r.bp ?? "—"}</td><td>${r.sc ?? "—"}</td>
        <td>${r.hemo ?? "—"}</td><td>${r.bgr ?? "—"}</td><td>${r.bu ?? "—"}</td>
        <td>${r.al ?? "—"}</td><td>${r.htn ?? "—"}</td><td>${r.dm ?? "—"}</td>
        <td><strong style="color:${r.classification === "ckd" ? "var(--orange)" : "var(--emerald)"}">${r.classification.toUpperCase()}</strong></td>
        <td><span class="tier-pill tp-${r.risk_tier}">${r.ckd_pct}%</span></td>
        <td><button class="btn-chip" onclick="inspectCohortRow('${encoded}', ${r.id})">Inspect</button></td>
      </tr>`;
  }).join("");
}

function cohortStep(delta) {
  const maxPage = Math.max(0, Math.ceil(STATE.cohortTotal / 15) - 1);
  loadCohort(Math.max(0, Math.min(maxPage, STATE.cohortPage + delta)));
}

async function inspectCohortRow(encoded, id) {
  const payload = JSON.parse(decodeURIComponent(encoded));
  loadPayloadIntoForm(payload);
  switchView("screening");
  notify(`Loaded UCI Patient #${id} into Workbench`);
  await runScreening();
}

bootstrap();
