from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict
import numpy as np, joblib, os, json

app = FastAPI(title="IoT IDS Inference API", version="1.0")

SCALER_PATH = os.getenv("IDS_SCALER", "scaler.pkl")
LE_PATH     = os.getenv("IDS_LE",     "label_encoder.pkl")

scaler = joblib.load(SCALER_PATH)
le     = joblib.load(LE_PATH)
FEATURE_NAMES = scaler.feature_names_in_.tolist() if hasattr(scaler, "feature_names_in_") else None

NEEDS_SCALING = {"lr": True, "mlp": True, "rf": False, "lgbm": False}

# Load all available models at startup
AVAILABLE_MODELS = {}
model_files = {"lr": "lr_model.pkl", "rf": "rf_model.pkl", "lgbm": "lgbm_model.pkl"}
for name, path in model_files.items():
    if os.path.exists(path):
        AVAILABLE_MODELS[name] = joblib.load(path)

# MLP support
MLP_MODEL = None
if os.path.exists("mlp_model.pt"):
    try:
        import torch
        import torch.nn as nn
        class IoTClassifier(nn.Module):
            def __init__(self, in_features, n_classes):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_features, 512), nn.BatchNorm1d(512), nn.LeakyReLU(), nn.Dropout(0.3),
                    nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(), nn.Dropout(0.3),
                    nn.Linear(256, 128), nn.BatchNorm1d(128), nn.LeakyReLU(), nn.Dropout(0.2),
                    nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(),
                    nn.Linear(64, len(le.classes_))
                )
            def forward(self, x): return self.net(x)
        n_features = len(FEATURE_NAMES) if FEATURE_NAMES else 39
        MLP_MODEL = IoTClassifier(n_features, len(le.classes_))
        MLP_MODEL.load_state_dict(torch.load("mlp_model.pt", map_location="cpu"))
        MLP_MODEL.eval()
        AVAILABLE_MODELS["mlp"] = MLP_MODEL
    except Exception:
        pass

# Active model state
STATE = {"model_type": os.getenv("IDS_MODEL_TYPE", "lgbm")}
if STATE["model_type"] not in AVAILABLE_MODELS:
    STATE["model_type"] = list(AVAILABLE_MODELS.keys())[0]

with open("examples.json", "r") as f:
    EXAMPLES = json.load(f)
with open("attack_info.json", "r") as f:
    ATTACK_INFO = json.load(f)

class FlowRecord(BaseModel):
    features: Dict[str, float]
    model_type: str = None  # optional override

class Prediction(BaseModel):
    predicted_class: str
    confidence: float
    top3: List[Dict]
    model_used: str

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IoT IDS — Intrusion Detection System</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:#060a0f; --surface:#0d1117; --surface2:#161b22;
    --border:#21262d; --accent:#00d4ff; --accent2:#00ff88;
    --danger:#ff4757; --warn:#ffa502; --text:#e6edf3; --muted:#7d8590;
    --font-mono:"Share Tech Mono",monospace; --font-ui:"Rajdhani",sans-serif;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:var(--bg); color:var(--text); font-family:var(--font-ui); min-height:100vh; overflow-x:hidden; }
  body::before {
    content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
    background:
      radial-gradient(ellipse 80% 50% at 20% 0%,rgba(0,212,255,.06) 0%,transparent 60%),
      radial-gradient(ellipse 60% 40% at 80% 100%,rgba(0,255,136,.04) 0%,transparent 60%);
  }
  .scanline { position:fixed; inset:0; z-index:1; pointer-events:none;
    background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.03) 2px,rgba(0,0,0,.03) 4px); }
  header { position:relative; z-index:10; border-bottom:1px solid var(--border);
    padding:16px 32px; display:flex; align-items:center; justify-content:space-between;
    background:rgba(13,17,23,.9); backdrop-filter:blur(12px); }
  .logo { display:flex; align-items:center; gap:12px; }
  .logo-icon { width:36px; height:36px; border-radius:8px;
    background:linear-gradient(135deg,var(--accent),var(--accent2));
    display:flex; align-items:center; justify-content:center; font-size:18px; }
  .logo-text { font-size:20px; font-weight:700; letter-spacing:2px; }
  .logo-sub { font-family:var(--font-mono); font-size:10px; color:var(--muted); letter-spacing:1px; }
  .header-right { display:flex; align-items:center; gap:16px; }
  .header-status { display:flex; align-items:center; gap:8px;
    font-family:var(--font-mono); font-size:12px; color:var(--accent2); }
  .status-dot { width:8px; height:8px; border-radius:50%; background:var(--accent2);
    box-shadow:0 0 8px var(--accent2); animation:pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

  /* Model selector */
  .model-selector { display:flex; align-items:center; gap:8px; }
  .model-selector label { font-family:var(--font-mono); font-size:10px; color:var(--muted); letter-spacing:1px; }
  .model-select {
    background:var(--surface2); border:1px solid var(--accent);
    border-radius:6px; color:var(--accent); font-family:var(--font-mono);
    font-size:12px; padding:5px 10px; cursor:pointer; outline:none;
    transition:all .2s; appearance:none; -webkit-appearance:none;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M0 0l5 6 5-6z' fill='%2300d4ff'/%3E%3C/svg%3E");
    background-repeat:no-repeat; background-position:right 8px center; padding-right:24px;
  }
  .model-select:hover { box-shadow:0 0 8px rgba(0,212,255,.3); }
  .model-badge {
    font-family:var(--font-mono); font-size:10px; padding:3px 8px;
    border-radius:4px; border:1px solid; letter-spacing:1px;
  }
  .badge-lgbm { color:#00ff88; border-color:#00ff88; background:rgba(0,255,136,.08); }
  .badge-rf   { color:#ffa502; border-color:#ffa502; background:rgba(255,165,2,.08); }
  .badge-lr   { color:#00d4ff; border-color:#00d4ff; background:rgba(0,212,255,.08); }
  .badge-mlp  { color:#ff6b9d; border-color:#ff6b9d; background:rgba(255,107,157,.08); }

  .container { position:relative; z-index:5; max-width:1200px; margin:0 auto;
    padding:32px 24px; display:grid; grid-template-columns:1fr 1fr; gap:24px; }
  @media(max-width:900px){ .container{grid-template-columns:1fr} }
  .card { background:var(--surface); border:1px solid var(--border);
    border-radius:12px; padding:24px; position:relative; overflow:hidden; }
  .card::before { content:""; position:absolute; top:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,var(--accent),transparent); opacity:.5; }
  .card-title { font-size:11px; font-weight:600; letter-spacing:3px; color:var(--muted);
    text-transform:uppercase; margin-bottom:16px; display:flex; align-items:center; gap:8px; }
  .card-title::before { content:""; width:3px; height:14px; border-radius:2px; background:var(--accent); }
  .example-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(120px,1fr)); gap:6px; max-height:400px; overflow-y:auto; }
  .example-btn { background:var(--surface2); border:1px solid var(--border);
    border-radius:6px; padding:8px 10px; cursor:pointer; transition:all .2s; text-align:left; }
  .example-btn:hover { border-color:var(--accent); background:rgba(0,212,255,.05); }
  .example-btn.active { border-color:var(--accent); background:rgba(0,212,255,.1); box-shadow:0 0 12px rgba(0,212,255,.15); }
  .example-icon { font-size:16px; margin-bottom:2px; }
  .example-name { font-family:var(--font-mono); font-size:9px; color:var(--accent); line-height:1.2; word-break:break-all; }
  .example-desc { font-size:9px; color:var(--muted); margin-top:2px; line-height:1.2; }
  .feature-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px;
    max-height:300px; overflow-y:auto; scrollbar-width:thin; scrollbar-color:var(--border) transparent; }
  .feature-row { display:flex; flex-direction:column; gap:3px; }
  .feature-label { font-family:var(--font-mono); font-size:9px; color:var(--muted); }
  .feature-input { background:var(--surface2); border:1px solid var(--border);
    border-radius:6px; padding:6px 10px; color:var(--text);
    font-family:var(--font-mono); font-size:11px; width:100%; transition:border-color .2s; outline:none; }
  .feature-input:focus { border-color:var(--accent); }
  .predict-btn { width:100%; padding:14px;
    background:linear-gradient(135deg,var(--accent),var(--accent2));
    border:none; border-radius:8px; color:#000; font-family:var(--font-ui);
    font-size:16px; font-weight:700; letter-spacing:2px; cursor:pointer;
    transition:all .2s; margin-top:16px; text-transform:uppercase; }
  .predict-btn:hover { opacity:.9; transform:translateY(-1px); box-shadow:0 8px 24px rgba(0,212,255,.3); }
  .predict-btn:disabled { opacity:.4; cursor:not-allowed; transform:none; }
  #result { min-height:200px; display:flex; flex-direction:column; justify-content:center; }
  .result-placeholder { text-align:center; color:var(--muted); font-family:var(--font-mono); font-size:13px; line-height:2; }
  .result-main { text-align:center; animation:fadeIn .4s ease; }
  @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
  .result-label { font-family:var(--font-mono); font-size:11px; color:var(--muted);
    letter-spacing:2px; text-transform:uppercase; margin-bottom:8px; }
  .result-class { font-size:24px; font-weight:700; letter-spacing:1px; margin-bottom:4px; word-break:break-all; }
  .result-desc { font-size:13px; color:var(--muted); margin-bottom:20px; }
  .confidence-bar-wrap { background:var(--surface2); border-radius:4px; height:6px; margin-bottom:6px; overflow:hidden; }
  .confidence-bar { height:100%; border-radius:4px;
    background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:width .6s ease; }
  .confidence-label { display:flex; justify-content:space-between;
    font-family:var(--font-mono); font-size:11px; color:var(--muted); margin-bottom:16px; }
  .top3 { display:flex; flex-direction:column; gap:8px; margin-top:8px; }
  .top3-item { display:flex; align-items:center; gap:10px;
    background:var(--surface2); border-radius:6px; padding:8px 12px; }
  .top3-rank { font-family:var(--font-mono); font-size:11px; color:var(--muted); width:16px; }
  .top3-name { font-family:var(--font-mono); font-size:11px; flex:1; word-break:break-all; }
  .top3-prob { font-family:var(--font-mono); font-size:12px; color:var(--accent); min-width:40px; text-align:right; }
  .stats-bar { grid-column:1/-1; display:flex; gap:1px;
    background:var(--border); border-radius:10px; overflow:hidden; margin-bottom:8px; }
  .stat { flex:1; background:var(--surface); padding:14px 16px; text-align:center; }
  .stat-val { font-size:20px; font-weight:700; color:var(--accent); font-family:var(--font-mono); }
  .stat-key { font-size:10px; color:var(--muted); letter-spacing:2px; text-transform:uppercase; margin-top:2px; }
  .class-count { font-family:var(--font-mono); font-size:11px; color:var(--muted); margin-bottom:12px; }
  .model-used-tag { display:inline-block; margin-top:12px; font-family:var(--font-mono);
    font-size:10px; padding:3px 8px; border-radius:4px; border:1px solid var(--border); color:var(--muted); }
  ::-webkit-scrollbar { width:4px; }
  ::-webkit-scrollbar-track { background:transparent; }
  ::-webkit-scrollbar-thumb { background:var(--border); border-radius:2px; }
</style>
</head>
<body>
<div class="scanline"></div>
<header>
  <div class="logo">
    <div class="logo-icon">&#128737;</div>
    <div>
      <div class="logo-text">IoT IDS</div>
      <div class="logo-sub">INTRUSION DETECTION SYSTEM &middot; CICIoT2023</div>
    </div>
  </div>
  <div class="header-right">
    <div class="model-selector">
      <label>MODEL</label>
      <select class="model-select" id="modelSelect" onchange="switchModel(this.value)">
        __MODEL_OPTIONS__
      </select>
    </div>
    <div class="header-status">
      <div class="status-dot"></div>
      <span id="modelBadge">ONLINE</span>
    </div>
  </div>
</header>
<div class="container">
  <div class="stats-bar">
    <div class="stat"><div class="stat-val" id="nclasses">--</div><div class="stat-key">Attack Classes</div></div>
    <div class="stat"><div class="stat-val" id="nfeatures">--</div><div class="stat-key">Features</div></div>
    <div class="stat"><div class="stat-val" id="modelType">--</div><div class="stat-key">Model</div></div>
    <div class="stat"><div class="stat-val" id="predcount">0</div><div class="stat-key">Predictions</div></div>
  </div>
  <div>
    <div class="card" style="margin-bottom:16px">
      <div class="card-title">Load Example Traffic (1 per class)</div>
      <div class="class-count" id="classCount"></div>
      <div class="example-grid" id="exampleGrid"></div>
    </div>
    <div class="card">
      <div class="card-title">Network Flow Features</div>
      <div class="feature-grid" id="featureGrid"></div>
      <button class="predict-btn" id="predictBtn" onclick="runPredict()">
        &#9654;&nbsp; ANALYZE TRAFFIC
      </button>
    </div>
  </div>
  <div class="card" style="display:flex;flex-direction:column;">
    <div class="card-title">Detection Result</div>
    <div id="result">
      <div class="result-placeholder">
        Select an example or enter features<br>then click ANALYZE TRAFFIC
      </div>
    </div>
  </div>
</div>
<script>
var EXAMPLES      = __EXAMPLES_JSON__;
var ATTACK_INFO   = __ATTACK_INFO_JSON__;
var CLASSES       = __CLASSES_JSON__;
var ACTIVE_MODEL  = "__ACTIVE_MODEL__";
var N_FEATURES    = __N_FEATURES__;

document.getElementById("nclasses").textContent  = CLASSES.length;
document.getElementById("nfeatures").textContent = N_FEATURES;
document.getElementById("modelType").textContent = ACTIVE_MODEL.toUpperCase();
document.getElementById("modelBadge").textContent = "ONLINE · " + ACTIVE_MODEL.toUpperCase();
document.getElementById("modelSelect").value = ACTIVE_MODEL;

var predCount = 0;
var currentFeatures = {};

// Build example buttons
var exGrid = document.getElementById("exampleGrid");
var sortedClasses = Object.keys(EXAMPLES).sort();
sortedClasses.forEach(function(name) {
  var info = ATTACK_INFO[name] || {icon:"⚠️", desc:"Unknown", color:"#ffa502"};
  var btn  = document.createElement("div");
  btn.className = "example-btn";
  btn.id = "ex_" + name.replace(/[^a-zA-Z0-9]/g, "_");
  btn.innerHTML =
    '<div class="example-icon">' + (info.icon || "⚠️") + '</div>' +
    '<div class="example-name">' + name + '</div>' +
    '<div class="example-desc">' + (info.desc || "").substring(0, 30) + '</div>';
  btn.addEventListener("click", function(){ loadExample(name); });
  exGrid.appendChild(btn);
});
document.getElementById("classCount").textContent = "Showing " + Object.keys(EXAMPLES).length + " classes";

function buildInputs(features) {
  var fg = document.getElementById("featureGrid");
  fg.innerHTML = "";
  currentFeatures = {};
  Object.keys(features).forEach(function(k) {
    var v = features[k];
    currentFeatures[k] = v;
    var row = document.createElement("div");
    row.className = "feature-row";
    var lbl = document.createElement("label");
    lbl.className = "feature-label";
    lbl.textContent = k;
    var inp = document.createElement("input");
    inp.className = "feature-input";
    inp.type = "number";
    inp.id = "feat_" + k;
    inp.value = v;
    inp.step = "any";
    (function(key){ inp.addEventListener("change", function(){ currentFeatures[key] = parseFloat(this.value) || 0; }); })(k);
    row.appendChild(lbl);
    row.appendChild(inp);
    fg.appendChild(row);
  });
}

function loadExample(name) {
  document.querySelectorAll(".example-btn").forEach(function(b){ b.classList.remove("active"); });
  var safeId = "ex_" + name.replace(/[^a-zA-Z0-9]/g, "_");
  var btn = document.getElementById(safeId);
  if (btn) btn.classList.add("active");
  buildInputs(EXAMPLES[name]);
}

if (sortedClasses.length > 0) loadExample(sortedClasses[0]);

async function switchModel(modelType) {
  try {
    var res = await fetch("/switch-model", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model_type: modelType})
    });
    var data = await res.json();
    if (data.active_model) {
      ACTIVE_MODEL = data.active_model;
      document.getElementById("modelType").textContent = ACTIVE_MODEL.toUpperCase();
      document.getElementById("modelBadge").textContent = "ONLINE · " + ACTIVE_MODEL.toUpperCase();
      // flash the status dot
      var dot = document.querySelector(".status-dot");
      dot.style.background = "#ffa502";
      setTimeout(function(){ dot.style.background = "var(--accent2)"; }, 600);
    }
  } catch(e) {
    alert("Failed to switch model: " + e.message);
  }
}

async function runPredict() {
  var btn = document.getElementById("predictBtn");
  btn.disabled = true;
  btn.textContent = "ANALYZING...";

  Object.keys(currentFeatures).forEach(function(k) {
    var el = document.getElementById("feat_" + k);
    if (el) currentFeatures[k] = parseFloat(el.value) || 0;
  });

  try {
    var res = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({features: currentFeatures})
    });
    var data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Server error");
    showResult(data);
    predCount++;
    document.getElementById("predcount").textContent = predCount;
  } catch(e) {
    document.getElementById("result").innerHTML =
      '<div style="text-align:center;color:#ff4757;font-family:var(--font-mono)">' +
      '&#10007; ERROR<br><small style="color:var(--muted)">' + e.message + '</small></div>';
  }
  btn.disabled = false;
  btn.innerHTML = "&#9654;&nbsp; ANALYZE TRAFFIC";
}

function showResult(data) {
  var info = ATTACK_INFO[data.predicted_class] || {color:"#ffa502", icon:"⚠️", desc:"Unknown pattern"};
  var pct = Math.round(data.confidence * 100);
  var top3html = data.top3.map(function(t, i) {
    var p = Math.round(t.prob * 100);
    return '<div class="top3-item">' +
      '<span class="top3-rank">#' + (i+1) + '</span>' +
      '<span class="top3-name">' + t.class + '</span>' +
      '<span class="top3-prob">' + p + '%</span></div>';
  }).join("");

  document.getElementById("result").innerHTML =
    '<div class="result-main">' +
      '<div class="result-label">DETECTED THREAT</div>' +
      '<div class="result-class" style="color:' + info.color + '">' + info.icon + ' ' + data.predicted_class + '</div>' +
      '<div class="result-desc">' + info.desc + '</div>' +
      '<div class="confidence-label"><span>Confidence</span><span>' + pct + '%</span></div>' +
      '<div class="confidence-bar-wrap"><div class="confidence-bar" style="width:' + pct + '%;background:' + info.color + '"></div></div>' +
      '<div style="font-size:11px;color:var(--muted);letter-spacing:2px;margin:16px 0 8px">TOP 3 PREDICTIONS</div>' +
      '<div class="top3">' + top3html + '</div>' +
      '<div class="model-used-tag">via ' + data.model_used.toUpperCase() + '</div>' +
    '</div>';
}
</script>
</body>
</html>"""

class SwitchModel(BaseModel):
    model_type: str

@app.post("/switch-model")
def switch_model(req: SwitchModel):
    if req.model_type not in AVAILABLE_MODELS:
        raise HTTPException(400, f"Model '{req.model_type}' not available. Available: {list(AVAILABLE_MODELS.keys())}")
    STATE["model_type"] = req.model_type
    return {"active_model": STATE["model_type"], "available": list(AVAILABLE_MODELS.keys())}

@app.get("/models")
def get_models():
    return {"active": STATE["model_type"], "available": list(AVAILABLE_MODELS.keys())}

@app.get("/", response_class=HTMLResponse)
def root():
    n_features = len(FEATURE_NAMES) if FEATURE_NAMES else len(list(EXAMPLES.values())[0])
    
    # Build model options for dropdown
    model_labels = {"lgbm": "LightGBM", "rf": "Random Forest", "lr": "Logistic Regression", "mlp": "MLP Neural Net"}
    options_html = ""
    for m in AVAILABLE_MODELS.keys():
        selected = 'selected' if m == STATE["model_type"] else ''
        options_html += f'<option value="{m}" {selected}>{model_labels.get(m, m.upper())}</option>'

    html = HTML_TEMPLATE
    html = html.replace("__MODEL_OPTIONS__", options_html)
    html = html.replace("__EXAMPLES_JSON__", json.dumps(EXAMPLES))
    html = html.replace("__ATTACK_INFO_JSON__", json.dumps(ATTACK_INFO))
    html = html.replace("__CLASSES_JSON__", json.dumps(le.classes_.tolist()))
    html = html.replace("__ACTIVE_MODEL__", STATE["model_type"])
    html = html.replace("__N_FEATURES__", str(n_features))
    return HTMLResponse(html)

@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["model_type"], "available_models": list(AVAILABLE_MODELS.keys()), "classes": len(le.classes_), "examples": len(EXAMPLES)}

@app.post("/predict", response_model=Prediction)
def run_predict(record: FlowRecord):
    model_type = record.model_type if record.model_type and record.model_type in AVAILABLE_MODELS else STATE["model_type"]
    clf = AVAILABLE_MODELS[model_type]

    if FEATURE_NAMES:
        try:
            x = np.array([[record.features.get(f, 0.0) for f in FEATURE_NAMES]])
        except Exception as e:
            raise HTTPException(422, f"Feature error: {e}")
    else:
        x = np.array([list(record.features.values())])

    x_scaled = scaler.transform(x)

    if model_type == "mlp":
        import torch
        with torch.no_grad():
            logits = clf(torch.FloatTensor(x_scaled))
            proba = torch.softmax(logits, dim=1).numpy()[0]
            pred_idx = int(np.argmax(proba))
    else:
        inp = x_scaled if NEEDS_SCALING.get(model_type, False) else x
        pred_idx = int(clf.predict(inp)[0])
        proba = clf.predict_proba(inp)[0]

    pred_class = le.inverse_transform([pred_idx])[0]
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [{"class": le.inverse_transform([i])[0], "prob": round(float(proba[i]), 4)} for i in top3_idx]

    return Prediction(predicted_class=pred_class, confidence=round(float(proba[pred_idx]), 4), top3=top3, model_used=model_type)