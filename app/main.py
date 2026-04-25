from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict
import numpy as np, joblib, os, json

app = FastAPI(title="IoT IDS Inference API", version="2.0")

SCALER_PATH = os.getenv("IDS_SCALER", "scaler.pkl")
LE_PATH     = os.getenv("IDS_LE",     "label_encoder.pkl")

scaler = joblib.load(SCALER_PATH)
le     = joblib.load(LE_PATH)
FEATURE_NAMES = scaler.feature_names_in_.tolist() if hasattr(scaler, "feature_names_in_") else None

NEEDS_SCALING = {"lr": True, "mlp": True, "rf": False, "lgbm": False}

# Load models
AVAILABLE_MODELS = {}
model_files = {"lr": "lr_model.pkl", "rf": "rf_model.pkl", "lgbm": "lgbm_model.pkl"}
for name, path in model_files.items():
    if os.path.exists(path):
        AVAILABLE_MODELS[name] = joblib.load(path)

# MLP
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

STATE = {"model_type": os.getenv("IDS_MODEL_TYPE", "lgbm")}
if STATE["model_type"] not in AVAILABLE_MODELS:
    STATE["model_type"] = list(AVAILABLE_MODELS.keys())[0]

with open("examples.json", "r") as f:
    EXAMPLES = json.load(f)
with open("attack_info.json", "r") as f:
    ATTACK_INFO = json.load(f)

class FlowRecord(BaseModel):
    features: Dict[str, float]
    model_type: str = None

class Prediction(BaseModel):
    predicted_class: str
    confidence: float
    top3: List[Dict]
    model_used: str

# ========== FINAL HTML WITH PERFECT CURSOR TRACKING ==========
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IoT IDS — Neural Threat Command</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<style>
/* Force hide default cursor on EVERYTHING */
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
  cursor: none !important;
}
html, body {
  height: 100%;
  scroll-behavior: smooth;
}
body {
  background-color: #030508;
  color: #e0faff;
  font-family: 'Share Tech Mono', monospace;
  overflow-x: hidden;
}

/* --- FIXED 3D BACKGROUND --- */
#bgCanvas {
  position: fixed;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  z-index: 0;
  pointer-events: none;
}

/* --- GRID & SCANLINES (fixed) --- */
.grid-floor {
  position: fixed;
  bottom: -10%;
  left: -10%;
  width: 120%;
  height: 80vh;
  background-image: 
    linear-gradient(transparent 60%, rgba(0, 240, 255, 0.12) 100%),
    repeating-linear-gradient(90deg, transparent, transparent 49px, rgba(0,240,255,0.06) 49px, rgba(0,240,255,0.06) 50px),
    repeating-linear-gradient(0deg, transparent, transparent 49px, rgba(0,240,255,0.06) 49px, rgba(0,240,255,0.06) 50px);
  transform: rotateX(75deg) translateZ(0);
  transform-origin: top;
  z-index: 1;
  pointer-events: none;
  opacity: 0.5;
}
.scanlines {
  position: fixed;
  inset: 0;
  z-index: 2;
  pointer-events: none;
  background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,240,255,0.02) 2px, rgba(0,240,255,0.02) 4px);
}

/* --- CUSTOM CURSOR (GPU accelerated, no transition lag) --- */
#custom-cursor {
  position: fixed;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(0,240,255,0.7), rgba(0,240,255,0.2));
  box-shadow: 0 0 15px rgba(0,240,255,0.8), inset 0 0 8px rgba(0,240,255,0.5);
  pointer-events: none;
  z-index: 9999;
  will-change: transform;
  /* No transition! instant movement */
  transform: translate3d(0, 0, 0);
  /* margin offset for centering */
  margin-left: -16px;
  margin-top: -16px;
  backdrop-filter: blur(2px);
}
#custom-cursor::after {
  content: '';
  position: absolute;
  top: 50%;
  left: 50%;
  width: 6px;
  height: 6px;
  background: #00f0ff;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  box-shadow: 0 0 8px #00f0ff;
}
/* Hover effect – only size change, still instant */
button:hover ~ #custom-cursor, .example-btn:hover ~ #custom-cursor, .model-select:hover ~ #custom-cursor {
  width: 44px;
  height: 44px;
  margin-left: -22px;
  margin-top: -22px;
  background: radial-gradient(circle, rgba(0,255,157,0.8), rgba(0,240,255,0.3));
}

/* --- HEADER & rest of styles (unchanged) --- */
header {
  position: relative;
  z-index: 20;
  border-bottom: 2px solid #00f0ff;
  padding: 0 40px;
  height: 90px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: linear-gradient(180deg, rgba(0,240,255,0.08), transparent);
}
.logo { display: flex; align-items: center; gap: 20px; }
.logo-shield {
  width: 55px; height: 55px; display: flex; align-items: center; justify-content: center;
  font-size: 30px; border-radius: 8px;
  background: rgba(0,240,255,0.15);
  border: 2px solid #00f0ff;
  box-shadow: 0 0 12px rgba(0,240,255,0.6);
  animation: pulseLogo 1.5s infinite alternate;
}
@keyframes pulseLogo { to { transform: scale(1.03); box-shadow: 0 0 20px rgba(0,240,255,0.8); } }
.logo-text { font-family: 'Orbitron', sans-serif; font-size: 34px; font-weight: 900; letter-spacing: 5px; color: #fff; text-shadow: 0 0 8px #00f0ff; }
.logo-sub { font-size: 14px; color: #ff00e5; letter-spacing: 6px; text-shadow: 0 0 6px #ff00e5; }

.header-right { display: flex; align-items: center; gap: 30px; }
.model-select {
  background: rgba(0, 0, 0, 0.8); border: 2px solid #ff00e5;
  border-radius: 4px; color: #ff00e5; font-family: 'Share Tech Mono', monospace;
  font-size: 16px; padding: 10px 20px; cursor: pointer;
}
.online-pill {
  display: flex; align-items: center; gap: 12px; background: rgba(0,255,157,0.1);
  border: 2px solid #00ff9d; border-radius: 5px; padding: 10px 20px;
}
.status-dot { width: 12px; height: 12px; border-radius: 50%; background: #00ff9d; box-shadow: 0 0 8px #00ff9d; animation: blip 1s infinite alternate; }
@keyframes blip { to { opacity: 0.3; transform: scale(0.8); } }
.online-txt { font-family: 'Orbitron', sans-serif; font-size: 14px; font-weight: 700; color: #00ff9d; letter-spacing: 3px; }

.stats-strip {
  position: relative;
  z-index: 10;
  display: flex;
  border-bottom: 1px solid rgba(0,240,255,0.3);
  background: rgba(0, 0, 0, 0.6);
}
.stat-card { flex: 1; padding: 20px 30px; display: flex; align-items: center; gap: 20px; border-right: 1px solid rgba(0,240,255,0.3); }
.stat-icon { font-size: 35px; color: #00f0ff; text-shadow: 0 0 8px #00f0ff; }
.stat-val { font-family: 'Orbitron', sans-serif; font-size: 32px; font-weight: 900; color: #fff; text-shadow: 0 0 8px #00f0ff; }
.stat-lbl { font-size: 14px; color: rgba(255,255,255,0.7); letter-spacing: 2px; text-transform: uppercase; margin-top: 4px; }

.container {
  position: relative;
  z-index: 10;
  max-width: 1600px;
  margin: 0 auto;
  padding: 40px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 40px;
  align-items: start;
}
.card {
  background: rgba(4, 10, 20, 0.85);
  border: 1px solid #00f0ff;
  padding: 30px;
  box-shadow: 0 0 10px rgba(0,240,255,0.1);
}
.card-title {
  font-family: 'Orbitron', sans-serif;
  font-size: 18px;
  letter-spacing: 5px;
  color: #00f0ff;
  text-transform: uppercase;
  margin-bottom: 25px;
  border-bottom: 1px solid rgba(0,240,255,0.3);
  padding-bottom: 10px;
}

.example-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 12px;
  max-height: 350px;
  overflow-y: auto;
  padding-right: 10px;
}
.example-btn {
  background: rgba(0,240,255,0.05);
  border: 1px solid rgba(0,240,255,0.3);
  padding: 15px;
  cursor: pointer;
  transition: 0.1s linear;
  text-align: center;
}
.example-btn:hover { background: rgba(0,240,255,0.2); transform: scale(1.02); }
.example-btn.active { background: rgba(255,0,229,0.2); border-color: #ff00e5; }
.ex-icon { font-size: 24px; margin-bottom: 10px; }
.ex-name { font-size: 14px; font-weight: bold; color: #fff; }

.feature-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 15px;
  max-height: 250px;
  overflow-y: auto;
  margin-bottom: 20px;
  padding-right: 10px;
}
.feature-input {
  background: rgba(0, 0, 0, 0.7);
  border: 1px solid rgba(0,240,255,0.5);
  padding: 12px;
  color: #00f0ff;
  font-family: 'Share Tech Mono', monospace;
  font-size: 16px;
  width: 100%;
  outline: none;
}
.feature-input:focus { border-color: #ff00e5; color: #fff; }
.feature-label { font-size: 12px; color: rgba(255,255,255,0.6); letter-spacing: 1px; text-transform: uppercase; margin-bottom: 5px; display: block; }

.predict-btn {
  width: 100%;
  padding: 20px;
  background: rgba(0,240,255,0.1);
  border: 2px solid #00f0ff;
  color: #00f0ff;
  font-family: 'Orbitron', sans-serif;
  font-size: 20px;
  font-weight: 900;
  letter-spacing: 4px;
  cursor: pointer;
  transition: 0.2s;
  text-transform: uppercase;
}
.predict-btn:hover { background: #00f0ff; color: #000; box-shadow: 0 0 15px #00f0ff; }
.predict-btn:disabled { opacity: 0.5; cursor: not-allowed; }

#resultCard { min-height: 700px; display: flex; flex-direction: column; }
#result { flex: 1; display: flex; flex-direction: column; justify-content: center; }
.placeholder { text-align: center; }
.placeholder-icon { font-size: 80px; color: rgba(0,240,255,0.2); animation: pulseLogo 2s infinite; }
.placeholder-txt { font-size: 18px; color: rgba(0,240,255,0.5); letter-spacing: 2px; margin-top: 20px; }

.scanning-wrap { text-align: center; }
.scan-radar {
  width: 140px;
  height: 140px;
  border: 3px solid rgba(0,240,255,0.4);
  border-radius: 50%;
  margin: 0 auto 30px;
  position: relative;
  overflow: hidden;
}
.scan-radar::before {
  content: '';
  position: absolute;
  top: 50%;
  left: 50%;
  width: 70%;
  height: 70%;
  background: linear-gradient(45deg, transparent 50%, #00f0ff 100%);
  transform-origin: 0% 0%;
  animation: radarSpin 0.8s linear infinite;
}
@keyframes radarSpin { 100% { transform: rotate(360deg); } }
.scan-txt { font-family: 'Orbitron', sans-serif; font-size: 22px; color: #00f0ff; letter-spacing: 8px; animation: blink 0.6s infinite alternate; }
@keyframes blink { to { opacity: 0.4; } }

.threat-badge {
  display: inline-block;
  font-family: 'Orbitron', sans-serif;
  font-size: 18px;
  letter-spacing: 5px;
  padding: 12px 28px;
  border: 2px solid;
  margin-bottom: 30px;
  text-transform: uppercase;
}
.threat-badge.benign { color: #00ff9d; border-color: #00ff9d; }
.threat-badge.attack { color: #ff003c; border-color: #ff003c; animation: warningShake 0.3s infinite alternate; }
@keyframes warningShake { from { transform: translateX(-2px); } to { transform: translateX(2px); } }

.result-class { font-family: 'Orbitron', sans-serif; font-size: 40px; font-weight: 900; letter-spacing: 3px; margin-bottom: 15px; text-transform: uppercase; }
.result-desc { font-size: 18px; color: #fff; margin-bottom: 40px; opacity: 0.9; }

.conf-pct { font-family: 'Orbitron', sans-serif; font-size: 32px; }
.conf-track { height: 12px; background: rgba(0,0,0,0.8); border: 1px solid rgba(255,255,255,0.2); margin-top: 10px; margin-bottom: 40px; }
.conf-fill { height: 100%; transition: width 0.8s cubic-bezier(0.2, 0.9, 0.4, 1.1); }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.5); }
::-webkit-scrollbar-thumb { background: #00f0ff; border-radius: 3px; }
</style>
</head>
<body>

<div id="bgCanvas"></div>
<div class="grid-floor"></div>
<div class="scanlines"></div>
<div id="custom-cursor"></div>

<header>
  <div class="logo">
    <div class="logo-shield">🛡️</div>
    <div>
      <div class="logo-text">IDS COMMAND</div>
      <div class="logo-sub">NEURAL THREAT ANALYSIS</div>
    </div>
  </div>
  <div class="header-right">
    <select class="model-select" id="modelSelect" onchange="switchModel(this.value)">__MODEL_OPTIONS__</select>
    <div class="online-pill">
      <div class="status-dot"></div>
      <span class="online-txt" id="modelBadge">ACTIVE</span>
    </div>
  </div>
</header>

<div class="stats-strip">
  <div class="stat-card"><div class="stat-icon">⚡</div><div><div class="stat-val" id="nclasses">--</div><div class="stat-lbl">Attack Classes</div></div></div>
  <div class="stat-card"><div class="stat-icon">📡</div><div><div class="stat-val" id="nfeatures">--</div><div class="stat-lbl">Features</div></div></div>
  <div class="stat-card"><div class="stat-icon">🔍</div><div><div class="stat-val" id="predcount">0</div><div class="stat-lbl">Scans</div></div></div>
</div>

<div class="container">
  <div style="display:flex; flex-direction:column; gap: 40px">
    <div class="card">
      <div class="card-title">TRAFFIC PAYLOAD INJECTION</div>
      <div class="example-grid" id="exampleGrid"></div>
    </div>
    <div class="card">
      <div class="card-title">LIVE TELEMETRY OVERRIDE</div>
      <div class="feature-grid" id="featureGrid"></div>
      <button class="predict-btn" id="predictBtn" onclick="runPredict()">EXECUTE THREAT SCAN</button>
    </div>
  </div>
  <div class="card" id="resultCard">
    <div class="card-title">ANALYSIS OUTPUT TERMINAL</div>
    <div id="result">
      <div class="placeholder">
        <div class="placeholder-icon">📟</div>
        <div class="placeholder-txt">AWAITING DATALINK...<br>INJECT PAYLOAD TO COMMENCE SCAN.</div>
      </div>
    </div>
  </div>
</div>

<script>
// ========== THREE.JS BACKGROUND (unchanged) ==========
(function initThree() {
  const container = document.getElementById('bgCanvas');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x030508);
  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
  camera.position.set(0, 4, 18);
  camera.lookAt(0, 0, 0);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(window.devicePixelRatio);
  container.appendChild(renderer.domElement);
  const knotGeo = new THREE.TorusKnotGeometry(2.2, 0.45, 180, 24, 3, 4);
  const knotMat = new THREE.MeshStandardMaterial({ color: 0x00d4ff, emissive: 0x004466, roughness: 0.3, metalness: 0.8 });
  const knot = new THREE.Mesh(knotGeo, knotMat);
  scene.add(knot);
  const wireMat = new THREE.MeshBasicMaterial({ color: 0x00ff9d, wireframe: true, transparent: true, opacity: 0.25 });
  const knotWire = new THREE.Mesh(knotGeo, wireMat);
  scene.add(knotWire);
  const orbGroup = [];
  const orbGeo = new THREE.SphereGeometry(0.25, 8, 8);
  for (let i = 0; i < 40; i++) {
    const mat = new THREE.MeshStandardMaterial({ color: 0xff00e5, emissive: 0x330033 });
    const orb = new THREE.Mesh(orbGeo, mat);
    orb.position.x = (Math.random() - 0.5) * 20;
    orb.position.y = (Math.random() - 0.5) * 12;
    orb.position.z = (Math.random() - 0.5) * 15 - 5;
    orb.userData = { speedX: (Math.random() - 0.5) * 0.008, speedY: (Math.random() - 0.5) * 0.008, speedZ: (Math.random() - 0.5) * 0.008 };
    scene.add(orb);
    orbGroup.push(orb);
  }
  const ambient = new THREE.AmbientLight(0x222222);
  scene.add(ambient);
  const light1 = new THREE.PointLight(0x00d4ff, 0.8, 30);
  light1.position.set(4, 5, 6);
  scene.add(light1);
  const light2 = new THREE.PointLight(0xff00e5, 0.6, 30);
  light2.position.set(-3, 4, 5);
  scene.add(light2);
  let time = 0;
  function animate() {
    requestAnimationFrame(animate);
    time += 0.008;
    knot.rotation.x = time * 0.4;
    knot.rotation.y = time * 0.6;
    knotWire.rotation.x = time * 0.4;
    knotWire.rotation.y = time * 0.6;
    orbGroup.forEach(orb => {
      orb.position.x += orb.userData.speedX;
      orb.position.y += orb.userData.speedY;
      orb.position.z += orb.userData.speedZ;
      if (Math.abs(orb.position.x) > 12) orb.userData.speedX *= -1;
      if (Math.abs(orb.position.y) > 8) orb.userData.speedY *= -1;
      if (Math.abs(orb.position.z) > 12) orb.userData.speedZ *= -1;
      orb.rotation.x += 0.02;
      orb.rotation.y += 0.03;
    });
    camera.position.x += (0 - camera.position.x) * 0.02;
    camera.position.y += (0 - camera.position.y) * 0.02;
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
  }
  animate();
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });
})();

// ========== PERFECT CURSOR TRACKING (GPU accelerated) ==========
const cursor = document.getElementById('custom-cursor');
function updateCursor(e) {
  // Use transform3d for smooth GPU movement, no layout thrashing
  cursor.style.transform = `translate3d(${e.clientX}px, ${e.clientY}px, 0)`;
}
document.addEventListener('mousemove', updateCursor);

// Hover effect (size change) – no transition, instant
const interactive = document.querySelectorAll('button, .example-btn, .model-select');
interactive.forEach(el => {
  el.addEventListener('mouseenter', () => {
    cursor.style.width = '44px';
    cursor.style.height = '44px';
    cursor.style.marginLeft = '-22px';
    cursor.style.marginTop = '-22px';
  });
  el.addEventListener('mouseleave', () => {
    cursor.style.width = '32px';
    cursor.style.height = '32px';
    cursor.style.marginLeft = '-16px';
    cursor.style.marginTop = '-16px';
  });
});

// ========== APP LOGIC (unchanged) ==========
var EXAMPLES = __EXAMPLES_JSON__;
var ATTACK_INFO = __ATTACK_INFO_JSON__;
var CLASSES = __CLASSES_JSON__;
var ACTIVE_MODEL = "__ACTIVE_MODEL__";
var N_FEATURES = __N_FEATURES__;
var predCount = 0, currentFeatures = {};

function countUp(el, target) {
  let cur = 0, inc = target / 45;
  let iv = setInterval(() => {
    cur += inc;
    if (cur >= target) { cur = target; clearInterval(iv); }
    el.textContent = Math.floor(cur);
  }, 16);
}
countUp(document.getElementById("nclasses"), CLASSES.length);
countUp(document.getElementById("nfeatures"), N_FEATURES);
document.getElementById("modelSelect").value = ACTIVE_MODEL;

var exGrid = document.getElementById("exampleGrid");
var sortedClasses = Object.keys(EXAMPLES).sort();
sortedClasses.forEach(name => {
  let info = ATTACK_INFO[name] || { icon: "⚠️" };
  let btn = document.createElement("div");
  btn.className = "example-btn";
  btn.id = "ex_" + name.replace(/[^a-zA-Z0-9]/g, "_");
  btn.innerHTML = `<div class="ex-icon">${info.icon || "⚠️"}</div><div class="ex-name">${name}</div>`;
  btn.addEventListener("click", () => loadExample(name));
  exGrid.appendChild(btn);
});

function buildInputs(features) {
  let fg = document.getElementById("featureGrid");
  fg.innerHTML = "";
  currentFeatures = {};
  Object.keys(features).forEach(k => {
    let v = features[k];
    currentFeatures[k] = v;
    let wrap = document.createElement("div");
    wrap.innerHTML = `
      <label class="feature-label">${k.replace(/_/g, ' ')}</label>
      <input type="number" class="feature-input" id="feat_${k}" value="${v}" step="any">
    `;
    let inp = wrap.querySelector('input');
    inp.addEventListener("change", () => { currentFeatures[k] = parseFloat(inp.value) || 0; });
    fg.appendChild(wrap);
  });
}

function loadExample(name) {
  document.querySelectorAll(".example-btn").forEach(b => b.classList.remove("active"));
  let btn = document.getElementById("ex_" + name.replace(/[^a-zA-Z0-9]/g, "_"));
  if (btn) btn.classList.add("active");
  buildInputs(EXAMPLES[name]);
}
if (sortedClasses.length) loadExample(sortedClasses[0]);

async function switchModel(m) {
  try {
    let res = await fetch("/switch-model", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_type: m }) });
    let d = await res.json();
    if (d.active_model) ACTIVE_MODEL = d.active_model;
  } catch(e) { console.error(e); }
}

async function runPredict() {
  let btn = document.getElementById("predictBtn");
  btn.disabled = true;
  btn.textContent = 'SCANNING...';
  document.getElementById("result").innerHTML = `
    <div class="scanning-wrap">
      <div class="scan-radar"></div>
      <div class="scan-txt">ANALYZING PACKETS</div>
    </div>`;
  
  Object.keys(currentFeatures).forEach(k => {
    let el = document.getElementById("feat_"+k);
    if (el) currentFeatures[k] = parseFloat(el.value) || 0;
  });
  
  await new Promise(resolve => setTimeout(resolve, 2000));
  
  try {
    let res = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ features: currentFeatures }) });
    let data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Server Error");
    showResult(data);
    predCount++;
    document.getElementById("predcount").textContent = predCount;
  } catch(e) {
    document.getElementById("result").innerHTML = `<div style="text-align:center;color:#ff003c;font-size:22px;">ERROR: ${e.message}</div>`;
  }
  btn.disabled = false;
  btn.textContent = 'EXECUTE THREAT SCAN';
}

function showResult(data) {
  let info = ATTACK_INFO[data.predicted_class] || { icon: "⚠️", desc: "Unknown anomaly detected." };
  let isBenign = data.predicted_class.toUpperCase().includes("BENIGN");
  let pct = Math.round(data.confidence * 100);
  let confColor, confGlow;
  if (pct >= 80) { confColor = "#ff003c"; confGlow = "rgba(255,0,60,0.8)"; }
  else if (pct >= 50) { confColor = "#ffea00"; confGlow = "rgba(255,234,0,0.7)"; }
  else { confColor = "#00ff9d"; confGlow = "rgba(0,255,157,0.6)"; }
  let threatClass = isBenign ? "benign" : "attack";
  let threatText = isBenign ? "SYSTEM SECURE : NO THREAT" : "THREAT DETECTED";
  let html = `<div>
    <div class="threat-badge ${threatClass}">${threatText}</div>
    <div class="result-class" style="color:${confColor}; text-shadow: 0 0 15px ${confGlow}">${data.predicted_class}</div>
    <div class="result-desc">${info.desc || ""}</div>
    <div style="font-size:13px; letter-spacing:2px;">CONFIDENCE MATRIX</div>
    <div class="conf-pct" style="color:${confColor}">${pct}%</div>
    <div class="conf-track"><div class="conf-fill" style="width:${pct}%; background:${confColor}; box-shadow:0 0 8px ${confGlow}"></div></div>`;
  if (data.top3 && data.top3.length) {
    html += `<div style="margin-top:35px; border-top:1px solid rgba(0,240,255,0.3); padding-top:18px;">
      <div style="margin-bottom:12px; letter-spacing:2px;">SECONDARY VECTORS</div>`;
    data.top3.forEach(item => {
      let p = Math.round((item.prob || 0) * 100);
      html += `<div style="display:flex; justify-content:space-between; margin-bottom:8px;"><span>${item.class}</span><span style="color:#00f0ff">${p}%</span></div>`;
    });
    html += `</div>`;
  }
  html += `</div>`;
  document.getElementById("result").innerHTML = html;
}
</script>
</body>
</html>
"""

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
    model_labels = {"lgbm": "LightGBM", "rf": "Random Forest", "lr": "Logistic Regression", "mlp": "Deep Neural Net"}
    options_html = "".join(f'<option value="{m}" {"selected" if m==STATE["model_type"] else ""}>{model_labels.get(m, m.upper())}</option>' for m in AVAILABLE_MODELS)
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
    model_type = record.model_type or STATE["model_type"]
    if model_type not in AVAILABLE_MODELS:
        raise HTTPException(400, f"Model {model_type} not loaded")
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