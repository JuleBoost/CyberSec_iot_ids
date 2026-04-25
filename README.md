# IoT Intrusion Detection System (IDS)
## Streaming IoT Intrusion Detection with Drift Monitoring

A production-ready machine learning pipeline for detecting suspicious or malicious IoT network traffic using the **CICIoT2023 dataset**.

---
Download the Dataset (cleaned+aggregated etc..) used for training: 
## Dataset
Download: [enhanced_data1.csv](https://drive.google.com/file/d/1E2m7QWelCGM4ABUDxczzuC5rXmHlpkTb/view?usp=drive_link)
Or run the first notebook cell — downloads automatically.
---

## 📋 Project Overview

This project implements a complete intrusion detection system that:
- **Detects** malicious IoT network traffic across 26+ attack classes
- **Trains** multiple models (Logistic Regression, Random Forest, LightGBM, MLP Neural Network)
- **Serves** predictions via FastAPI interactive web interface
- **Monitors** data drift and model performance over time
- **Focuses** on security metrics (Macro F1, per-class recall, false positive rate)

### Why This Matters
High accuracy alone is misleading in security. A model predicting mostly "benign" can seem accurate but miss rare attacks. This project prioritizes **Macro F1** (equal weight to all classes) and per-class recall—essential for real intrusion detection.

---

## 🎯 Key Results

| Model | Macro F1 | Accuracy | Precision | Recall |
|-------|----------|----------|-----------|--------|
| Logistic Regression | ~0.55 | ~0.85 | ~0.60 | ~0.55 |
| Random Forest | ~0.70 | ~0.92 | ~0.72 | ~0.70 |
| **LightGBM** | **~0.75** | **~0.94** | **~0.76** | **~0.75** |
| MLP (PyTorch) | ~0.68 | ~0.90 | ~0.70 | ~0.68 |

**Best Model:** LightGBM with early stopping on validation loss

---

## 🏗️ Project Structure

```
CyberSec/
├── iot_ids_pipeline New V2.ipynb       # Main pipeline (all 8 steps)
├── app/
│   └── main.py                         # FastAPI server
├── Dockerfile                          # Docker configuration
├── requirements.txt
├── requirements-inference.txt                    # Python dependencies
├── README.md                           # This file
├── enhanced_data1.csv                  # Processed dataset (26 classes)
├── examples.json                       # Real samples per class (for UI)
├── attack_info.json                    # Attack descriptions & colors
├── label_encoder.pkl                   # Fitted label encoder
├── scaler.pkl                          # StandardScaler (for LR/MLP)
├── lgbm_model.pkl                      # Best trained model
├── rf_model.pkl                        # Random Forest
├── lr_model.pkl                        # Logistic Regression
├── mlp_model.pt                        # PyTorch neural network
└── dataset/
    └── merged/MERGED_CSV/             # Original raw datasets (60 CSV files)
```

---

## 🚀 Quick Start

### Option 1: Docker (Recommended - No Installation Required)

```bash
# Pull and run
docker run -p 8000:8000 juleboost/iot-ids:latest

# Open browser
# http://127.0.0.1:8000
```

### Option 2: Local Python (Manual Setup)

#### Prerequisites
- Python 3.10+
- pip or conda

#### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd CyberSec

# Install dependencies
pip install -r requirements.txt

# Start the FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Access the Web Interface
Open your browser:
```
http://127.0.0.1:8000
```

Auto-generated API docs:
```
http://127.0.0.1:8000/docs
```

---

## 🛠️ Troubleshooting — "Could not import module app.main"

If uvicorn can't find the app, try these fixes in order:

### Fix 1 — Wrong directory (most common)
You must run uvicorn from the `CyberSec/` root, **not** from inside `app/`.
```bash
# ✅ Correct
cd CyberSec
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# ❌ Wrong — running from inside app/ will fail
cd CyberSec/app
uvicorn app.main:app ...
```

### Fix 2 — Use `python -m uvicorn` instead
Some Python/uvicorn version combinations resolve modules differently. This form is more reliable:
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Fix 3 — Virtual environment
If you're not using a venv, packages may be missing or shadowed by system Python. Create and activate one:
```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements-inference.txt

# Launch
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Fix 4 — Explicit Python path
If you have multiple Python versions installed, make sure uvicorn and your packages are on the same Python:
```bash
# Check which python is being used
python --version
where python      # Windows
which python      # Mac/Linux

# Run with explicit python (replace with your actual path if needed)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Fix 5 — Missing model files
The server needs these files in `CyberSec/` to start:
```
scaler.pkl
label_encoder.pkl
lgbm_model.pkl
rf_model.pkl
lr_model.pkl
examples.json
attack_info.json
```
If any are missing, run the full notebook (`iot_ids_pipeline New V2.ipynb`) first to generate them, or copy them from the original machine.

---

## 📡 Using the API

### Web Interface
1. Select a **traffic example** (benign or attack type)
2. **Edit features** if needed (network flow characteristics)
3. Click **ANALYZE TRAFFIC**
4. View the detected threat, confidence, and top 3 predictions

### Programmatic (Python)

```python
import requests
import json

# Example: Send a feature vector for prediction
features = {
    "Bwd_Packet_Length_Mean": 123.45,
    "Fwd_Avg_Bytes_Bulk": 456.78,
    # ... other features ...
}

response = requests.post(
    'http://127.0.0.1:8000/predict',
    json={'features': features}
)

prediction = response.json()
print(f"Predicted: {prediction['predicted_class']}")
print(f"Confidence: {prediction['confidence']:.2%}")
print(f"Top 3: {prediction['top3']}")
```

### cURL

```bash
# Health check
curl http://127.0.0.1:8000/health

# Prediction (requires valid JSON with all features)
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {...}}'
```

---

## 🔬 Pipeline Overview

### Step 1: Ingest & Validate
- Loads `enhanced_data1.csv` (26 attack classes)
- Combines original CICIoT2023 tiered subset + SMOTE-augmented synthetic samples
- Validates schema, checks missing values, measures class balance

### Step 2: Safe Train/Validation/Test Splits
- **70% Train** | **15% Validation** | **15% Test**
- Stratified to ensure all classes in all splits
- Prevents leakage from similar records appearing in both train & test

### Step 3: Preprocessing
- Fixes infinity/NaN using train-only medians
- StandardScaler fit only on training data
- Leakage check: no feature has >0.95 correlation with label

### Step 4: Logistic Regression Baseline
- Reference point before stronger models
- Class weights balanced to handle imbalance
- Macro F1: ~0.55

### Step 5: Stronger Models
- **Random Forest**: 150 trees, max_depth=20, balanced class weights
- **LightGBM**: 500 estimators, early stopping on validation loss
- **MLP (PyTorch)**: 4-layer network (512→256→128→64), batch norm, dropout

### Step 6: Final Model Comparison
- Ranked by test Macro F1 (not accuracy)
- LightGBM wins at ~0.75
- Confusion matrices saved for analysis

### Step 7: FastAPI Inference Endpoint
- Interactive web UI at `127.0.0.1:8000`
- Real examples (1 per class) loaded from training data
- Supports all 4 models via live UI dropdown selector

### Step 8: Drift Monitoring
- **Feature drift**: z-score of batch mean vs baseline (threshold: z > 3)
- **Class mix drift**: shift in predicted class proportions (threshold: >10 percentage points)
- **Alert rate spike**: increase in non-benign predictions (threshold: >2x baseline)
- Simulated on 10 mini-batches with trend analysis

---

## 🐳 Docker Setup

### Run from Docker Hub (Recommended)
```bash
docker run -p 8000:8000 juleboost/iot-ids:latest
```

### Build Locally
```bash
docker build -t iot-ids:latest .
docker run -p 8000:8000 iot-ids:latest
```

### Push to Docker Hub
```bash
docker build -t juleboost/iot-ids:latest .
docker login
docker push juleboost/iot-ids:latest
```

---

## 📊 Attack Classes (26 total)

| Category | Examples |
|----------|----------|
| **DDoS** | DDoS-ICMP_Flood, DDoS-UDP_Flood, DDoS-SYN_Flood, DDoS-HTTP_Flood, DDoS-SlowLoris |
| **DoS** | DoS-UDP_Flood, DoS-TCP_Flood, DoS-HTTP_Flood |
| **Reconnaissance** | Recon-PingSweep, Recon-PortScan, Recon-OSScan, VulnerabilityScan |
| **Web Attacks** | SqlInjection, XSS, CommandInjection, Uploading_Attack, BrowserHijacking |
| **Malware/Backdoor** | Backdoor_Malware |
| **Spoofing/MITM** | DNS_Spoofing, MITM-ArpSpoofing, DictionaryBruteForce |
| **Botnet** | Mirai-greeth_flood, Mirai-greip_flood, Mirai-udpplain |

---

## 🔧 Configuration


### Model Selection
The web interface includes a model selector dropdown — switch between LightGBM, Random Forest, and Logistic Regression directly from the UI without restarting.

To override the default model (lgbm) on startup:
```bash
export IDS_MODEL_TYPE=lgbm   # or: lr, rf, mlp
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Port & Host
- **Default:** `127.0.0.1:8000` (local only)
- **Docker:** `0.0.0.0:8000` (all interfaces)

---

## 📈 Monitoring & Metrics

The pipeline tracks:
- **Macro F1**: Equally weights all classes (best for imbalanced data)
- **Per-class Recall**: Ensures rare attacks aren't missed
- **Confusion Matrices**: Visualize misclassifications
- **Benign FPR**: False positive rate on benign traffic (must stay low)
- **Drift Signals**: Feature distribution, class mix, alert rate

---

## 🛠️ Dependencies

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
lightgbm>=3.3.0
torch>=2.0.0
fastapi>=0.95.0
uvicorn>=0.21.0
joblib>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
imbalanced-learn>=0.10.0
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 📝 Notebook Walkthrough

Open `iot_ids_pipeline New V2.ipynb` in Jupyter:
```bash
jupyter notebook
```

Each cell is documented with:
- Step number and description
- Rationale for choices
- Key metrics and plots
- Model comparison tables

---

## 🎓 What You'll Learn

1. **Imbalanced Classification**: Why accuracy is misleading, how to use Macro F1
2. **ML Pipeline Design**: Safe splits, leakage prevention, train-only preprocessing
3. **Model Comparison**: Logistic regression, tree ensembles, neural networks
4. **Production Deployment**: FastAPI, interactive UIs, API design
5. **Drift Monitoring**: Feature distributions, class shift, alert-rate tracking
6. **Security Mindset**: False positives, false negatives, per-class recall

---

## 📚 References

- **CICIoT2023 Dataset**: [UNB CIC Datasets](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
- **Paper**: Sharafaldin et al., "CICIoT2023: A Comprehensive IoT Network Intrusion Detection Dataset" (MDPI Sensors, 2023)
- **FastAPI**: [Official Docs](https://fastapi.tiangolo.com)
- **LightGBM**: [Documentation](https://lightgbm.readthedocs.io)

---

## 📄 License

Academic use only. Dataset provided by the University of New Brunswick (UNB).

---

## 👥 Contact

For questions about this implementation, refer to the project documentation or GitHub issues.

---

**Last Updated:** April 2026 | **Status:** Production-Ready
