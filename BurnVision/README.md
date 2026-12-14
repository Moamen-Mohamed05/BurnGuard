# BurnVision — Clinical Burn Severity Assessment Platform

**BurnVision** is an interpretable, lightweight Computer Vision web application built with **Python** and **NiceGUI** for classifying skin burn severity into three clinical categories:

- **First-degree Burn** (Superficial / Epidermal)
- **Second-degree Burn** (Partial-Thickness / Dermal)
- **Third-degree Burn** (Full-Thickness / Subcutaneous Involvement)

Unlike black-box Deep Learning models, BurnVision uses traditional **Digital Image Processing (DIP)** and six trained classifiers. The shared feature pipeline extracts **46 base descriptors**, engineers the exact **107 model inputs**, and reports live inference and benchmark results from `models/burn_model_bundle.joblib` and `models/all_models_evaluation.json`.

---

## Project Architecture

```text
BurnVision/
├── main.py                     # NiceGUI application entry point & route registration
├── config.py                   # Paths, clinical classes, model registry, upload constraints
├── state.py                    # Per-session state container & shared service singletons
├── requirements.txt            # Python package dependencies
│
├── pages/
│   ├── dashboard.py            # Overview Dashboard (KPIs, distribution, history, model summary)
│   ├── classification.py       # Image upload, validation, live inference, reset
│   ├── processing.py           # Interactive 12-stage OpenCV DIP pipeline visualizer
│   ├── features.py             # Real 107 model inputs (Color, Shape, Texture)
│   ├── model_comparison.py     # Trained bundle validation metrics and confusion matrix
│   └── about.py                # Methodology, limitations & live model integration status
│
├── services/
│   ├── image_processor.py      # 12-stage OpenCV DIP pipeline + image validation
│   ├── feature_extractor.py    # Shared 46-to-107 real feature extraction pipeline
│   ├── model_loader.py         # Active trained bundle and feature importance loader
│   ├── prediction_service.py   # End-to-end live model inference
│   └── sample_data.py          # Live validation metadata & synthetic DIP test image
│
├── components/
│   ├── layout.py               # Shared page shell (dark theme, sidebar, header, CSS)
│   ├── sidebar.py              # Persistent sidebar navigation & pipeline status card
│   ├── navbar.py               # Top header bar, mobile drawer toggle, live model status
│   ├── metric_cards.py         # KPI cards, status pills, medical disclaimer banner
│   └── charts.py               # Dark-theme Plotly chart builders
│
├── models/                     # Unified six-model bundle and evaluation report
├── data/                       # Supporting project data
└── assets/
    ├── styles.css              # Medical AI dark theme CSS
    └── logo.png                # BurnVision application logo
```

---

## Installation & Virtual Environment Setup

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python main.py
```

By default, NiceGUI starts on `http://127.0.0.1:8085` (or automatically selects the next available local port, or set `BURNVISION_PORT`).

Run the trained pipeline regression tests with:

```powershell
py -3.13 -m unittest discover -s tests
```

---

## Trained Models & Evaluation

`models/burn_model_bundle.joblib` contains the trained ExtraTrees, natural-weight
ExtraTrees, Random Forest, Soft Voting, LightGBM, and XGBoost pipelines. The
default classifier is selected from `best_model_key` in
`models/all_models_evaluation.json` (currently balanced ExtraTrees). The Model
Evaluation page displays the full benchmark, per-class results, confusion
matrices, and model-specific feature importances from that report.

The shared feature pipeline uses `services/dip_engine-v2.py` and the bundle's
ordered feature names to generate 46 base descriptors and 107 engineered values
for both Feature Analysis and prediction. Install requirements to include the
LightGBM and XGBoost backends needed to load the unified model bundle.


---

## Medical Disclaimer

BurnVision is an academic and research prototype developed for a university Computer Vision project. It is **not** a certified medical device and must **never** be used for clinical diagnosis, triage, or treatment decisions.
