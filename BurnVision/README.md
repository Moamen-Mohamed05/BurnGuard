# BurnVision — Clinical Burn Severity Assessment Platform

**BurnVision** is an interpretable, lightweight Computer Vision web application built with **Python** and **NiceGUI** for classifying skin burn severity into three clinical categories:

- **First-degree Burn** (Superficial / Epidermal)
- **Second-degree Burn** (Partial-Thickness / Dermal)
- **Third-degree Burn** (Full-Thickness / Subcutaneous Involvement)

Unlike black-box Deep Learning models, BurnVision relies on traditional **Digital Image Processing (DIP)** and **classical Machine Learning** classifiers trained on **46 handcrafted features** across Color, Shape, and Texture.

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
│   ├── classification.py       # Image upload, validation, ML/Demo inference, reset
│   ├── processing.py           # Interactive 12-stage OpenCV DIP pipeline visualizer
│   ├── features.py             # 46 handcrafted feature slots (Color, Shape, Texture)
│   ├── model_comparison.py     # Classifier benchmark & confusion matrix heatmaps
│   └── about.py                # Methodology, limitations & live model integration status
│
├── services/
│   ├── image_processor.py      # 12-stage OpenCV DIP pipeline + image validation
│   ├── feature_extractor.py    # 46-feature extraction contract & schema loader
│   ├── model_loader.py         # Configurable .joblib classifier & scaler loader
│   ├── prediction_service.py   # End-to-end prediction orchestrator + DEMO MODE fallback
│   └── sample_data.py          # Labeled sample data & synthetic phantom image generator
│
├── components/
│   ├── layout.py               # Shared page shell (dark theme, sidebar, header, CSS)
│   ├── sidebar.py              # Persistent sidebar navigation & pipeline status card
│   ├── navbar.py               # Top header bar, mobile drawer toggle, DEMO badge
│   ├── metric_cards.py         # KPI cards, status pills, medical disclaimer banner
│   └── charts.py               # Dark-theme Plotly chart builders
│
├── models/                     # Drop trained .joblib models, scaler, and feature_schema.json here
├── data/                       # Drop optional model_evaluation.json benchmark results here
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

> **Note:** When integrating trained XGBoost or LightGBM `.joblib` models, ensure `xgboost` and/or `lightgbm` are uncommented and installed from `requirements.txt`.

### 3. Run the Application

```bash
python main.py
```

By default, NiceGUI starts on `http://127.0.0.1:8085` (or automatically selects the next available local port, or set `BURNVISION_PORT`).

---

## Connecting Trained ML Models Later

BurnVision separates UI, image processing, feature extraction, and model loading so you can connect your trained pipeline without redesigning the frontend:

1. **Place Trained Classifiers in `models/`:**
   - `models/xgboost_model.joblib`
   - `models/lightgbm_model.joblib`
   - `models/decision_tree_model.joblib`
   - `models/logistic_regression_model.joblib`
2. **Place Optional Training Scaler:**
   - `models/feature_scaler.joblib` (if `StandardScaler` or another transformer was fitted during training).
3. **Provide Exact 46-Feature Schema & Extractor:**
   - Add `models/feature_schema.json` defining the exact 46 feature names and categories (`Color`, `Shape`, `Texture`) in training order.
   - Implement `FeatureExtractor._compute_real_features(bundle)` in `services/feature_extractor.py` to return a `(46,)` NumPy array matching that order.
4. **Provide Real Test Evaluation Metrics (Optional):**
   - Export real test metrics and 3x3 confusion matrices to `data/model_evaluation.json` (see `data/README.md`).

Until those artifacts are connected, BurnVision transparently operates in **DEMO MODE** and clearly labels all simulated outputs.

---

## Medical Disclaimer

BurnVision is an academic and research prototype developed for a university Computer Vision project. It is **not** a certified medical device and must **never** be used for clinical diagnosis, triage, or treatment decisions.
