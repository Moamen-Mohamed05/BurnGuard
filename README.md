# BurnGuard / BurnVision

BurnGuard is a computer vision and machine learning project for classifying skin burn
images as **first-degree**, **second-degree**, or **third-degree** burns. The repository
contains the trained model artifacts, training scripts, supporting image-processing
components, and the **BurnVision** interactive web application.

> **Medical disclaimer:** BurnVision is a university research and academic prototype.
> It is not a certified medical device and must not be used for diagnosis, triage,
> treatment decisions, or any real clinical workflow.

## Features

- Upload or preview `.jpg`, `.jpeg`, and `.png` burn images.
- Run live inference with a unified six-model model bundle.
- Compare ExtraTrees, Random Forest, Soft Voting, LightGBM, and XGBoost results.
- Visualize 12 stages of the OpenCV digital image processing pipeline.
- Inspect the extracted 46 base descriptors and 107 engineered model inputs.
- Review model benchmark metrics, confusion matrices, and feature importances.
- Use browser-session state to keep each analysis separate.

## How It Works

1. The uploaded image is validated and resized to the configured 256 x 256 target.
2. OpenCV preprocessing generates enhanced color, edge, threshold, and morphology views.
3. The DIP feature pipeline extracts 46 base features covering color, shape, edges, and texture.
4. Domain-specific feature engineering expands the vector to 107 ordered model inputs.
5. The selected trained pipeline predicts class probabilities for:
   - First-degree burn
   - Second-degree burn
   - Third-degree burn

The live application uses the trained artifacts in `BurnVision/models/` and the shared
implementation in `BurnVision/services/`.

## Repository Structure

```text
BurnGuard-main/
├── BurnVision/                 # NiceGUI web application
│   ├── main.py                 # Application entry point
│   ├── config.py               # Paths, routes, model registry, upload limits
│   ├── state.py                # Session and shared service state
│   ├── requirements.txt        # Application dependencies
│   ├── components/             # Layout, navigation, cards, and charts
│   ├── pages/                  # Overview, classification, DIP, features, and reports
│   ├── services/               # Image processing, feature extraction, and inference
│   ├── models/                 # Unified model bundle and evaluation JSON
│   ├── data/                   # Supporting evaluation artifacts
│   ├── assets/                 # Logo and application styles
│   └── tests/                  # Live pipeline regression tests
├── Member1/                    # Member 1 color-preparation pipeline
├── member2/                    # Member 2 edge and morphology pipeline
├── Member3/                    # Member 3 feature extraction outputs
├── Member4_Training/           # Training and model-export scripts
└── skin burn dataset/          # Training, validation, and test image data
```

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux
- Enough memory to load OpenCV and the trained scikit-learn model bundle

Recommended: Python 3.11 or 3.12 for a straightforward package setup.

## Installation

From the repository root:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r BurnVision\requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r BurnVision/requirements.txt
```

## Run the Application

```bash
cd BurnVision
python main.py
```

Open `http://127.0.0.1:8085` in a browser. The app scans up to 20 nearby ports if
port 8085 is unavailable and prints the active address.

Useful environment variables:

```text
BURNVISION_PORT=8085
BURNVISION_NO_BROWSER=1
```

Set `BURNVISION_PORT` to choose the preferred port. Set
`BURNVISION_NO_BROWSER=1` to start the server without opening a browser window.

## Application Pages

- **Overview:** project KPIs, model status, class distribution, and analysis history.
- **Burn Classification:** upload an image and run live model prediction.
- **Image Processing:** inspect the preprocessing, edge, threshold, and morphology stages.
- **Feature Extraction:** inspect 46 base values and 107 engineered inputs.
- **Model Evaluation:** compare six trained pipelines and view benchmark data.
- **About & Methodology:** review project methodology and limitations.

## Tests

Run the app-level regression tests from the application directory:

```bash
cd BurnVision
python -m unittest discover -s tests
```

The tests verify model bundle loading, the 46-to-107 feature contract, synthetic
image prediction, evaluation metadata, and label normalization.

## Training

The training workflow is implemented in `Member4_Training/train_models.py`. It:

- Loads the 46-feature CSV in `Member3/member3_outputs/`
- Engineers 107 model inputs
- Prevents augmented copies from leaking across train/evaluation groups
- Benchmarks six model configurations
- Exports the unified bundle and evaluation report

The final CLI model test script is `Member4_Training/test_model.py`:

```bash
cd Member4_Training
python test_model.py
python test_model.py --batch
python test_model.py path/to/image.jpg
```

## Model and Dataset Artifacts

- `BurnVision/models/burn_model_bundle.joblib` contains the trained pipelines and
  ordered feature contracts.
- `BurnVision/models/all_models_evaluation.json` contains the benchmark and ranking.
- `skin burn dataset/train/` and `skin burn dataset/valid/` contain organized training
  and validation data.
- `skin burn dataset/test/` contains test images.
- Some dataset folders contain augmented copies; training uses filename-based grouping
  to reduce leakage from the same source image.

## Troubleshooting

**Port already in use:** set `BURNVISION_PORT=8090` or stop the process using 8085.

**The model bundle does not load:** run the app from `BurnVision/` or install the
repository requirements; model loading relies on the relative artifact paths.

**Missing LightGBM or XGBoost:** run
`python -m pip install -r BurnVision/requirements.txt`.

**JPEG or PNG upload is rejected:** confirm that the image is at least 64 x 64 pixels,
is no larger than 10 MB, and has a supported extension.

## License

No repository license is currently declared. Academic or third-party use should not
be assumed to grant redistribution or commercial-use rights.