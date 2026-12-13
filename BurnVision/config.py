"""Central configuration for the BurnVision application."""

from pathlib import Path

# Base paths
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR: Path = BASE_DIR / "data"

# Application metadata
APP_NAME: str = "BurnVision"
APP_SUBTITLE: str = "Clinical Burn Severity Assessment"
APP_VERSION: str = "1.0.0"
APP_PORT: int = 8085
APP_HOST: str = "127.0.0.1"

# Supported image upload constraints
ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
ALLOWED_MIME_TYPES: tuple[str, ...] = ("image/jpeg", "image/png")
MAX_UPLOAD_SIZE_MB: int = 10
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIMENSION: int = 64

# Preprocessing target size (configurable to match training pipeline)
PREPROCESS_TARGET_SIZE: tuple[int, int] = (256, 256)

# Clinical target classes
BURN_CLASSES: tuple[str, ...] = (
    "First-degree Burn",
    "Second-degree Burn",
    "Third-degree Burn",
)

CLASS_METADATA: dict[str, dict[str, str]] = {
    "First-degree Burn": {
        "short": "1st Degree",
        "clinical_layer": "Superficial (Epidermis)",
        "color": "#38bdf8",
        "badge_bg": "rgba(56, 189, 248, 0.14)",
        "description": (
            "Affects only the outer epidermal layer; typically presents with erythema, "
            "dry skin, and absence of blisters."
        ),
    },
    "Second-degree Burn": {
        "short": "2nd Degree",
        "clinical_layer": "Partial-Thickness (Epidermis & Dermis)",
        "color": "#f59e0b",
        "badge_bg": "rgba(245, 158, 11, 0.14)",
        "description": (
            "Extends into the dermal layer; often characterized by blistering, "
            "mottled pink/red tissue, moisture, and heightened edge/texture variation."
        ),
    },
    "Third-degree Burn": {
        "short": "3rd Degree",
        "clinical_layer": "Full-Thickness (Subcutaneous Involvement)",
        "color": "#f43f5e",
        "badge_bg": "rgba(244, 63, 94, 0.14)",
        "description": (
            "Penetrates through the entire dermis; may appear leathery, waxy white, "
            "charred, or dark brown with altered surface texture."
        ),
    },
}

# Supported classical ML classifiers and expected artifact filenames
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "xgboost": {
        "display_name": "XGBoost",
        "filename": "xgboost_model.joblib",
        "description": "Gradient boosted decision trees tuned on handcrafted burn features.",
        "supports_proba": "True",
    },
    "lightgbm": {
        "display_name": "LightGBM",
        "filename": "lightgbm_model.joblib",
        "description": "Histogram-based gradient boosting classifier for tabular feature vectors.",
        "supports_proba": "True",
    },
    "decision_tree": {
        "display_name": "Decision Tree",
        "filename": "decision_tree_model.joblib",
        "description": "Interpretable rule-based tree classifier with explicit feature thresholds.",
        "supports_proba": "True",
    },
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "filename": "logistic_regression_model.joblib",
        "description": "Linear baseline classifier over standardized color, shape, and texture features.",
        "supports_proba": "True",
    },
}

# Optional preprocessing/schema artifacts in models/
SCALER_FILENAME: str = "feature_scaler.joblib"
FEATURE_SCHEMA_FILENAME: str = "feature_schema.json"
EVALUATION_RESULTS_FILENAME: str = "model_evaluation.json"

# Expected feature vector contract
EXPECTED_FEATURE_COUNT: int = 46

# Navigation routes
NAV_ITEMS: list[dict[str, str]] = [
    {"label": "Overview", "path": "/", "icon": "dashboard"},
    {"label": "Burn Classification", "path": "/classification", "icon": "biotech"},
    {"label": "Image Processing", "path": "/processing", "icon": "tune"},
    {"label": "Feature Extraction", "path": "/features", "icon": "analytics"},
    {"label": "Model Comparison", "path": "/models", "icon": "leaderboard"},
    {"label": "About & Methodology", "path": "/about", "icon": "menu_book"},
]

# Medical disclaimer text
MEDICAL_DISCLAIMER: str = (
    "Academic & Research Prototype Only: BurnVision is developed for a university "
    "Computer Vision project. Outputs must NOT be used for clinical diagnosis, triage, "
    "or treatment decisions. Always consult qualified medical professionals."
)
