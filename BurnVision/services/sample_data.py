"""Sample / Demo data providers and synthetic test image generator.

All sample statistics and model evaluation metrics are explicitly flagged with
`is_demo = True` until replaced by real evaluation files in `data/`.
"""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import BURN_CLASSES, DATA_DIR, EVALUATION_RESULTS_FILENAME, MODEL_REGISTRY


def get_initial_sample_history() -> list[dict[str, Any]]:
    """Return clearly labeled sample history records for initial dashboard display."""
    return [
        {
            "id": "DEMO-104",
            "filename": "sample_epidermal_01.jpg",
            "model": "XGBoost",
            "prediction": "First-degree Burn",
            "status": "DEMO DATA",
            "timestamp": "Sample Record",
        },
        {
            "id": "DEMO-103",
            "filename": "sample_dermal_02.png",
            "model": "LightGBM",
            "prediction": "Second-degree Burn",
            "status": "DEMO DATA",
            "timestamp": "Sample Record",
        },
        {
            "id": "DEMO-102",
            "filename": "sample_deep_03.jpg",
            "model": "Decision Tree",
            "prediction": "Third-degree Burn",
            "status": "DEMO DATA",
            "timestamp": "Sample Record",
        },
        {
            "id": "DEMO-101",
            "filename": "sample_erythema_04.jpg",
            "model": "Logistic Regression",
            "prediction": "First-degree Burn",
            "status": "DEMO DATA",
            "timestamp": "Sample Record",
        },
    ]


def get_model_evaluation_data() -> dict[str, Any]:
    """Load real evaluation results from `data/model_evaluation.json` or return DEMO DATA.

    Notice: Demo metrics are intentionally balanced/illustrative and never declare
    a winning or best-performing model before actual evaluation results exist.
    """
    eval_path = DATA_DIR / EVALUATION_RESULTS_FILENAME
    if eval_path.exists():
        try:
            payload = json.loads(eval_path.read_text(encoding="utf-8"))
            if "models" in payload and isinstance(payload["models"], dict):
                payload.setdefault("is_demo", False)
                return payload
        except (OSError, ValueError, TypeError):
            pass

    return {
        "is_demo": True,
        "dataset_info": "DEMO DATA — Placeholder Evaluation Metrics (Awaiting Test Set Results)",
        "classes": list(BURN_CLASSES),
        "models": {
            "xgboost": {
                "display_name": MODEL_REGISTRY["xgboost"]["display_name"],
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "demo_accuracy": 86.4,
                "demo_precision": 85.8,
                "demo_recall": 86.1,
                "demo_f1": 85.9,
                "confusion_matrix": [
                    [26, 3, 1],
                    [2, 25, 3],
                    [1, 2, 27],
                ],
            },
            "lightgbm": {
                "display_name": MODEL_REGISTRY["lightgbm"]["display_name"],
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "demo_accuracy": 85.6,
                "demo_precision": 85.2,
                "demo_recall": 85.4,
                "demo_f1": 85.3,
                "confusion_matrix": [
                    [25, 4, 1],
                    [3, 25, 2],
                    [1, 2, 27],
                ],
            },
            "decision_tree": {
                "display_name": MODEL_REGISTRY["decision_tree"]["display_name"],
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "demo_accuracy": 78.9,
                "demo_precision": 78.5,
                "demo_recall": 78.9,
                "demo_f1": 78.6,
                "confusion_matrix": [
                    [24, 4, 2],
                    [4, 22, 4],
                    [2, 3, 25],
                ],
            },
            "logistic_regression": {
                "display_name": MODEL_REGISTRY["logistic_regression"]["display_name"],
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "demo_accuracy": 81.1,
                "demo_precision": 80.9,
                "demo_recall": 81.1,
                "demo_f1": 80.8,
                "confusion_matrix": [
                    [25, 4, 1],
                    [4, 23, 3],
                    [2, 3, 25],
                ],
            },
        },
    }


def generate_synthetic_test_image(variant: str = "erythema") -> tuple[bytes, str]:
    """Create a synthetic skin-and-lesion phantom PNG in memory for DIP pipeline testing.

    Clearly non-clinical synthetic phantom used only so evaluators can test the
    OpenCV 12-stage pipeline without needing external files.
    """
    h, w = 320, 320
    rng = np.random.default_rng(seed=42 if variant == "erythema" else 99)

    # Base synthetic skin tone background with subtle texture noise
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (212, 174, 152)  # RGB warm skin-like phantom base
    noise = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Draw irregular multi-lobe lesion phantom in center
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (160, 160), (74, 56), 22, 0, 360, 255, -1)
    cv2.circle(mask, (195, 145), 34, 255, -1)
    cv2.circle(mask, (128, 178), 30, 255, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    if variant == "erythema":
        lesion_color = np.array([196, 78, 72], dtype=np.float32)
        filename = "synthetic_phantom_1st_degree.png"
    elif variant == "blister":
        lesion_color = np.array([175, 58, 54], dtype=np.float32)
        filename = "synthetic_phantom_2nd_degree.png"
    else:
        lesion_color = np.array([96, 64, 58], dtype=np.float32)
        filename = "synthetic_phantom_3rd_degree.png"

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    tex = rng.integers(-14, 15, size=(h, w, 3), dtype=np.int16)
    lesion_layer = np.clip(lesion_color + tex, 0, 255)
    blended = np.clip(canvas * (1.0 - alpha) + lesion_layer * alpha, 0, 255).astype(np.uint8)

    if variant == "blister":
        # Add subtle specular highlights simulating blister texture for edge detectors
        cv2.circle(blended, (172, 150), 14, (238, 215, 205), -1)
        cv2.circle(blended, (148, 174), 10, (230, 204, 194), -1)
        blended = cv2.GaussianBlur(blended, (3, 3), 0)

    buf = BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    return buf.getvalue(), filename
