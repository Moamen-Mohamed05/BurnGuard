"""Live model evaluation metadata and synthetic DIP test-image generation."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import BURN_CLASSES, MODEL_REGISTRY
from services.model_loader import ModelLoader


def get_model_evaluation_data(
    model_loader: ModelLoader | None = None,
) -> dict[str, Any]:
    """Return the live multi-model evaluation report and display-ready metadata."""
    loader = model_loader or ModelLoader()
    report = loader.get_evaluation_report()
    if report is None:
        return {
            "model_available": False,
            "dataset_info": "Multi-model evaluation report is unavailable.",
            "classes": list(BURN_CLASSES),
            "models": {},
            "feature_importances": [],
        }

    best_key = str(report.get("best_model_key", loader.get_best_model_key()))
    best_data = report.get("models", {}).get(best_key, {})
    for model_key, model_data in report.get("models", {}).items():
        if model_key in MODEL_REGISTRY:
            model_data["display_name"] = MODEL_REGISTRY[model_key]["display_name"]
    report["model_available"] = loader.has_any_real_model()
    report["dataset_info"] = (
        f"Evaluation set ({int(best_data.get('eval_samples', 0)):,} images)"
        if best_data.get("eval_samples") is not None
        else "Multi-model evaluation report"
    )
    report["classes"] = list(BURN_CLASSES)
    report["feature_importances"] = loader.get_feature_importances(best_key)
    return report


def generate_synthetic_test_image(variant: str = "erythema") -> tuple[bytes, str]:
    """Create a clearly non-clinical synthetic phantom for testing the DIP stages."""
    height, width = 320, 320
    rng = np.random.default_rng(seed=42 if variant == "erythema" else 99)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (212, 174, 152)
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    mask = np.zeros((height, width), dtype=np.uint8)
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
    texture = rng.integers(-14, 15, size=(height, width, 3), dtype=np.int16)
    lesion_layer = np.clip(lesion_color + texture, 0, 255)
    blended = np.clip(canvas * (1.0 - alpha) + lesion_layer * alpha, 0, 255).astype(
        np.uint8
    )

    if variant == "blister":
        cv2.circle(blended, (172, 150), 14, (238, 215, 205), -1)
        cv2.circle(blended, (148, 174), 10, (230, 204, 194), -1)
        blended = cv2.GaussianBlur(blended, (3, 3), 0)

    buffer = BytesIO()
    Image.fromarray(blended).save(buffer, format="PNG")
    return buffer.getvalue(), filename
