"""End-to-end prediction orchestrator connecting DIP, FeatureExtractor, and ModelLoader.

Workflow:
1. Receive & validate uploaded image
2. Run 12-stage DIP preprocessing & segmentation
3. Extract 46 handcrafted features in exact training order
4. Apply training scaler if provided
5. Run selected classifier (or clearly flagged DEMO MODE simulation if model/features
   are not yet connected)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from config import BURN_CLASSES, CLASS_METADATA, MODEL_REGISTRY
from services.feature_extractor import FeatureExtractionResult, FeatureExtractor
from services.image_processor import ImageProcessor, ProcessedImageBundle
from services.model_loader import ModelLoader


@dataclass
class PredictionResult:
    """Structured prediction output consumed by the Classification & Dashboard UI."""

    predicted_class: str
    model_key: str
    model_name: str
    is_demo: bool
    confidence: float | None
    class_probabilities: dict[str, float] | None
    timestamp: str
    filename: str
    status_note: str
    processed_bundle: ProcessedImageBundle
    feature_result: FeatureExtractionResult


class PredictionService:
    """Orchestrates preprocessing, feature extraction, scaling, and inference."""

    def __init__(
        self,
        image_processor: ImageProcessor | None = None,
        feature_extractor: FeatureExtractor | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.image_processor = image_processor or ImageProcessor()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.model_loader = model_loader or ModelLoader()

    def is_live_ready(self, model_key: str) -> tuple[bool, str]:
        """Check whether both real feature extraction and the selected model exist."""
        artifact = self.model_loader.load_model(model_key)
        if not artifact.is_available:
            return (
                False,
                f"Model file '{artifact.filepath.name}' not found in models/. Running in DEMO MODE.",
            )
        return (
            True,
            f"Model '{artifact.display_name}' loaded from models/{artifact.filepath.name}.",
        )

    def predict(
        self,
        raw_bytes: bytes,
        filename: str,
        model_key: str = "xgboost",
    ) -> PredictionResult:
        """Execute full pipeline and return either real ML output or clearly flagged DEMO output."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}")

        bundle = self.image_processor.run_pipeline(raw_bytes=raw_bytes, filename=filename)
        feature_result = self.feature_extractor.extract(bundle)
        artifact = self.model_loader.load_model(model_key)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Live inference only runs when BOTH a real model AND real 46-feature vector exist.
        if (
            artifact.is_available
            and not feature_result.is_demo
            and feature_result.vector is not None
        ):
            return self._run_live_inference(
                bundle=bundle,
                feature_result=feature_result,
                artifact=artifact,
                timestamp=timestamp,
                filename=filename,
            )

        # Otherwise run transparent DEMO MODE simulation
        return self._run_demo_simulation(
            bundle=bundle,
            feature_result=feature_result,
            model_key=model_key,
            model_name=artifact.display_name,
            timestamp=timestamp,
            filename=filename,
            model_available=artifact.is_available,
        )

    def _run_live_inference(
        self,
        bundle: ProcessedImageBundle,
        feature_result: FeatureExtractionResult,
        artifact: Any,
        timestamp: str,
        filename: str,
    ) -> PredictionResult:
        """Run actual scikit-learn / XGBoost / LightGBM classifier inference."""
        assert feature_result.vector is not None
        x_input = feature_result.vector.reshape(1, -1)

        scaler, scaler_loaded, _ = self.model_loader.get_scaler()
        if scaler_loaded and scaler is not None:
            x_input = scaler.transform(x_input)

        raw_pred = artifact.model_obj.predict(x_input)[0]
        predicted_class = self._normalize_class_label(raw_pred)

        confidence: float | None = None
        class_probs: dict[str, float] | None = None

        if artifact.supports_probabilities:
            probs = artifact.model_obj.predict_proba(x_input)[0]
            class_probs = {
                cls_name: round(float(probs[idx]) * 100.0, 2)
                for idx, cls_name in enumerate(BURN_CLASSES)
                if idx < len(probs)
            }
            confidence = class_probs.get(predicted_class)

        return PredictionResult(
            predicted_class=predicted_class,
            model_key=artifact.key,
            model_name=artifact.display_name,
            is_demo=False,
            confidence=confidence,
            class_probabilities=class_probs,
            timestamp=timestamp,
            filename=filename,
            status_note="Live classification generated by connected ML model.",
            processed_bundle=bundle,
            feature_result=feature_result,
        )

    @staticmethod
    def _normalize_class_label(raw_pred: Any) -> str:
        """Map integer class indices (0, 1, 2) or string labels to canonical BURN_CLASSES."""
        if isinstance(raw_pred, (int, np.integer)):
            idx = int(raw_pred)
            if 0 <= idx < len(BURN_CLASSES):
                return BURN_CLASSES[idx]
        raw_str = str(raw_pred).strip()
        if raw_str in CLASS_METADATA:
            return raw_str
        return BURN_CLASSES[0]

    @staticmethod
    def _run_demo_simulation(
        bundle: ProcessedImageBundle,
        feature_result: FeatureExtractionResult,
        model_key: str,
        model_name: str,
        timestamp: str,
        filename: str,
        model_available: bool,
    ) -> PredictionResult:
        """Generate a deterministic, clearly labeled DEMO prediction for UI workflow testing.

        NOTE: Confidence scores are omitted (`None`) in DEMO MODE unless explicitly
        produced by a real trained model supporting `predict_proba`.
        """
        roi_pixels = bundle.resized_rgb[bundle.lesion_mask > 0]
        mean_intensity = float(np.mean(roi_pixels)) if len(roi_pixels) > 0 else 128.0

        # Deterministic demo mapping solely for interactive UI demonstration
        if mean_intensity >= 145.0:
            demo_class = BURN_CLASSES[0]
        elif mean_intensity >= 95.0:
            demo_class = BURN_CLASSES[1]
        else:
            demo_class = BURN_CLASSES[2]

        reason = (
            "Real 46-feature extractor is not yet connected."
            if model_available
            else "Trained ML model artifact is not yet connected in models/."
        )

        return PredictionResult(
            predicted_class=demo_class,
            model_key=model_key,
            model_name=model_name,
            is_demo=True,
            confidence=None,
            class_probabilities=None,
            timestamp=timestamp,
            filename=filename,
            status_note=(
                f"DEMO MODE ACTIVE: {reason} Simulated classification shown for UI "
                "demonstration only — not a real medical prediction."
            ),
            processed_bundle=bundle,
            feature_result=feature_result,
        )
