"""Inference service for the trained BurnVision 46-to-107 feature pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from config import ACTIVE_MODEL_KEY, BURN_CLASSES, CLASS_METADATA, MODEL_REGISTRY
from services.feature_extractor import FeatureExtractionResult, FeatureExtractor
from services.image_processor import ImageProcessor, ProcessedImageBundle
from services.model_loader import ModelLoader


@dataclass
class PredictionResult:
    """Structured live prediction consumed by the Classification and Dashboard UI."""

    predicted_class: str
    model_key: str
    model_name: str
    confidence: float | None
    class_probabilities: dict[str, float] | None
    timestamp: str
    filename: str
    status_note: str
    processed_bundle: ProcessedImageBundle
    feature_result: FeatureExtractionResult


class PredictionService:
    """Run image processing, shared real-feature extraction, and model inference."""

    def __init__(
        self,
        image_processor: ImageProcessor | None = None,
        feature_extractor: FeatureExtractor | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        self.image_processor = image_processor or ImageProcessor()
        self.model_loader = model_loader or ModelLoader()
        self.feature_extractor = feature_extractor or FeatureExtractor(
            model_loader=self.model_loader
        )

    def is_live_ready(self, model_key: str = ACTIVE_MODEL_KEY) -> tuple[bool, str]:
        """Report whether the active serialized model bundle is ready for inference."""
        artifact = self.model_loader.load_model(model_key)
        if not artifact.is_available:
            detail = artifact.load_error or f"Model file '{artifact.filepath.name}' not found."
            return False, detail
        return (
            True,
            f"Live model '{self.model_loader.get_active_model_summary(model_key)}' loaded from "
            f"models/{artifact.filepath.name}.",
        )

    def predict(
        self,
        raw_bytes: bytes,
        filename: str,
        model_key: str = ACTIVE_MODEL_KEY,
    ) -> PredictionResult:
        """Extract exact model inputs and return live predictions; never simulate output."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}")

        artifact = self.model_loader.load_model(model_key)
        if not artifact.is_available or not isinstance(artifact.model_obj, dict):
            detail = artifact.load_error or f"Model file '{artifact.filepath.name}' is unavailable."
            raise RuntimeError(f"Cannot predict without the trained model bundle: {detail}")

        model_bundle = artifact.model_obj
        if "pipeline" not in model_bundle or not callable(
            getattr(model_bundle["pipeline"], "predict_proba", None)
        ):
            raise ValueError("The trained model bundle has no probability-capable pipeline.")

        processed_bundle = self.image_processor.run_pipeline(
            raw_bytes=raw_bytes,
            filename=filename,
        )
        feature_result = self.feature_extractor.extract(
            processed_bundle,
            raw_bytes=raw_bytes,
            model_key=model_key,
        )
        feature_cols = list(model_bundle["feature_cols"])
        if list(feature_result.feature_values) != feature_cols:
            raise ValueError("Extracted feature order does not match the model bundle schema.")

        x_input = pd.DataFrame(
            [feature_result.engineered_vector],
            columns=feature_cols,
        )
        pipeline = model_bundle["pipeline"]
        probabilities = pipeline.predict_proba(x_input)[0]
        class_labels = getattr(pipeline, "classes_", range(len(probabilities)))
        class_probabilities = {
            self._normalize_class_label(label): round(float(probability) * 100.0, 2)
            for label, probability in zip(class_labels, probabilities)
        }
        if len(class_probabilities) != len(probabilities):
            raise ValueError("The model returned duplicate or unrecognized class labels.")

        predicted_label = class_labels[int(np.argmax(probabilities))]
        predicted_class = self._normalize_class_label(predicted_label)
        if predicted_class not in CLASS_METADATA:
            raise ValueError(f"Model predicted unsupported class: {predicted_label!r}")

        return PredictionResult(
            predicted_class=predicted_class,
            model_key=model_key,
            model_name=artifact.display_name,
            confidence=class_probabilities[predicted_class],
            class_probabilities=class_probabilities,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            filename=filename,
            status_note=(
                f"Live classification via {artifact.display_name} "
                f"(107 engineered features | Validation accuracy: "
                f"{float(model_bundle['best_accuracy']):.2%})."
            ),
            processed_bundle=processed_bundle,
            feature_result=feature_result,
        )

    @staticmethod
    def _normalize_class_label(raw_label: Any) -> str:
        """Normalize model class indices and legacy '3nd' label spelling."""
        if isinstance(raw_label, (int, np.integer)):
            index = int(raw_label)
            if 0 <= index < len(BURN_CLASSES):
                return BURN_CLASSES[index]

        label = str(raw_label).strip()
        if label in CLASS_METADATA:
            return label
        lowered = label.lower().replace("_", " ")
        if "1st" in lowered or "first" in lowered:
            return BURN_CLASSES[0]
        if "2nd" in lowered or "second" in lowered:
            return BURN_CLASSES[1]
        if any(token in lowered for token in ("3rd", "3nd", "third")):
            return BURN_CLASSES[2]
        raise ValueError(f"Unsupported burn-class label in model bundle: {raw_label!r}")
