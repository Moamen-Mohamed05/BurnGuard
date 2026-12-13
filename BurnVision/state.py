"""In-memory session state and shared service instances for BurnVision."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nicegui import app

from services.feature_extractor import FeatureExtractionResult, FeatureExtractor
from services.image_processor import ImageProcessor, ProcessedImageBundle, ValidationResult
from services.model_loader import ModelLoader
from services.prediction_service import PredictionResult, PredictionService
from services.sample_data import get_initial_sample_history


# Shared singleton services (stateless or read-only model cache)
image_processor = ImageProcessor()
feature_extractor = FeatureExtractor()
model_loader = ModelLoader()
prediction_service = PredictionService(
    image_processor=image_processor,
    feature_extractor=feature_extractor,
    model_loader=model_loader,
)


@dataclass
class SessionWorkspace:
    """Holds the active image, DIP output, features, prediction, and history for a user session."""

    uploaded_bytes: bytes | None = None
    uploaded_filename: str = ""
    validation: ValidationResult | None = None
    selected_model_key: str = "xgboost"
    processed_bundle: ProcessedImageBundle | None = None
    feature_result: FeatureExtractionResult | None = None
    prediction_result: PredictionResult | None = None
    selected_stage_index: int = 0
    history: list[dict[str, Any]] = field(default_factory=get_initial_sample_history)
    user_analyses_count: int = 0

    def reset_analysis(self) -> None:
        """Clear the active uploaded image and analysis artifacts while keeping history."""
        self.uploaded_bytes = None
        self.uploaded_filename = ""
        self.validation = None
        self.processed_bundle = None
        self.feature_result = None
        self.prediction_result = None
        self.selected_stage_index = 0

    def record_prediction(self, result: PredictionResult) -> None:
        """Store completed analysis artifacts and prepend a record to dashboard history."""
        self.processed_bundle = result.processed_bundle
        self.feature_result = result.feature_result
        self.prediction_result = result
        self.user_analyses_count += 1

        entry = {
            "id": f"BV-{104 + self.user_analyses_count}",
            "filename": result.filename,
            "model": result.model_name,
            "prediction": result.predicted_class,
            "status": "DEMO MODE" if result.is_demo else "LIVE MODEL",
            "timestamp": result.timestamp,
        }
        self.history.insert(0, entry)
        if len(self.history) > 15:
            self.history.pop()


_SESSIONS: dict[str, SessionWorkspace] = {}


def get_session() -> SessionWorkspace:
    """Retrieve or initialize the SessionWorkspace for the current browser session."""
    session_id = "local_default"
    try:
        if "bv_session_id" not in app.storage.browser:
            import uuid

            app.storage.browser["bv_session_id"] = str(uuid.uuid4())
        session_id = str(app.storage.browser["bv_session_id"])
    except RuntimeError:
        # Fallback if called outside an active NiceGUI request/storage context (e.g. unit tests)
        session_id = "local_default"

    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = SessionWorkspace()
    return _SESSIONS[session_id]
