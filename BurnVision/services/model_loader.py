"""Configurable ML model and scaler loader for BurnVision.

Scans `models/` for real serialized artifacts (`.joblib` / `.pkl`).
Never creates or simulates fake trained model files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from config import MODEL_REGISTRY, MODELS_DIR, SCALER_FILENAME


@dataclass
class LoadedModelArtifact:
    """Represents one discovered or missing ML classifier artifact."""

    key: str
    display_name: str
    description: str
    filepath: Path
    is_available: bool
    model_obj: Any = None
    load_error: str = ""

    @property
    def supports_probabilities(self) -> bool:
        """Check dynamically whether the loaded model implements `predict_proba`."""
        return self.model_obj is not None and callable(
            getattr(self.model_obj, "predict_proba", None)
        )


class ModelLoader:
    """Loads trained classifiers and optional feature scaler from `models/`."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self._model_cache: dict[str, LoadedModelArtifact] = {}
        self._scaler: Any = None
        self._scaler_checked: bool = False

    def refresh(self) -> None:
        """Clear cached models and re-scan the models directory."""
        self._model_cache.clear()
        self._scaler = None
        self._scaler_checked = False

    def get_scaler(self) -> tuple[Any, bool, str]:
        """Load optional feature scaler if present in `models/feature_scaler.joblib`."""
        scaler_path = self.models_dir / SCALER_FILENAME
        if not scaler_path.exists():
            return None, False, "No feature_scaler.joblib found (optional)."

        if not self._scaler_checked:
            try:
                self._scaler = joblib.load(scaler_path)
                self._scaler_checked = True
            except Exception as exc:  # noqa: BLE001
                self._scaler = None
                self._scaler_checked = True
                return None, False, f"Failed to load scaler: {exc}"

        return self._scaler, self._scaler is not None, f"Loaded {SCALER_FILENAME}"

    def load_model(self, model_key: str) -> LoadedModelArtifact:
        """Load a specific classifier by registry key, or report it as unavailable."""
        if model_key in self._model_cache:
            return self._model_cache[model_key]

        meta = MODEL_REGISTRY[model_key]
        filepath = self.models_dir / meta["filename"]

        if not filepath.exists():
            artifact = LoadedModelArtifact(
                key=model_key,
                display_name=meta["display_name"],
                description=meta["description"],
                filepath=filepath,
                is_available=False,
            )
            self._model_cache[model_key] = artifact
            return artifact

        try:
            model_obj = joblib.load(filepath)
            artifact = LoadedModelArtifact(
                key=model_key,
                display_name=meta["display_name"],
                description=meta["description"],
                filepath=filepath,
                is_available=True,
                model_obj=model_obj,
            )
        except Exception as exc:  # noqa: BLE001
            artifact = LoadedModelArtifact(
                key=model_key,
                display_name=meta["display_name"],
                description=meta["description"],
                filepath=filepath,
                is_available=False,
                load_error=str(exc),
            )

        self._model_cache[model_key] = artifact
        return artifact

    def list_all_models(self) -> list[LoadedModelArtifact]:
        """Return status of all four supported classifiers."""
        return [self.load_model(key) for key in MODEL_REGISTRY]

    def has_any_real_model(self) -> bool:
        """Return True if at least one real trained model file is loaded."""
        return any(item.is_available for item in self.list_all_models())
