"""Configurable ML model and evaluation report loader for BurnVision."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib

from config import MODEL_REGISTRY, MODELS_DIR, SCALER_FILENAME

UNIFIED_BUNDLE_FILENAME = "burn_model_bundle.joblib"
EVAL_REPORT_FILENAME = "all_models_evaluation.json"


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
        target = (
            self.model_obj.get("pipeline")
            if isinstance(self.model_obj, dict)
            else self.model_obj
        )
        return target is not None and callable(
            getattr(target, "predict_proba", None)
        )


class ModelLoader:
    """Loads trained classifiers and the multi-model evaluation benchmark from `models/`."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self._model_cache: dict[str, LoadedModelArtifact] = {}
        self._bundle_cache: dict[str, Any] | None = None
        self._scaler: Any = None
        self._scaler_checked: bool = False

    def refresh(self) -> None:
        self._model_cache.clear()
        self._bundle_cache = None
        self._scaler = None
        self._scaler_checked = False

    def _get_unified_bundle(self) -> dict[str, Any] | None:
        if self._bundle_cache is not None:
            return self._bundle_cache
        unified_path = self.models_dir / UNIFIED_BUNDLE_FILENAME
        if unified_path.exists():
            obj = joblib.load(unified_path)
            if isinstance(obj, dict):
                self._bundle_cache = obj
        return self._bundle_cache

    def get_evaluation_report(self) -> dict[str, Any] | None:
        """Return the real multi-model comparison report from JSON or the model bundle."""
        json_path = self.models_dir / EVAL_REPORT_FILENAME
        if json_path.exists():
            with open(json_path, encoding="utf-8") as f:
                return json.load(f)
        bundle = self._get_unified_bundle()
        if bundle and "evaluation_report" in bundle:
            return bundle["evaluation_report"]
        return None

    def get_best_model_key(self) -> str:
        """Return the winning model key determined during training evaluation."""
        report = self.get_evaluation_report()
        if report and "best_model_key" in report:
            return str(report["best_model_key"])
        bundle = self._get_unified_bundle()
        if bundle and "best_model_key" in bundle:
            return str(bundle["best_model_key"])
        return next(iter(MODEL_REGISTRY.keys()))

    def get_active_model_summary(self, model_key: str | None = None) -> str:
        """Return the chosen model name and its benchmark evaluation accuracy."""
        key = model_key or self.get_best_model_key()
        report = self.get_evaluation_report() or {}
        model_data = report.get("models", {}).get(key, {})
        display_name = MODEL_REGISTRY.get(key, {}).get(
            "display_name", model_data.get("display_name", key)
        )
        accuracy = model_data.get("eval_accuracy")
        if accuracy is None:
            return str(display_name)
        return f"{display_name} - {float(accuracy):.2%} Acc"

    def get_feature_importances(
        self, model_key: str | None = None
    ) -> list[dict[str, float | str]]:
        """Return the selected model's benchmarked feature importances."""
        key = model_key or self.get_best_model_key()
        report = self.get_evaluation_report() or {}
        top_features = report.get("models", {}).get(key, {}).get("top_features", {})
        if isinstance(top_features, dict):
            return [
                {"feature": str(name), "importance": float(value)}
                for name, value in top_features.items()
            ]
        return []

    def get_scaler(self) -> tuple[Any, bool, str]:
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
        """Load the specific model's pipeline from `all_pipelines` or fall back to the winning model."""
        if model_key in self._model_cache:
            return self._model_cache[model_key]

        meta = MODEL_REGISTRY.get(
            model_key,
            {"filename": UNIFIED_BUNDLE_FILENAME, "display_name": model_key, "description": ""},
        )
        unified_bundle = self._get_unified_bundle()

        if unified_bundle is not None and "all_pipelines" in unified_bundle:
            all_pipes = unified_bundle["all_pipelines"]
            best_key = unified_bundle.get("best_model_key", "extratrees")
            selected_key = model_key if model_key in all_pipes else best_key

            # Build a lightweight per-model view of the bundle so PredictionService runs that exact model
            per_model_bundle = {
                **unified_bundle,
                "pipeline": all_pipes[selected_key],
                "active_model_key": selected_key,
            }
            report_models = unified_bundle.get("evaluation_report", {}).get("models", {})
            selected_report = report_models.get(selected_key, {})
            display_name = meta["display_name"]
            if "eval_accuracy" in selected_report:
                per_model_bundle["best_accuracy"] = selected_report["eval_accuracy"]

            artifact = LoadedModelArtifact(
                key=selected_key,
                display_name=display_name,
                description=meta["description"],
                filepath=self.models_dir / UNIFIED_BUNDLE_FILENAME,
                is_available=True,
                model_obj=per_model_bundle,
            )
            self._model_cache[model_key] = artifact
            return artifact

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
        report = self.get_evaluation_report()
        keys = report["ranking"] if report and "ranking" in report else list(MODEL_REGISTRY.keys())
        return [self.load_model(key) for key in keys]

    def has_any_real_model(self) -> bool:
        return any(item.is_available for item in self.list_all_models())