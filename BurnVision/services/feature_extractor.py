"""Extract and engineer the trained model's 46 base and 107 input features."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from config import (
    EXPECTED_ENGINEERED_FEATURE_COUNT,
    EXPECTED_FEATURE_COUNT,
)
from services.image_processor import ProcessedImageBundle
from services.model_loader import ModelLoader

SERVICES_DIR = Path(__file__).resolve().parent
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

_DIP_ENGINE_CACHE: Any = None


@dataclass(frozen=True)
class FeatureRecord:
    """One named engineered model input and its extracted value."""

    index: int
    name: str
    category: str
    value: float
    display_value: str
    description: str


@dataclass
class FeatureExtractionResult:
    """The real 46 base features and 107 engineered model inputs for an image."""

    feature_count: int
    vector: np.ndarray
    engineered_vector: np.ndarray
    base_feature_values: dict[str, float]
    feature_values: dict[str, float]
    records: list[FeatureRecord]
    category_counts: dict[str, int]
    schema_loaded: bool
    status_message: str
    is_demo: bool = False


def _get_dip_engine() -> Any:
    """Load the team's DIP extractor once, including its non-identifier filename."""
    global _DIP_ENGINE_CACHE
    if _DIP_ENGINE_CACHE is None:
        engine_path = SERVICES_DIR / "dip_engine-v2.py"
        if not engine_path.exists():
            raise FileNotFoundError(f"Missing trained feature extractor: {engine_path}")
        spec = importlib.util.spec_from_file_location("dip_engine_v2", engine_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load DIP feature extractor: {engine_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DIP_ENGINE_CACHE = module
    return _DIP_ENGINE_CACHE


def _engineer_features(df_46: pd.DataFrame) -> pd.DataFrame:
    """Apply the training-time feature engineering from 46 base to 107 columns."""
    df = df_46.copy()
    eps = 1e-6

    # --- A. Rotation-Invariant GLCM Texture Features (Member 3) ---
    glcm_metrics = ["contrast", "homogeneity", "energy", "entropy"]
    angles = ["0", "45", "90", "135"]

    for metric in glcm_metrics:
        cols = [
            f"glcm_{metric}_{angle}"
            for angle in angles
            if f"glcm_{metric}_{angle}" in df.columns
        ]
        if len(cols) == 4:
            values = df[cols].values
            df[f"glcm_{metric}_mean"] = np.mean(values, axis=1)
            df[f"glcm_{metric}_std"] = np.std(values, axis=1)
            df[f"glcm_{metric}_range"] = np.max(values, axis=1) - np.min(values, axis=1)

    if {"glcm_contrast_mean", "glcm_homogeneity_mean"}.issubset(df.columns):
        df["glcm_contrast_to_homog"] = df["glcm_contrast_mean"] / (
            df["glcm_homogeneity_mean"] + eps
        )
        df["glcm_texture_complexity"] = (
            df["glcm_contrast_mean"] * df["glcm_entropy_mean"]
        )

    # --- B. Chain-Code & Shape-Number Features (Member 3) ---
    chain_cols = [f"chain_dir_{i}" for i in range(8) if f"chain_dir_{i}" in df.columns]
    if len(chain_cols) == 8:
        probabilities = np.clip(df[chain_cols].values, 0.0, 1.0)
        p_norm = probabilities / (np.sum(probabilities, axis=1, keepdims=True) + eps)
        df["chain_entropy"] = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1)
        df["chain_max_dir"] = np.max(p_norm, axis=1)
        cardinal = p_norm[:, 0] + p_norm[:, 2] + p_norm[:, 4] + p_norm[:, 6]
        diagonal = p_norm[:, 1] + p_norm[:, 3] + p_norm[:, 5] + p_norm[:, 7]
        df["chain_cardinal_minus_diag"] = cardinal - diagonal

    if {"sn_straight", "sn_left", "sn_right", "sn_entropy"}.issubset(df.columns):
        turn_total = df["sn_left"] + df["sn_right"]
        df["sn_turn_total"] = turn_total
        df["sn_turn_imbalance"] = df["sn_left"] - df["sn_right"]
        df["sn_straight_to_turn"] = df["sn_straight"] / (turn_total + eps)
        df["sn_curvature_index"] = turn_total * df["sn_entropy"]

    # --- C. Edge & Gradient Interactions (Member 2) ---
    if {"edge_density", "mean_edge_strength", "orientation_ratio"}.issubset(df.columns):
        df["edge_strength_x_density"] = df["mean_edge_strength"] * df["edge_density"]
        df["edge_strength_per_density"] = df["mean_edge_strength"] / (
            df["edge_density"] + eps
        )
        df["log_orientation_ratio"] = np.log1p(
            np.maximum(df["orientation_ratio"].values, 0.0)
        )

    # --- D. Color Channel Heterogeneity & Cross-Channel Ratios (Member 1) ---
    known_m2_m3 = {
        "edge_density",
        "mean_edge_strength",
        "orientation_ratio",
        "sn_straight",
        "sn_left",
        "sn_right",
        "sn_entropy",
        *chain_cols,
        *[f"glcm_{metric}_{angle}" for metric in glcm_metrics for angle in angles],
    }
    color_cols = [column for column in df_46.columns if column not in known_m2_m3]
    mean_cols = [column for column in color_cols if "mean" in column.lower()]
    for mean_col in mean_cols:
        std_col = re.sub("mean", "std", mean_col, flags=re.IGNORECASE)
        if std_col in df.columns:
            channel = re.sub("_?mean_?", "", mean_col, flags=re.IGNORECASE) or mean_col
            df[f"color_cv_{channel}"] = df[std_col] / (np.abs(df[mean_col]) + eps)

    for i, first in enumerate(mean_cols):
        for second in mean_cols[i + 1 :]:
            df[f"diff_{first}_minus_{second}"] = df[first] - df[second]

    std_cols = [column for column in color_cols if "std" in column.lower()]
    if std_cols:
        df["m1_total_color_std"] = df[std_cols].mean(axis=1)
        if "edge_density" in df.columns:
            df["color_std_x_edges"] = df["m1_total_color_std"] * df["edge_density"]
        if "glcm_contrast_mean" in df.columns:
            df["color_std_x_glcm_contrast"] = (
                df["m1_total_color_std"] * df["glcm_contrast_mean"]
            )

    return df.replace([np.inf, -np.inf], np.nan)


engineer_features = _engineer_features


def _feature_category(name: str) -> str:
    """Group model features into the existing Color, Shape, and Texture views."""
    lowered = name.lower()
    if lowered.startswith(("shape_", "chain_", "sn_")):
        return "Shape"
    if lowered.startswith(
        (
            "edge_",
            "mean_edge",
            "orientation_",
            "log_orientation_",
            "contrast_",
            "homogeneity_",
            "energy_",
            "entropy_",
            "glcm_",
        )
    ):
        return "Texture"
    return "Color"


class FeatureExtractor:
    """Use the bundle schema and the same feature pipeline used for prediction."""

    def __init__(self, model_loader: ModelLoader | None = None) -> None:
        self.model_loader = model_loader or ModelLoader()

    @staticmethod
    def _image_bytes(bundle: ProcessedImageBundle, raw_bytes: bytes | None) -> bytes:
        if raw_bytes is not None:
            return raw_bytes
        buffer = BytesIO()
        Image.fromarray(bundle.original_rgb).save(buffer, format="PNG")
        return buffer.getvalue()

    def _extract_base_values(
        self,
        bundle: ProcessedImageBundle,
        raw_bytes: bytes | None,
        base_feature_cols: list[str],
    ) -> dict[str, float]:
        image_bytes = self._image_bytes(bundle, raw_bytes)
        suffix = Path(bundle.filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as image_file:
            image_file.write(image_bytes)
            image_path = Path(image_file.name)

        try:
            row_dict, _ = _get_dip_engine().process_single_image_for_app(str(image_path))
        finally:
            if image_path.exists():
                os.remove(image_path)

        missing = [column for column in base_feature_cols if column not in row_dict]
        if missing:
            raise ValueError(f"DIP extractor omitted required base features: {missing}")
        return {column: float(row_dict[column]) for column in base_feature_cols}

    def extract(
        self,
        bundle: ProcessedImageBundle,
        raw_bytes: bytes | None = None,
        model_key: str | None = None,
    ) -> FeatureExtractionResult:
        """Return named real features matching the loaded model's exact input order."""
        artifact = self.model_loader.load_model(
            model_key or self.model_loader.get_best_model_key()
        )
        if not artifact.is_available or not isinstance(artifact.model_obj, dict):
            detail = artifact.load_error or f"Model file '{artifact.filepath.name}' is unavailable."
            raise RuntimeError(f"Cannot extract model features: {detail}")

        model_bundle = artifact.model_obj
        base_feature_cols = list(model_bundle["base_feature_cols"])
        feature_cols = list(model_bundle["feature_cols"])
        if len(base_feature_cols) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_FEATURE_COUNT} base features, found {len(base_feature_cols)}."
            )
        if len(feature_cols) != EXPECTED_ENGINEERED_FEATURE_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_ENGINEERED_FEATURE_COUNT} engineered features, "
                f"found {len(feature_cols)}."
            )

        base_values = self._extract_base_values(bundle, raw_bytes, base_feature_cols)
        base_df = pd.DataFrame([base_values], columns=base_feature_cols)
        engineered_df = _engineer_features(base_df)
        missing = [column for column in feature_cols if column not in engineered_df.columns]
        if missing:
            raise ValueError(f"Feature engineering omitted model inputs: {missing}")

        base_vector = np.asarray(list(base_values.values()), dtype=np.float64)
        engineered_vector = np.nan_to_num(
            engineered_df.loc[:, feature_cols].to_numpy(dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )[0]
        feature_values = {
            name: float(value) for name, value in zip(feature_cols, engineered_vector)
        }
        category_counts = {"Color": 0, "Shape": 0, "Texture": 0}
        records: list[FeatureRecord] = []
        for index, name in enumerate(feature_cols):
            category = _feature_category(name)
            category_counts[category] += 1
            value = feature_values[name]
            records.append(
                FeatureRecord(
                    index=index,
                    name=name,
                    category=category,
                    value=value,
                    display_value=f"{value:.6g}",
                    description="Engineered feature supplied to the trained model pipeline.",
                )
            )

        return FeatureExtractionResult(
            feature_count=len(feature_cols),
            vector=base_vector,
            engineered_vector=engineered_vector,
            base_feature_values=base_values,
            feature_values=feature_values,
            records=records,
            category_counts=category_counts,
            schema_loaded=True,
            status_message=(
                "Live feature extraction complete: 46 DIP descriptors expanded to "
                "107 model inputs."
            ),
            is_demo=False,
        )

    def get_schema_preview(self, model_key: str | None = None) -> list[dict[str, Any]]:
        """Return actual engineered model input names before an image is analyzed."""
        artifact = self.model_loader.load_model(
            model_key or self.model_loader.get_best_model_key()
        )
        if not artifact.is_available or not isinstance(artifact.model_obj, dict):
            return []
        return [
            {
                "index": index,
                "name": name,
                "category": _feature_category(name),
                "description": "Engineered feature supplied to the trained model pipeline.",
            }
            for index, name in enumerate(artifact.model_obj["feature_cols"], start=1)
        ]