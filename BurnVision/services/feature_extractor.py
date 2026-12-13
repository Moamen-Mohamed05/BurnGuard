"""Feature extraction interface for the 46 handcrafted CV features.

IMPORTANT:
- This module defines the contract between the DIP pipeline and the ML classifiers.
- Do NOT invent the team's exact 46 feature definitions or claim simulated values are real.
- When `models/feature_schema.json` is provided and `_compute_real_features` is
  implemented by the Computer Vision team, `is_demo` automatically flips to `False`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import EXPECTED_FEATURE_COUNT, FEATURE_SCHEMA_FILENAME, MODELS_DIR
from services.image_processor import ProcessedImageBundle


@dataclass(frozen=True)
class FeatureDefinition:
    """Metadata describing a single slot in the 46-feature vector."""

    index: int
    name: str
    category: str  # "Color" | "Shape" | "Texture"
    description: str
    is_placeholder_definition: bool = True


@dataclass(frozen=True)
class FeatureRecord:
    """Extracted value paired with its schema definition."""

    index: int
    name: str
    category: str
    value: float | None
    display_value: str
    description: str
    is_demo: bool


@dataclass
class FeatureExtractionResult:
    """Complete 46-feature output ready for scaling and ML inference."""

    feature_count: int
    vector: np.ndarray | None
    records: list[FeatureRecord]
    category_counts: dict[str, int]
    is_demo: bool
    schema_loaded: bool
    status_message: str


class FeatureExtractor:
    """Extracts the 46 handcrafted Color, Shape, and Texture features.

    Future Integration Guide:
    1. Export your exact ordered 46 feature names/categories to `models/feature_schema.json`.
    2. Implement `_compute_real_features(bundle)` below to return a 1D `np.ndarray`
       of shape `(46,)` matching that exact order.
    """

    def __init__(self, schema_path: Path | None = None) -> None:
        self.schema_path = schema_path or (MODELS_DIR / FEATURE_SCHEMA_FILENAME)

    def load_schema(self) -> tuple[list[FeatureDefinition], bool]:
        """Load team-provided feature schema if available, else return 46 placeholder slots."""
        if self.schema_path.exists():
            try:
                payload = json.loads(self.schema_path.read_text(encoding="utf-8"))
                raw_features = payload.get("features", [])
                if len(raw_features) == EXPECTED_FEATURE_COUNT:
                    defs = [
                        FeatureDefinition(
                            index=int(item.get("index", idx)),
                            name=str(item["name"]),
                            category=str(item.get("category", "Color")),
                            description=str(
                                item.get("description", "Team-defined handcrafted feature.")
                            ),
                            is_placeholder_definition=False,
                        )
                        for idx, item in enumerate(raw_features)
                    ]
                    return defs, True
            except (OSError, ValueError, KeyError, TypeError):
                pass

        return self._build_placeholder_schema(), False

    @staticmethod
    def _build_placeholder_schema() -> list[FeatureDefinition]:
        """Create 46 clearly labeled placeholder feature slots awaiting team definitions.

        Slot distribution (16 Color + 14 Shape + 16 Texture = 46) is purely structural
        until `models/feature_schema.json` specifies the exact project schema.
        """
        specs = [
            ("Color", 16, "Placeholder Color slot (e.g., CIE Lab / HSV lesion statistics)."),
            ("Shape", 14, "Placeholder Shape slot (e.g., Chain Code / Shape Number / contour geometry)."),
            ("Texture", 16, "Placeholder Texture slot (e.g., GLCM contrast, homogeneity, energy, correlation)."),
        ]
        definitions: list[FeatureDefinition] = []
        idx = 0
        for category, count, desc in specs:
            for slot_num in range(1, count + 1):
                definitions.append(
                    FeatureDefinition(
                        index=idx,
                        name=f"{category.lower()}_feature_{slot_num:02d} [Placeholder]",
                        category=category,
                        description=desc,
                        is_placeholder_definition=True,
                    )
                )
                idx += 1
        return definitions

    def _compute_real_features(self, bundle: ProcessedImageBundle) -> np.ndarray | None:
        """Hook for the team's actual 46-feature DIP extraction routine.

        Return a float64 NumPy array of shape (46,) once implemented.
        Returning `None` signals that real feature extraction is not yet connected,
        keeping the UI transparently in DEMO MODE.
        """
        _ = bundle
        return None

    def extract(self, bundle: ProcessedImageBundle) -> FeatureExtractionResult:
        """Run feature extraction; falls back cleanly to labeled DEMO placeholders."""
        schema, schema_loaded = self.load_schema()
        real_vector = self._compute_real_features(bundle)

        category_counts: dict[str, int] = {"Color": 0, "Shape": 0, "Texture": 0}
        for feat in schema:
            category_counts[feat.category] = category_counts.get(feat.category, 0) + 1

        if (
            real_vector is not None
            and isinstance(real_vector, np.ndarray)
            and real_vector.shape == (EXPECTED_FEATURE_COUNT,)
        ):
            records = [
                FeatureRecord(
                    index=feat.index,
                    name=feat.name,
                    category=feat.category,
                    value=float(real_vector[idx]),
                    display_value=f"{float(real_vector[idx]):.4f}",
                    description=feat.description,
                    is_demo=False,
                )
                for idx, feat in enumerate(schema)
            ]
            return FeatureExtractionResult(
                feature_count=len(records),
                vector=real_vector.astype(np.float64),
                records=records,
                category_counts=category_counts,
                is_demo=False,
                schema_loaded=schema_loaded,
                status_message="Live 46-feature vector extracted from segmented ROI.",
            )

        # Demo / Integration-Ready Placeholder Mode:
        # Derive deterministic, bounded demo values ONLY for UI preview, clearly flagged as DEMO.
        roi_pixels = bundle.resized_rgb[bundle.lesion_mask > 0]
        if len(roi_pixels) == 0:
            seed_val = int(np.mean(bundle.resized_rgb) * 100)
        else:
            seed_val = int(np.mean(roi_pixels) * 100)
        rng = np.random.default_rng(seed=max(1, seed_val))
        demo_vector = np.round(rng.uniform(0.05, 0.95, size=EXPECTED_FEATURE_COUNT), 4)

        records = [
            FeatureRecord(
                index=feat.index,
                name=feat.name,
                category=feat.category,
                value=float(demo_vector[idx]),
                display_value=f"{float(demo_vector[idx]):.4f} (DEMO)",
                description=feat.description,
                is_demo=True,
            )
            for idx, feat in enumerate(schema)
        ]

        return FeatureExtractionResult(
            feature_count=len(records),
            vector=None,  # None prevents demo values from masquerading as real ML inputs
            records=records,
            category_counts=category_counts,
            is_demo=True,
            schema_loaded=schema_loaded,
            status_message=(
                "DEMO PLACEHOLDER: Real 46-feature extractor not yet connected. "
                "Displayed values are simulated placeholders for UI verification."
            ),
        )

    def get_schema_preview(self) -> list[dict[str, Any]]:
        """Return schema slots even when no image has been uploaded yet."""
        schema, _ = self.load_schema()
        return [
            {
                "index": item.index + 1,
                "name": item.name,
                "category": item.category,
                "description": item.description,
                "is_placeholder": item.is_placeholder_definition,
            }
            for item in schema
        ]
