"""Regression tests for the active trained model integration."""

from __future__ import annotations

import unittest

from config import ACTIVE_MODEL_KEY, BURN_CLASSES, MODEL_REGISTRY
from services.model_loader import ModelLoader
from services.prediction_service import PredictionService
from services.sample_data import generate_synthetic_test_image, get_model_evaluation_data
from state import SessionWorkspace


class LiveModelPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_loader = ModelLoader()

    def test_all_benchmarked_models_are_registered_and_winner_is_default(self) -> None:
        expected_models = [
            "extratrees",
            "extratrees_natural",
            "random_forest",
            "soft_voting",
            "lightgbm",
            "xgboost",
        ]
        self.assertEqual(set(MODEL_REGISTRY), set(expected_models))
        self.assertEqual(ACTIVE_MODEL_KEY, "extratrees")
        self.assertEqual(
            SessionWorkspace().selected_model_key,
            self.model_loader.get_best_model_key(),
        )
        self.assertTrue(self.model_loader.has_any_real_model())
        self.assertEqual(
            self.model_loader.get_active_model_summary(),
            "ExtraTrees (Balanced Weights) - 77.39% Acc",
        )

    def test_all_registered_pipelines_are_available_in_the_unified_bundle(self) -> None:
        artifacts = self.model_loader.list_all_models()

        self.assertEqual({artifact.key for artifact in artifacts}, set(MODEL_REGISTRY))
        self.assertTrue(all(artifact.is_available for artifact in artifacts))

    def test_prediction_uses_real_46_and_107_feature_vectors(self) -> None:
        raw_bytes, filename = generate_synthetic_test_image("blister")
        prediction = PredictionService(model_loader=self.model_loader).predict(
            raw_bytes,
            filename,
        )

        self.assertIn(prediction.predicted_class, BURN_CLASSES)
        self.assertEqual(prediction.model_key, "extratrees")
        self.assertIsNotNone(prediction.confidence)
        self.assertEqual(len(prediction.feature_result.base_feature_values), 46)
        self.assertEqual(len(prediction.feature_result.feature_values), 107)
        self.assertEqual(prediction.feature_result.feature_count, 107)
        self.assertFalse(prediction.feature_result.is_demo)
        self.assertAlmostEqual(sum(prediction.class_probabilities.values()), 100.0, places=1)

    def test_evaluation_returns_six_model_benchmark_and_winner_importances(self) -> None:
        evaluation = get_model_evaluation_data(self.model_loader)
        model = evaluation["models"]["extratrees"]

        self.assertEqual(len(evaluation["models"]), 6)
        self.assertEqual(evaluation["best_model_key"], "extratrees")
        self.assertEqual(evaluation["ranking"][0], "extratrees")
        self.assertAlmostEqual(model["eval_accuracy"], 0.7739, places=3)
        self.assertAlmostEqual(model["macro_f1"], 0.7929, places=3)
        self.assertEqual(model["eval_samples"], 14868)
        self.assertEqual(
            model["confusion_matrix"],
            [[3964, 2237, 92], [525, 4475, 212], [17, 278, 3068]],
        )
        self.assertEqual(len(evaluation["feature_importances"]), 15)
        self.assertEqual(evaluation["feature_importances"][0]["feature"], "edge_density")

    def test_third_degree_legacy_spelling_normalizes(self) -> None:
        self.assertEqual(
            PredictionService._normalize_class_label("3nd degree burn"),
            BURN_CLASSES[2],
        )


if __name__ == "__main__":
    unittest.main()
