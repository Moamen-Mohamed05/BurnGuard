# Trained Models Directory

Place the trained ML artifacts from your Computer Vision pipeline in this folder so **BurnVision** can automatically switch from **DEMO MODE** to **LIVE MODEL MODE**.

## Expected Files

| File | Purpose | Required? |
| :--- | :--- | :--- |
| `xgboost_model.joblib` | Trained XGBoost classifier | At least one classifier |
| `lightgbm_model.joblib` | Trained LightGBM classifier | At least one classifier |
| `decision_tree_model.joblib` | Trained Decision Tree classifier | At least one classifier |
| `logistic_regression_model.joblib` | Trained Logistic Regression classifier | At least one classifier |
| `feature_scaler.joblib` | Fitted `StandardScaler` / `MinMaxScaler` / transformer used during training | Recommended (if used in training) |
| `feature_schema.json` | Exact ordered list of the 46 feature names and categories (`Color`, `Shape`, `Texture`) | Recommended |

## Expected `feature_schema.json` Format

```json
{
  "version": "1.0",
  "feature_count": 46,
  "features": [
    {"index": 0, "name": "lab_l_mean", "category": "Color", "description": "Mean L* channel inside lesion mask"},
    {"index": 1, "name": "lab_a_mean", "category": "Color", "description": "Mean a* channel inside lesion mask"}
  ]
}
```

## Model Interface Contract

Each `.joblib` (or `.pkl`) classifier loaded by `services/model_loader.py` must implement:

1. `predict(X)` where `X` has shape `(1, 46)` -> returns an integer class index (`0`, `1`, `2`) or string label matching `BURN_CLASSES` in `config.py`.
2. Optional `predict_proba(X)` -> returns probabilities of shape `(1, 3)` corresponding to `[First-degree Burn, Second-degree Burn, Third-degree Burn]`.

## Plugging In Your Feature Extraction Code

Update `services/feature_extractor.py` (`FeatureExtractor.extract_features`) so it computes the **exact 46 features in the exact training order** from the preprocessed image and lesion mask returned by `services/image_processor.py`.
