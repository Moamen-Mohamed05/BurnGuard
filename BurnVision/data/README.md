# Data & Evaluation Artifacts Directory

This directory holds optional evaluation outputs exported from your training/testing notebooks.

## Optional File: `model_evaluation.json`

When your team finishes evaluating the four classifiers (`XGBoost`, `LightGBM`, `Decision Tree`, `Logistic Regression`), export the real metrics to `data/model_evaluation.json` using the schema below. The **Model Comparison** page will automatically load it and replace the `DEMO DATA` placeholders.

```json
{
  "is_demo": false,
  "dataset_info": "Burn Dataset Test Split (N = 300)",
  "classes": ["First-degree Burn", "Second-degree Burn", "Third-degree Burn"],
  "models": {
    "xgboost": {
      "accuracy": 0.0,
      "precision": 0.0,
      "recall": 0.0,
      "f1_score": 0.0,
      "confusion_matrix": [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
      ]
    }
  }
}
```
