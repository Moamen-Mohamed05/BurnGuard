# Data & Evaluation Artifacts

`model_evaluation.json` stores the reported validation F1 metrics and confusion
matrix for `models/burn_model_bundle.joblib`. Accuracy and feature importances
are read from the bundle at runtime; precision and recall are derived from the
confusion matrix. Replace this file only with results from a newly evaluated
model version, keeping the class order First-, Second-, then Third-degree.
