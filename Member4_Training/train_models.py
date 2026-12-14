import json
import re
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "member3_outputs" / "final_features_46.csv"


# =====================================================================
# STEP 1: Tabular Feature Engineering on Top of the 46 Base Features
# =====================================================================
def engineer_features(df_46: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the exact 46 features produced by Members 1, 2, and 3
    and adds domain-specific statistical & interaction features (46 -> 107).
    """
    df = df_46.copy()
    eps = 1e-6

    # --- A. Rotation-Invariant GLCM Texture Features (Member 3) ---
    glcm_metrics = ["contrast", "homogeneity", "energy", "entropy"]
    angles = ["0deg", "45deg", "90deg", "135deg"]

    for metric in glcm_metrics:
        cols = [f"{metric}_{ang}" for ang in angles if f"{metric}_{ang}" in df.columns]
        if len(cols) == 4:
            vals = df[cols].values
            df[f"glcm_{metric}_mean"] = np.mean(vals, axis=1)
            df[f"glcm_{metric}_std"] = np.std(vals, axis=1)
            df[f"glcm_{metric}_range"] = np.max(vals, axis=1) - np.min(vals, axis=1)

    if "glcm_contrast_mean" in df.columns and "glcm_homogeneity_mean" in df.columns:
        df["glcm_contrast_to_homog"] = df["glcm_contrast_mean"] / (df["glcm_homogeneity_mean"] + eps)
        df["glcm_texture_complexity"] = df["glcm_contrast_mean"] * df["glcm_entropy_mean"]

    # --- B. Shape Compactness & Chain-Code Entropy (Member 3) ---
    if {"shape_area", "shape_perimeter"}.issubset(df.columns):
        area = np.maximum(df["shape_area"].values, 0.0)
        perim = np.maximum(df["shape_perimeter"].values, 0.0)
        df["shape_compactness"] = (perim ** 2) / (4.0 * np.pi * area + eps)
        df["shape_area_perim_ratio"] = area / (perim + eps)
        df["log_shape_area"] = np.log1p(area)
        df["log_shape_perimeter"] = np.log1p(perim)

    chain_cols = [f"chain_dir_{i}" for i in range(8) if f"chain_dir_{i}" in df.columns]
    if len(chain_cols) == 8:
        p = np.clip(df[chain_cols].values, 0.0, 1.0)
        p_norm = p / (np.sum(p, axis=1, keepdims=True) + eps)
        df["chain_entropy"] = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1)
        df["chain_max_dir"] = np.max(p_norm, axis=1)
        cardinal = p_norm[:, 0] + p_norm[:, 2] + p_norm[:, 4] + p_norm[:, 6]
        diagonal = p_norm[:, 1] + p_norm[:, 3] + p_norm[:, 5] + p_norm[:, 7]
        df["chain_cardinal_minus_diag"] = cardinal - diagonal

    # --- C. Edge & Gradient Interactions (Member 2) ---
    if {"edge_density", "mean_edge_strength", "orientation_ratio"}.issubset(df.columns):
        df["edge_strength_x_density"] = df["mean_edge_strength"] * df["edge_density"]
        df["edge_strength_per_density"] = df["mean_edge_strength"] / (df["edge_density"] + eps)
        df["log_orientation_ratio"] = np.log1p(np.maximum(df["orientation_ratio"].values, 0.0))

    # --- D. Color Channel Heterogeneity & Cross-Channel Ratios (Member 1) ---
    known_m2_m3 = {
        "edge_density", "mean_edge_strength", "orientation_ratio",
        "shape_area", "shape_perimeter", "shape_circularity", "shape_aspect_ratio",
        *chain_cols,
        *[f"{m}_{a}" for m in glcm_metrics for a in angles],
    }
    m1_cols = [c for c in df_46.columns if c not in known_m2_m3]

    mean_cols = [c for c in m1_cols if "mean" in c.lower()]
    for m_col in mean_cols:
        s_col = re.sub("mean", "std", m_col, flags=re.IGNORECASE)
        if s_col in df.columns:
            ch_name = re.sub("_?mean_?", "", m_col, flags=re.IGNORECASE) or m_col
            df[f"color_cv_{ch_name}"] = df[s_col] / (np.abs(df[m_col]) + eps)

    for i in range(len(mean_cols)):
        for j in range(i + 1, len(mean_cols)):
            c1, c2 = mean_cols[i], mean_cols[j]
            df[f"diff_{c1}_minus_{c2}"] = df[c1] - df[c2]

    std_cols = [c for c in m1_cols if "std" in c.lower()]
    if std_cols:
        df["m1_total_color_std"] = df[std_cols].mean(axis=1)
        if "edge_density" in df.columns:
            df["color_std_x_edges"] = df["m1_total_color_std"] * df["edge_density"]
        if "glcm_contrast_mean" in df.columns:
            df["color_std_x_glcm_contrast"] = df["m1_total_color_std"] * df["glcm_contrast_mean"]

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def get_base_image_id(filename: str) -> str:
    """Groups augmented copies of the same original image together to prevent data leakage."""
    m = re.search(r"(img\d+)", str(filename), flags=re.IGNORECASE)
    return m.group(1).lower() if m else Path(str(filename)).stem.split("_jpg")[0]


def make_feature_selector() -> SelectFromModel:
    """Selects informative features above 0.5x mean importance using compact pruned trees."""
    return SelectFromModel(
        ExtraTreesClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        ),
        threshold="0.5*mean",
    )


def extract_top_features(pipe: Pipeline, eng_feature_cols: list[str], top_n: int = 15) -> dict[str, float]:
    """Extracts normalized feature importances mapped back to engineered feature names."""
    sel_mask = pipe.named_steps["select"].get_support()
    selected_cols = np.array(eng_feature_cols)[sel_mask]
    clf_step = pipe.named_steps["clf"]

    raw_imp = None
    if hasattr(clf_step, "feature_importances_"):
        raw_imp = np.asarray(clf_step.feature_importances_, dtype=np.float64)
        if raw_imp.sum() > 0:
            raw_imp = raw_imp / raw_imp.sum()
    elif hasattr(clf_step, "named_estimators_"):
        weights = getattr(clf_step, "weights", None) or [1.0] * len(clf_step.estimators_)
        acc_imp = np.zeros(len(selected_cols), dtype=np.float64)
        total_w = 0.0
        for est, w in zip(clf_step.estimators_, weights):
            if hasattr(est, "feature_importances_"):
                est_imp = np.asarray(est.feature_importances_, dtype=np.float64)
                if est_imp.sum() > 0:
                    est_imp = est_imp / est_imp.sum()
                acc_imp += float(w) * est_imp
                total_w += float(w)
        if total_w > 0:
            raw_imp = acc_imp / total_w

    if raw_imp is None:
        return {}

    return {
        str(k): round(float(v), 5)
        for k, v in pd.Series(raw_imp, index=selected_cols)
        .sort_values(ascending=False)
        .head(top_n)
        .items()
    }


# =====================================================================
# STEP 2: Main Training, 6-Model Comparison & Compact Bundle Export
# =====================================================================
if __name__ == "__main__":
    raw_df = pd.read_csv(CSV_PATH)
    raw_df = raw_df[raw_df["label"] != "unlabeled"].copy()

    meta_cols = ["filename", "split", "label"]
    base_feature_cols = [c for c in raw_df.columns if c not in meta_cols]

    X_all_eng = engineer_features(raw_df[base_feature_cols])
    eng_feature_cols = list(X_all_eng.columns)

    le = LabelEncoder()
    y_all = le.fit_transform(raw_df["label"])
    class_names = list(le.classes_)

    train_mask = (raw_df["split"] == "train").values
    eval_mask = raw_df["split"].isin(["valid", "test"]).values

    X_train_full = X_all_eng.iloc[train_mask].reset_index(drop=True)
    y_train_full = y_all[train_mask]
    groups_train = raw_df.iloc[train_mask]["filename"].apply(get_base_image_id).values

    X_eval = X_all_eng.iloc[eval_mask].reset_index(drop=True)
    y_eval = y_all[eval_mask]

    print(f"Base features: {len(base_feature_cols)} -> Engineered features: {len(eng_feature_cols)}")
    print(f"Train samples: {len(X_train_full)} | Eval samples: {len(X_eval)}")
    print(f"Classes: {class_names}\n")

    # Group-aware split (85% train / 15% monitor) to find optimal tree count without overfitting
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, val_idx = next(gss.split(X_train_full, y_train_full, groups=groups_train))

    prep_es = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    X_tr_sc = prep_es.fit_transform(X_train_full.iloc[tr_idx])
    X_val_sc = prep_es.transform(X_train_full.iloc[val_idx])
    y_tr, y_val = y_train_full[tr_idx], y_train_full[val_idx]

    # 1. Find optimal stopping iteration for LightGBM
    lgb_search = LGBMClassifier(
        n_estimators=1200,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.04,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_search.fit(
        X_tr_sc,
        y_tr,
        eval_set=[(X_val_sc, y_val)],
        callbacks=[early_stopping(stopping_rounds=30, verbose=False), log_evaluation(0)],
    )
    best_lgb_trees = max(int(lgb_search.best_iteration_), 100)

    # 2. Find optimal stopping iteration for XGBoost
    xgb_search = XGBClassifier(
        n_estimators=1200,
        max_depth=5,
        learning_rate=0.04,
        min_child_weight=6,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        early_stopping_rounds=30,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(X_tr_sc, y_tr, eval_set=[(X_val_sc, y_val)], verbose=False)
    best_xgb_trees = max(int(xgb_search.best_iteration), 100)

    print(f"Optimal iterations found -> LightGBM: {best_lgb_trees} trees | XGBoost: {best_xgb_trees} trees\n")

    # 3. Define compact, high-accuracy candidate classifiers
    lgb_final = LGBMClassifier(
        n_estimators=best_lgb_trees,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.04,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    xgb_final = XGBClassifier(
        n_estimators=best_xgb_trees,
        max_depth=5,
        learning_rate=0.04,
        min_child_weight=6,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    et_balanced = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=6,
        max_features=0.5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    et_natural = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=6,
        max_features=0.5,
        class_weight=None,
        random_state=42,
        n_jobs=-1,
    )

    rf_tuned = RandomForestClassifier(
        n_estimators=160,
        max_depth=16,
        min_samples_leaf=6,
        max_features=0.5,
        class_weight=None,
        random_state=42,
        n_jobs=-1,
    )

    ensemble_clf = VotingClassifier(
        estimators=[
            ("et_nat", et_natural),
            ("et_bal", et_balanced),
            ("rf", rf_tuned),
            ("lgb", lgb_final),
        ],
        voting="soft",
        weights=[3, 2, 2, 1],
        n_jobs=-1,
    )

    models = {
        "extratrees": ("ExtraTrees (Balanced Weights)", et_balanced),
        "extratrees_natural": ("ExtraTrees (Natural Weights)", et_natural),
        "random_forest": ("Random Forest (Tuned)", rf_tuned),
        "soft_voting": ("Soft Voting Ensemble", ensemble_clf),
        "lightgbm": (f"LightGBM ({best_lgb_trees} trees)", lgb_final),
        "xgboost": (f"XGBoost ({best_xgb_trees} trees)", xgb_final),
    }

    all_pipelines = {}
    evaluation_results = {}
    best_f1, best_acc, best_key, best_name = -1.0, 0.0, "", ""

    for model_key, (display_name, clf) in models.items():
        t_train = time.perf_counter()
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("select", make_feature_selector()),
            ("clf", clf),
        ])
        pipe.fit(X_train_full, y_train_full)
        train_time_sec = round(time.perf_counter() - t_train, 2)

        train_acc = float(accuracy_score(y_train_full, pipe.predict(X_train_full)))

        t_inf = time.perf_counter()
        eval_preds = pipe.predict(X_eval)
        avg_inf_ms = round(((time.perf_counter() - t_inf) / len(X_eval)) * 1000.0, 3)

        eval_acc = float(accuracy_score(y_eval, eval_preds))
        eval_f1_weighted = float(f1_score(y_eval, eval_preds, average="weighted"))
        eval_f1_macro = float(f1_score(y_eval, eval_preds, average="macro"))
        prec_m, rec_m, _, _ = precision_recall_fscore_support(y_eval, eval_preds, average="macro")
        prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(y_eval, eval_preds, average=None)
        cm = [[int(x) for x in row] for row in confusion_matrix(y_eval, eval_preds)]

        sel_mask = pipe.named_steps["select"].get_support()
        top_features = extract_top_features(pipe, eng_feature_cols, top_n=15)

        all_pipelines[model_key] = pipe
        evaluation_results[model_key] = {
            "key": model_key,
            "display_name": display_name,
            "train_accuracy": round(train_acc, 4),
            "eval_accuracy": round(eval_acc, 4),
            "overfitting_gap": round(train_acc - eval_acc, 4),
            "macro_precision": round(float(prec_m), 4),
            "macro_recall": round(float(rec_m), 4),
            "macro_f1": round(eval_f1_macro, 4),
            "weighted_f1": round(eval_f1_weighted, 4),
            "train_time_sec": train_time_sec,
            "avg_inference_ms": avg_inf_ms,
            "selected_features_count": int(sel_mask.sum()),
            "total_features_count": len(eng_feature_cols),
            "eval_samples": int(len(y_eval)),
            "confusion_matrix": cm,
            "per_class": {
                cls_name: {
                    "precision": round(float(prec_c[i]), 4),
                    "recall": round(float(rec_c[i]), 4),
                    "f1_score": round(float(f1_c[i]), 4),
                    "support": int(sup_c[i]),
                }
                for i, cls_name in enumerate(class_names)
            },
            "top_features": top_features,
        }

        print(f"================ {display_name} ================")
        print(
            f"Train Acc: {train_acc:.4f} | Eval Acc: {eval_acc:.4f} | "
            f"Gap: {train_acc - eval_acc:+.4f} | Macro F1: {eval_f1_macro:.4f} | Weighted F1: {eval_f1_weighted:.4f}"
        )
        print(classification_report(y_eval, eval_preds, target_names=class_names))

        if eval_f1_weighted > best_f1:
            best_f1 = eval_f1_weighted
            best_acc = eval_acc
            best_key = model_key
            best_name = display_name

    ranking = sorted(
        evaluation_results.keys(),
        key=lambda k: evaluation_results[k]["weighted_f1"],
        reverse=True,
    )

    report_payload = {
        "best_model_key": best_key,
        "best_model_name": best_name,
        "ranking": ranking,
        "class_names": class_names,
        "models": evaluation_results,
    }

    # Save full 6-model benchmark JSON (~15 KB)
    json_path = BASE_DIR / "all_models_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    # Save compact deployable bundle (under ~35 MB with compress=5)
    deploy_keys = {best_key, "extratrees", "lightgbm", "xgboost"}
    compact_pipelines = {k: v for k, v in all_pipelines.items() if k in deploy_keys}

    bundle_path = BASE_DIR / "burn_model_bundle.joblib"
    joblib.dump(
        {
            "pipeline": all_pipelines[best_key],
            "all_pipelines": compact_pipelines,
            "evaluation_report": report_payload,
            "class_names": class_names,
            "base_feature_cols": base_feature_cols,
            "feature_cols": eng_feature_cols,
            "best_model_key": best_key,
            "best_model_name": best_name,
            "best_accuracy": best_acc,
        },
        bundle_path,
        compress=5,
    )

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"\n>>> Winner Selected: {best_name} [{best_key}] | Eval Acc: {best_acc:.4f}")
    print(f">>> Bundle Size: {size_mb:.2f} MB (Ready for GitHub & Cloud Deploy)")