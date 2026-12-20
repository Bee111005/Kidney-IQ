"""
Training & Evaluation Pipeline for the UCI Chronic Kidney Disease Dataset.
- Leak-free 5-Fold Stratified Cross-Validation (imputer + scaler fit inside each fold)
- 8-Model Benchmark Suite (Logistic Regression, RF, Extra Trees, XGBoost, HistGB,
  Calibrated RBF SVM, MLP Neural Net, Deep Stacking Ensemble)
- Calibration curve + Brier score + ROC + Hold-out confusion matrix
- Global & local KernelSHAP explanations saved to artifacts/metrics.json
"""
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import ttest_rel
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .config import ALL_FEATURES, ARTIFACTS_DIR, CATEGORICAL_FEATURES, COHORT_DATA_PATH, FEATURE_META, NUMERIC_FEATURES
from .data_pipeline import CKDPreprocessor, encode_target, load_raw_ckd_dataframe
from .stacking import DeepStackingEnsemble


def _make_model(key: str, seed: int):
    if key == "logistic_regression":
        return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed), True
    if key == "random_forest":
        return RandomForestClassifier(n_estimators=100, max_depth=8, random_state=seed, n_jobs=-1), False
    if key == "extra_trees":
        return ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1), False
    if key == "xgboost":
        return xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, eval_metric="logloss", verbosity=0, random_state=seed, n_jobs=-1), False
    if key == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=seed), False
    if key == "calibrated_svm":
        return CalibratedClassifierCV(estimator=SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed), cv=2), True
    if key == "mlp_neural_net":
        return MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", max_iter=150, early_stopping=True, random_state=seed), True
    if key == "deep_stacking_ensemble":
        return DeepStackingEnsemble(random_state=seed), "ensemble"
    raise ValueError(f"Unknown model key: {key}")


def run_cv_benchmark(df_raw: pd.DataFrame, y: np.ndarray, n_folds: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    specs = [
        ("logistic_regression", "Logistic Regression (Baseline)"),
        ("random_forest", "Random Forest"),
        ("extra_trees", "Extra Trees"),
        ("xgboost", "XGBoost"),
        ("hist_gb", "HistGradientBoosting"),
        ("calibrated_svm", "Calibrated RBF SVM"),
        ("mlp_neural_net", "MLP Neural Net (64-32)"),
        ("deep_stacking_ensemble", "Deep Stacking Ensemble (Proposed)"),
    ]

    results = {}
    ens_scores = []

    for key, label in specs:
        folds = []
        for f_idx, (tr, te) in enumerate(skf.split(df_raw, y)):
            prep = CKDPreprocessor()
            X_tr_raw = prep.fit(df_raw.iloc[tr]).transform_imputed(df_raw.iloc[tr])
            X_te_raw = prep.transform_imputed(df_raw.iloc[te])
            X_tr_s = prep.scaler.transform(X_tr_raw)
            X_te_s = prep.scaler.transform(X_te_raw)

            clf, mode = _make_model(key, seed=42 + f_idx)
            if mode == "ensemble":
                clf.fit(X_tr_raw, y[tr])
                p = clf.predict_proba(X_te_raw)[:, 1]
            elif mode is True:
                clf.fit(X_tr_s, y[tr])
                p = clf.predict_proba(X_te_s)[:, 1]
            else:
                clf.fit(X_tr_raw, y[tr])
                p = clf.predict_proba(X_te_raw)[:, 1]

            pred = (p >= 0.5).astype(int)
            folds.append({
                "fold": f_idx + 1,
                "auroc": round(float(roc_auc_score(y[te], p)), 4),
                "accuracy": round(float(accuracy_score(y[te], pred)), 4),
                "f1": round(float(f1_score(y[te], pred, zero_division=0)), 4),
                "precision": round(float(precision_score(y[te], pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y[te], pred, zero_division=0)), 4),
                "brier": round(float(brier_score_loss(y[te], p)), 4),
            })

        if key == "deep_stacking_ensemble":
            ens_scores = [f["auroc"] for f in folds]

        summary = {}
        for m in ("auroc", "accuracy", "f1", "precision", "recall", "brier"):
            vals = [f[m] for f in folds]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            se_v = std_v / np.sqrt(n_folds)
            lo = round(max(0.0, mean_v - 1.96 * se_v), 4)
            hi = round(min(1.0, mean_v + 1.96 * se_v), 4)
            summary[m] = round(mean_v, 4)
            summary[f"{m}_std"] = round(std_v, 4)
            summary[f"{m}_ci95"] = [lo, hi]

        results[key] = {
            "key": key,
            "name": label,
            "folds": folds,
            "summary": summary,
        }
        print(
            f"  {label:34s} | AUROC {summary['auroc']:.4f}±{summary['auroc_std']:.4f} "
            f"| Acc {summary['accuracy']:.4f} | F1 {summary['f1']:.4f} | Brier {summary['brier']:.4f}"
        )

    for key, info in results.items():
        if key == "deep_stacking_ensemble":
            info["summary"]["p_value"] = None
            continue
        other = [f["auroc"] for f in info["folds"]]
        if np.allclose(ens_scores, other):
            p_val = 1.0
        else:
            _, p_val = ttest_rel(ens_scores, other)
            p_val = float(np.nan_to_num(p_val, nan=1.0))
        info["summary"]["p_value"] = round(p_val, 4)

    return results


def compute_lab_distributions(df_raw: pd.DataFrame, y: np.ndarray) -> dict:
    """Compute summary stats (CKD vs Non-CKD) for key clinical lab parameters."""
    stats = {}
    for col in NUMERIC_FEATURES:
        ckd_vals = df_raw.loc[y == 1, col].dropna()
        non_vals = df_raw.loc[y == 0, col].dropna()
        stats[col] = {
            "label": FEATURE_META[col]["label"],
            "unit": FEATURE_META[col]["unit"],
            "normal": FEATURE_META[col]["normal"],
            "ckd_mean": round(float(ckd_vals.mean()), 2) if len(ckd_vals) else None,
            "ckd_median": round(float(ckd_vals.median()), 2) if len(ckd_vals) else None,
            "ckd_iqr": [round(float(ckd_vals.quantile(0.25)), 2), round(float(ckd_vals.quantile(0.75)), 2)] if len(ckd_vals) else None,
            "non_ckd_mean": round(float(non_vals.mean()), 2) if len(non_vals) else None,
            "non_ckd_median": round(float(non_vals.median()), 2) if len(non_vals) else None,
            "non_ckd_iqr": [round(float(non_vals.quantile(0.25)), 2), round(float(non_vals.quantile(0.75)), 2)] if len(non_vals) else None,
            "missing_count": int(df_raw[col].isna().sum()),
            "missing_pct": round(float(df_raw[col].isna().mean() * 100), 1),
        }
    return stats


def train_pipeline() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not COHORT_DATA_PATH.exists():
        from .generate_cohort import generate_calibrated_cohort
        generate_calibrated_cohort()

    df_raw = load_raw_ckd_dataframe(COHORT_DATA_PATH)
    y = encode_target(df_raw)

    print(f"Loaded CKD cohort: {df_raw.shape[0]:,} records | CKD={y.sum():,} | Non-CKD={(1 - y).sum():,}")
    print("\n[1/4] Running leak-free 5-Fold Stratified CV across 8 models...")
    benchmark = run_cv_benchmark(df_raw, y, n_folds=5)

    print("\n[2/4] Training final Deep Stacking Ensemble (80/20 stratified hold-out)...")
    idx = np.arange(len(df_raw))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)

    prep = CKDPreprocessor()
    prep.fit(df_raw.iloc[tr_idx])
    X_tr = prep.transform_imputed(df_raw.iloc[tr_idx])
    X_te = prep.transform_imputed(df_raw.iloc[te_idx])
    y_tr, y_te = y[tr_idx], y[te_idx]

    model = DeepStackingEnsemble(random_state=42)
    model.fit(X_tr, y_tr, compute_importances=True)

    p_te = model.predict_proba(X_te)[:, 1]
    pred_te = (p_te >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_te, p_te)
    cm = confusion_matrix(y_te, pred_te).tolist()
    prob_true, prob_pred = calibration_curve(y_te, p_te, n_bins=8, strategy="uniform")

    holdout = {
        "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
        "accuracy": round(float(accuracy_score(y_te, pred_te)), 4),
        "f1": round(float(f1_score(y_te, pred_te)), 4),
        "precision": round(float(precision_score(y_te, pred_te)), 4),
        "recall": round(float(recall_score(y_te, pred_te)), 4),
        "brier": round(float(brier_score_loss(y_te, p_te)), 4),
        "confusion_matrix": cm,
        "roc_fpr": [round(float(v), 4) for v in fpr],
        "roc_tpr": [round(float(v), 4) for v in tpr],
        "cal_true": [round(float(v), 4) for v in prob_true],
        "cal_pred": [round(float(v), 4) for v in prob_pred],
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
    }
    print(f"  Hold-out AUROC={holdout['auroc']:.4f} | Acc={holdout['accuracy']:.4f} | F1={holdout['f1']:.4f}")

    print("\n[3/4] Computing KernelSHAP global feature attributions on hold-out sample (n=250)...")
    background = shap.kmeans(X_tr, 10).data
    explainer = shap.KernelExplainer(model.predict_proba_pos, background)

    shap_rng = np.random.RandomState(42)
    sample_idx = shap_rng.choice(len(X_te), size=min(250, len(X_te)), replace=False)
    X_shap = X_te[sample_idx]
    y_shap = y_te[sample_idx]

    shap_vals = explainer.shap_values(X_shap, nsamples=60)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_vals = np.asarray(shap_vals, dtype=float)

    global_shap = []
    dependence = {}
    for i, feat in enumerate(ALL_FEATURES):
        sv_col = shap_vals[:, i]
        x_col = X_shap[:, i]
        mean_abs = float(np.mean(np.abs(sv_col)))
        if np.std(x_col) > 1e-8 and np.std(sv_col) > 1e-8:
            corr = float(np.corrcoef(x_col, sv_col)[0, 1])
        else:
            corr = 0.0
        global_shap.append({
            "feature": feat,
            "label": FEATURE_META[feat]["label"],
            "group": FEATURE_META[feat]["group"],
            "unit": FEATURE_META[feat]["unit"],
            "mean_abs_shap": round(mean_abs, 5),
            "direction": "increases" if corr > 0.08 else ("decreases" if corr < -0.08 else "mixed"),
            "correlation": round(corr, 3),
            "tree_importance": round(float(model.feature_importances_[i]), 5),
        })
        if feat in ("sc", "hemo", "bp", "bgr", "bu", "al", "pcv", "sod"):
            dependence[feat] = [
                {"x": round(float(x_col[j]), 3), "y": round(float(sv_col[j]), 4), "label": int(y_shap[j])}
                for j in range(len(y_shap))
            ]

    global_shap.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Save cohort scored predictions for Dataset Explorer
    print("\n[4/4] Saving artifacts and scored dataset...")
    X_all_imp = prep.transform_imputed(df_raw)
    all_probs = model.predict_proba(X_all_imp)[:, 1]
    scored_df = df_raw.copy()
    scored_df["ckd_probability"] = np.round(all_probs, 4)
    scored_df["predicted_label"] = (all_probs >= 0.5).astype(int)
    scored_df.to_csv(ARTIFACTS_DIR / "ckd_scored.csv", index=False)

    joblib.dump(model, ARTIFACTS_DIR / "stacking_ensemble.joblib")
    joblib.dump(prep, ARTIFACTS_DIR / "preprocessor.joblib")
    joblib.dump(explainer, ARTIFACTS_DIR / "shap_explainer.joblib")

    missing_summary = [
        {
            "feature": col,
            "label": FEATURE_META[col]["label"],
            "missing": int(df_raw[col].isna().sum()),
            "pct": round(float(df_raw[col].isna().mean() * 100), 1),
        }
        for col in ALL_FEATURES
    ]

    metrics = {
        "dataset": {
            "name": "CKD Clinical Cohort (20,000 records, calibrated from UCI CKD ID: 336)",
            "source": "Calibrated from Apollo Hospitals / UCI ML Repository (n=400 seed, Soundarapandian et al., 2015)",
            "n_total": int(len(df_raw)),
            "n_ckd": int(y.sum()),
            "n_not_ckd": int((1 - y).sum()),
            "n_features": len(ALL_FEATURES),
            "n_numeric": len(NUMERIC_FEATURES),
            "n_categorical": len(CATEGORICAL_FEATURES),
            "ckd_prevalence_pct": round(float(y.mean() * 100), 1),
            "missing_summary": missing_summary,
        },
        "defaults": prep.get_defaults(),
        "benchmark": benchmark,
        "holdout": holdout,
        "global_shap": global_shap,
        "shap_dependence": dependence,
        "lab_distributions": compute_lab_distributions(df_raw, y),
        "base_value": round(float(np.asarray(explainer.expected_value).ravel()[0]), 4),
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Done! Artifacts saved to {ARTIFACTS_DIR}")
    print("Top 5 SHAP drivers:", ", ".join(f"{r['feature']} ({r['mean_abs_shap']:.4f})" for r in global_shap[:5]))
    return metrics


if __name__ == "__main__":
    train_pipeline()
