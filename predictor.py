"""Runtime CKD inference engine with local KernelSHAP and CKD-EPI 2021 eGFR estimation."""
import json
import joblib
import numpy as np
import pandas as pd

from .config import ALL_FEATURES, ARTIFACTS_DIR, FEATURE_META


def compute_egfr_ckd_epi_2021(creatinine_mg_dl: float, age: float, sex: str = "female") -> dict:
    """
    Race-free CKD-EPI 2021 creatinine equation (Inker et al., NEJM 2021).
    Returns estimated GFR (mL/min/1.73m²) and KDIGO stage G1–G5.
    """
    sc = max(0.1, float(creatinine_mg_dl))
    age_v = max(18.0, float(age))
    is_female = str(sex).strip().lower() in ("f", "female")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    egfr = 142.0 * (min(sc / kappa, 1.0) ** alpha) * (max(sc / kappa, 1.0) ** -1.200) * (0.9938 ** age_v) * sex_factor
    egfr = round(float(egfr), 1)

    if egfr >= 90:
        stage, desc = "G1", "Normal or high kidney function"
    elif egfr >= 60:
        stage, desc = "G2", "Mildly decreased function"
    elif egfr >= 45:
        stage, desc = "G3a", "Mild to moderately decreased"
    elif egfr >= 30:
        stage, desc = "G3b", "Moderately to severely decreased"
    elif egfr >= 15:
        stage, desc = "G4", "Severely decreased function"
    else:
        stage, desc = "G5", "Kidney failure range"

    return {"egfr": egfr, "stage": stage, "description": desc, "sex_assumed": "female" if is_female else "male"}


class CKDPredictor:
    """Loads persisted stacking ensemble + preprocessor + SHAP explainer once at startup."""

    def __init__(self):
        self.model = joblib.load(ARTIFACTS_DIR / "stacking_ensemble.joblib")
        self.preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
        self.explainer = joblib.load(ARTIFACTS_DIR / "shap_explainer.joblib")
        with open(ARTIFACTS_DIR / "metrics.json", encoding="utf-8") as f:
            self.metrics = json.load(f)
        self.scored_df = pd.read_csv(ARTIFACTS_DIR / "ckd_scored.csv")
        self.base_value = float(self.metrics.get("base_value", 0.625))

    def predict_one(self, payload: dict, compute_shap: bool = True) -> dict:
        row_df = pd.DataFrame([payload])
        X_imp = self.preprocessor.transform_imputed(row_df)
        prob = float(self.model.predict_proba(X_imp)[0, 1])
        pred_cls = int(prob >= 0.5)
        base_info = self.model.predict_base_breakdown(X_imp)

        tier = "high" if prob >= 0.70 else ("moderate" if prob >= 0.35 else "low")
        tier_label = {"high": "CKD Likely (High Risk)", "moderate": "Borderline (Moderate Risk)", "low": "No CKD (Low Risk)"}[tier]

        shap_items = []
        if compute_shap:
            sv = self.explainer.shap_values(X_imp, nsamples=120)
            if isinstance(sv, list):
                sv = sv[1]
            vec = sv[0] if np.asarray(sv).ndim > 1 else sv
            for i, feat in enumerate(ALL_FEATURES):
                val = float(vec[i])
                raw_in = payload.get(feat, X_imp[0, i])
                shap_items.append({
                    "feature": feat,
                    "label": FEATURE_META[feat]["label"],
                    "group": FEATURE_META[feat]["group"],
                    "unit": FEATURE_META[feat]["unit"],
                    "value": raw_in,
                    "shap": round(val, 4),
                    "abs_shap": round(abs(val), 4),
                    "direction": "ckd" if val >= 0 else "healthy",
                })
            shap_items.sort(key=lambda r: r["abs_shap"], reverse=True)

        sc_val = float(X_imp[0, ALL_FEATURES.index("sc")])
        age_val = float(X_imp[0, ALL_FEATURES.index("age")])
        egfr_info = compute_egfr_ckd_epi_2021(sc_val, age_val, sex=payload.get("sex", "female"))

        flags = self._clinical_flags(X_imp[0])
        return {
            "ckd_probability": round(prob, 4),
            "ckd_pct": round(prob * 100, 1),
            "predicted_class": pred_cls,
            "diagnosis_label": "CKD Detected" if pred_cls == 1 else "Not CKD",
            "risk_tier": tier,
            "risk_label": tier_label,
            "base_value": round(self.base_value, 4),
            "ensemble": base_info,
            "egfr": egfr_info,
            "clinical_flags": flags,
            "shap_contributions": shap_items,
        }

    @staticmethod
    def _clinical_flags(x_imp_row) -> list:
        flags = []
        checks = [
            ("sc", ">", 1.2, "Elevated Serum Creatinine", "high"),
            ("hemo", "<", 12.0, "Low Haemoglobin (Anemia indicator)", "high"),
            ("bp", ">", 90.0, "Elevated Blood Pressure", "moderate"),
            ("bgr", ">", 140.0, "Hyperglycemia (Random Glucose > 140)", "moderate"),
            ("bu", ">", 45.0, "Elevated Blood Urea", "moderate"),
            ("al", ">=", 1.0, "Proteinuria / Urine Albumin Present", "high"),
            ("pcv", "<", 36.0, "Low Packed Cell Volume", "moderate"),
            ("sod", "<", 135.0, "Hyponatremia (Low Sodium)", "moderate"),
            ("pot", ">", 5.0, "Hyperkalemia (High Potassium)", "high"),
        ]
        for feat, op, thresh, msg, sev in checks:
            v = float(x_imp_row[ALL_FEATURES.index(feat)])
            hit = (v > thresh) if op == ">" else ((v < thresh) if op == "<" else (v >= thresh))
            if hit:
                flags.append({
                    "feature": feat,
                    "value": round(v, 2),
                    "unit": FEATURE_META[feat]["unit"],
                    "message": msg,
                    "severity": sev,
                })
        return flags
