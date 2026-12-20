"""Modular Blueprint REST API routes for CKD screening, SHAP, cohort browser, and model lab."""
import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from ckd_engine.config import ALL_FEATURES, CATEGORY_OPTIONS, FEATURE_META, KEY_LABS, TARGET_COL

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _predictor():
    return current_app.config["CKD_PREDICTOR"]


@api_bp.route("/health")
def health():
    p = _predictor()
    return jsonify({
        "status": "ok",
        "service": "KidneyIQ CKD Prediction System",
        "records_loaded": int(len(p.scored_df)),
    })


@api_bp.route("/schema")
def schema():
    p = _predictor()
    return jsonify({
        "features": ALL_FEATURES,
        "key_labs": KEY_LABS,
        "meta": FEATURE_META,
        "category_options": CATEGORY_OPTIONS,
        "defaults": p.metrics.get("defaults", {}),
        "presets": {
            "healthy": {
                "age": 38, "bp": 74, "sg": 1.020, "al": 0, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 98, "bu": 26, "sc": 0.8, "sod": 141, "pot": 4.1,
                "hemo": 15.1, "pcv": 45, "wbcc": 7200, "rbcc": 5.2,
                "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
                "sex": "male",
            },
            "borderline": {
                "age": 56, "bp": 84, "sg": 1.015, "al": 1, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 138, "bu": 40, "sc": 1.2, "sod": 138, "pot": 4.5,
                "hemo": 13.0, "pcv": 39, "wbcc": 8000, "rbcc": 4.5,
                "htn": "yes", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
                "sex": "male",
            },
            "ckd_severe": {
                "age": 64, "bp": 96, "sg": 1.010, "al": 3, "su": 2,
                "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "notpresent",
                "bgr": 268, "bu": 92, "sc": 4.2, "sod": 131, "pot": 5.4,
                "hemo": 8.9, "pcv": 27, "wbcc": 11400, "rbcc": 3.2,
                "htn": "yes", "dm": "yes", "cad": "no", "appet": "poor", "pe": "yes", "ane": "yes",
                "sex": "male",
            },
        },
    })


@api_bp.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json() or {}
    try:
        result = _predictor().predict_one(payload, compute_shap=True)
        return jsonify({"status": "ok", **result})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@api_bp.route("/overview")
def overview():
    return jsonify(_predictor().metrics)


@api_bp.route("/cohort")
def cohort():
    p = _predictor()
    df = p.scored_df.copy()
    label = request.args.get("label", "").strip().lower()
    risk = request.args.get("risk", "").strip().lower()
    search = request.args.get("search", "").strip().lower()
    sort_col = request.args.get("sort", "ckd_probability")
    sort_dir = request.args.get("dir", "desc")
    page = max(0, int(request.args.get("page", 0)))
    per_page = min(100, max(5, int(request.args.get("per_page", 15))))

    df["row_id"] = df.index + 1
    if label in ("ckd", "notckd"):
        df = df[df[TARGET_COL] == label]
    if risk == "high":
        df = df[df["ckd_probability"] >= 0.70]
    elif risk == "moderate":
        df = df[(df["ckd_probability"] >= 0.35) & (df["ckd_probability"] < 0.70)]
    elif risk == "low":
        df = df[df["ckd_probability"] < 0.35]
    if search:
        df = df[
            df["row_id"].astype(str).str.contains(search)
            | df[TARGET_COL].astype(str).str.contains(search)
            | df["htn"].astype(str).str.lower().str.contains(search, na=False)
            | df["dm"].astype(str).str.lower().str.contains(search, na=False)
        ]

    valid_sorts = {"row_id", "age", "bp", "sc", "hemo", "bgr", "bu", "al", "ckd_probability"}
    if sort_col in valid_sorts:
        df = df.sort_values(sort_col, ascending=(sort_dir == "asc"), na_position="last")

    total = len(df)
    chunk = df.iloc[page * per_page : (page + 1) * per_page]

    def _clean(val):
        return None if pd.isna(val) else val

    rows = []
    for _, r in chunk.iterrows():
        prob = float(r["ckd_probability"])
        rows.append({
            "id": int(r["row_id"]),
            "age": _clean(r["age"]),
            "bp": _clean(r["bp"]),
            "sc": _clean(r["sc"]),
            "hemo": _clean(r["hemo"]),
            "bgr": _clean(r["bgr"]),
            "bu": _clean(r["bu"]),
            "al": _clean(r["al"]),
            "sod": _clean(r["sod"]),
            "htn": _clean(r["htn"]),
            "dm": _clean(r["dm"]),
            "ane": _clean(r["ane"]),
            "classification": str(r[TARGET_COL]),
            "ckd_pct": round(prob * 100, 1),
            "risk_tier": "high" if prob >= 0.70 else ("moderate" if prob >= 0.35 else "low"),
            "raw_payload": {c: _clean(r[c]) for c in ALL_FEATURES},
        })
    return jsonify({"total": total, "page": page, "per_page": per_page, "rows": rows})
