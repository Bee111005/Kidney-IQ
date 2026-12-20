"""UCI Chronic Kidney Disease dataset loading, cleaning, encoding, and imputation."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORY_MAP,
    COHORT_DATA_PATH,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TARGET_COL,
)


def load_raw_ckd_dataframe(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load a CKD dataset CSV (official UCI 400-row anchor or 20,000-row calibrated cohort)."""
    df = pd.read_csv(path)
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].map(
            lambda v: str(v).strip().lower() if pd.notna(v) and str(v).strip() not in ("", "?", "nan") else np.nan
        )
    return df


def encode_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw feature dataframe into a numeric matrix with NaNs preserved for imputation."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            mapping = CATEGORY_MAP[col]
            out[col] = df[col].map(
                lambda v: mapping.get(str(v).strip().lower(), np.nan)
                if pd.notna(v)
                else (float(v) if isinstance(v, (int, float)) else np.nan)
            )
            # Support already-encoded 0/1 values cleanly (e.g., from API or batch CSV)
            numeric_fallback = pd.to_numeric(df[col], errors="coerce")
            out[col] = out[col].where(out[col].notna(), numeric_fallback)
        else:
            out[col] = np.nan
    return out[ALL_FEATURES]


def encode_target(df: pd.DataFrame) -> np.ndarray:
    """Map UCI CKD classification label to binary target (ckd=1, notckd=0)."""
    return (df[TARGET_COL].astype(str).str.strip().str.lower() == "ckd").astype(int).values


class CKDPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free imputer + scaler for mixed clinical/laboratory CKD features."""

    def __init__(self):
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.scaler = StandardScaler()
        self.n_num = len(NUMERIC_FEATURES)

    def fit(self, X_df, y=None):
        arr = encode_features_df(X_df) if isinstance(X_df, pd.DataFrame) else pd.DataFrame(X_df, columns=ALL_FEATURES)
        num_part = self.num_imputer.fit_transform(arr[NUMERIC_FEATURES])
        cat_part = self.cat_imputer.fit_transform(arr[CATEGORICAL_FEATURES])
        combined = np.hstack([num_part, cat_part])
        self.scaler.fit(combined)
        return self

    def transform_imputed(self, X_df) -> np.ndarray:
        """Return imputed feature matrix in original clinical units (for tree models & SHAP display)."""
        arr = encode_features_df(X_df) if isinstance(X_df, pd.DataFrame) else pd.DataFrame(X_df, columns=ALL_FEATURES)
        num_part = self.num_imputer.transform(arr[NUMERIC_FEATURES])
        cat_part = self.cat_imputer.transform(arr[CATEGORICAL_FEATURES])
        return np.hstack([num_part, cat_part])

    def transform(self, X_df) -> np.ndarray:
        """Return imputed + standardized feature matrix."""
        return self.scaler.transform(self.transform_imputed(X_df))

    def get_defaults(self) -> dict:
        """Return imputed median/mode clinical defaults learned from training data."""
        defaults = {}
        for i, col in enumerate(NUMERIC_FEATURES):
            defaults[col] = round(float(self.num_imputer.statistics_[i]), 3)
        for i, col in enumerate(CATEGORICAL_FEATURES):
            val = int(round(float(self.cat_imputer.statistics_[i])))
            inv_map = {v: k for k, v in CATEGORY_MAP[col].items()}
            defaults[col] = inv_map.get(val, "no")
        return defaults
