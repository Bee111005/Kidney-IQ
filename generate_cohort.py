"""
Generate a realistic 20,000-record Chronic Kidney Disease (CKD) screening cohort
calibrated to the official UCI CKD dataset (ID: 336) marginal statistics, with
natural clinical overlap, comorbidities, and unmeasured biological variance.

Unlike cleanly separable synthetic splits, real-world screening cohorts include:
  - Early-stage CKD patients whose serum creatinine/haemoglobin are still borderline
  - Non-CKD patients with overlapping hypertension, diabetes, or mild anemia
  - Measurement jitter and unmeasured lifestyle/medication/genetic confounders
"""
import numpy as np
import pandas as pd

from .config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORY_OPTIONS,
    COHORT_DATA_PATH,
    COHORT_SIZE,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TARGET_COL,
)
from .data_pipeline import load_raw_ckd_dataframe

INT_COLS = {"age", "bp", "al", "su", "bgr", "bu", "pcv", "wbcc"}
DEC1_COLS = {"sc", "pot", "hemo", "rbcc", "sod"}
SG_LEVELS = np.array([1.005, 1.010, 1.015, 1.020, 1.025])


def generate_calibrated_cohort(n_records: int = COHORT_SIZE, seed: int = 42, noise_sd: float = 2.57) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = load_raw_ckd_dataframe(RAW_DATA_PATH)

    # Generate realistic overlapping population features anchored to UCI empirical marginals
    num_df = raw[NUMERIC_FEATURES].copy()
    num_filled = num_df.fillna(num_df.median())
    mu = num_filled.mean().values
    cov = np.cov(num_filled.values, rowvar=False)
    std = np.maximum(num_filled.std(ddof=1).values, 1e-4)
    # Regularized population covariance so realistic combinations occur naturally
    cov_reg = 0.65 * cov + 0.35 * np.diag(np.diag(cov))

    samples = rng.multivariate_normal(mean=mu, cov=cov_reg, size=n_records)
    df = pd.DataFrame(samples, columns=NUMERIC_FEATURES)

    # Clip to clinically plausible bounds derived from UCI CKD
    for col in NUMERIC_FEATURES:
        lo = float(raw[col].min())
        hi = float(raw[col].max())
        df[col] = df[col].clip(lo, hi)

    # Sample marginal categorical risk factors with realistic prevalence
    for col in CATEGORICAL_FEATURES:
        opts = CATEGORY_OPTIONS[col]
        vc = raw[col].dropna().value_counts()
        probs = np.array([vc.get(o, 0) + 1.0 for o in opts], dtype=float)
        probs = probs / probs.sum()
        df[col] = rng.choice(opts, size=n_records, p=probs)

    # Realistic clinical rounding & urinalysis dipstick steps
    for col in INT_COLS:
        df[col] = df[col].round(0).astype(int)
    for col in DEC1_COLS:
        df[col] = df[col].round(1)
    sg_idx = np.argmin(np.abs(df["sg"].values[:, None] - SG_LEVELS[None, :]), axis=1)
    df["sg"] = SG_LEVELS[sg_idx]
    df["al"] = df["al"].clip(0, 5).astype(int)
    df["su"] = df["su"].clip(0, 5).astype(int)

    # Binary risk-factor indicators for latent CKD logistic risk model
    z_sc = (df["sc"].values - df["sc"].mean()) / (df["sc"].std() + 1e-6)
    z_hemo = (df["hemo"].values - df["hemo"].mean()) / (df["hemo"].std() + 1e-6)
    z_al = (df["al"].values - df["al"].mean()) / (df["al"].std() + 1e-6)
    z_sg = (df["sg"].values - df["sg"].mean()) / (df["sg"].std() + 1e-6)
    z_bu = (df["bu"].values - df["bu"].mean()) / (df["bu"].std() + 1e-6)
    z_bgr = (df["bgr"].values - df["bgr"].mean()) / (df["bgr"].std() + 1e-6)
    z_bp = (df["bp"].values - df["bp"].mean()) / (df["bp"].std() + 1e-6)
    z_pcv = (df["pcv"].values - df["pcv"].mean()) / (df["pcv"].std() + 1e-6)
    z_sod = (df["sod"].values - df["sod"].mean()) / (df["sod"].std() + 1e-6)
    z_pot = (df["pot"].values - df["pot"].mean()) / (df["pot"].std() + 1e-6)
    z_age = (df["age"].values - df["age"].mean()) / (df["age"].std() + 1e-6)

    htn = (df["htn"].values == "yes").astype(float)
    dm = (df["dm"].values == "yes").astype(float)
    ane = (df["ane"].values == "yes").astype(float)
    pe = (df["pe"].values == "yes").astype(float)
    rbc_ab = (df["rbc"].values == "abnormal").astype(float)
    pc_ab = (df["pc"].values == "abnormal").astype(float)
    appet_poor = (df["appet"].values == "poor").astype(float)

    # Clinically grounded risk log-odds with non-linear interactions + unmeasured variance
    logit = (
        0.85 * z_sc
        - 0.78 * z_hemo
        + 0.72 * z_al
        - 0.55 * z_sg
        + 0.42 * z_bu
        + 0.34 * z_bgr
        + 0.30 * z_bp
        - 0.38 * z_pcv
        - 0.22 * z_sod
        + 0.18 * z_pot
        + 0.20 * z_age
        + 0.90 * htn
        + 0.80 * dm
        + 0.55 * ane
        + 0.45 * pe
        + 0.50 * rbc_ab
        + 0.40 * pc_ab
        + 0.35 * appet_poor
        + 0.35 * np.maximum(0.0, z_sc) * htn
        + 0.25 * np.maximum(0.0, z_al) * dm
        + rng.normal(0.0, noise_sd, size=n_records)
    )

    # Calibrate threshold to match UCI CKD prevalence (62.5% CKD / 37.5% Not CKD)
    ckd_prev = float((raw[TARGET_COL] == "ckd").mean())
    threshold = float(np.quantile(logit, 1.0 - ckd_prev))
    y_bin = (logit >= threshold).astype(int)
    df[TARGET_COL] = np.where(y_bin == 1, "ckd", "notckd")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = df[ALL_FEATURES + [TARGET_COL]]

    COHORT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(COHORT_DATA_PATH, index=False)
    print(f"Generated realistic CKD cohort: {df.shape} -> {COHORT_DATA_PATH}")
    print(f"Class balance: {df[TARGET_COL].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    generate_calibrated_cohort()
