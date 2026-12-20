"""
launch.py — KidneyIQ CKD Prediction System
Single-command entry point:
  1. Verifies the official UCI Chronic Kidney Disease dataset is present.
  2. Trains the Deep Stacking Ensemble & computes KernelSHAP if artifacts are missing.
  3. Starts the dashboard at http://localhost:8000

Run:
  pip install -r requirements.txt
  python launch.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ckd_engine.config import ARTIFACTS_DIR, COHORT_DATA_PATH, RAW_DATA_PATH
from ckd_engine.stacking import DeepStackingEnsemble

# Ensure pickled stacking model resolves regardless of entrypoint
sys.modules["__main__"].DeepStackingEnsemble = DeepStackingEnsemble

MODEL_FILE = ARTIFACTS_DIR / "stacking_ensemble.joblib"


def main():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing seed UCI dataset at {RAW_DATA_PATH}."
        )

    if not COHORT_DATA_PATH.exists():
        print("Generating 20,000-record calibrated CKD cohort...")
        from ckd_engine.generate_cohort import generate_calibrated_cohort
        generate_calibrated_cohort()

    if not MODEL_FILE.exists():
        print("Artifacts not found — training Deep Stacking Ensemble & computing SHAP...")
        from ckd_engine.train import train_pipeline
        train_pipeline()

    from api.server import create_app
    app = create_app()
    print("\n" + "=" * 62)
    print("  KidneyIQ — Chronic Kidney Disease Prediction System")
    print("  Dataset: 20,000 records (calibrated from UCI CKD ID: 336)")
    print("  Open in browser: http://localhost:8000")
    print("=" * 62 + "\n")
    app.run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":
    main()
