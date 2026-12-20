"""
Deep Stacking Multi-Paradigm Ensemble for Binary CKD Classification.

Topology:
  Level-0 (6 Base Learners):
    1. XGBoost Classifier
    2. Multi-Layer Perceptron Neural Network (64-32)
    3. Random Forest Classifier (100 trees, max_depth=8)
    4. Extra Trees Classifier (100 trees, max_depth=10)
    5. HistGradientBoosting Classifier
    6. Calibrated RBF Support Vector Classifier (Platt scaling, cv=2)

  Level-1 (Meta-Learner):
    MLP Neural Meta-Classifier (48-24) trained on 3-Fold Stratified OOF
    base probabilities (6) + consensus uncertainty stats (mean, std, max, min)
    + cross-model disagreement diffs (xgb-mlp, rf-et, xgb-hgb)
    + direct residual raw scaled feature skip connection.
"""
import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_MODEL_KEYS = ["xgb", "mlp", "rf", "et", "hgb", "svc"]
BASE_MODEL_LABELS = {
    "xgb": "XGBoost",
    "mlp": "MLP Neural Net",
    "rf": "Random Forest",
    "et": "Extra Trees",
    "hgb": "HistGradientBoost",
    "svc": "Calibrated RBF SVM",
}


class DeepStackingEnsemble(BaseEstimator, ClassifierMixin):
    """Two-level hierarchical stacking ensemble with residual feature fusion."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.base_models = {}
        self.meta_learner = None
        self.feature_importances_ = None
        self.classes_ = np.array([0, 1])
        self.is_fitted_ = False

    def _init_base_models(self):
        return {
            "xgb": xgb.XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.2, reg_lambda=1.0,
                random_state=self.random_state, eval_metric="logloss", verbosity=0, n_jobs=-1,
            ),
            "mlp": MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                alpha=0.002, batch_size=64, learning_rate="adaptive", max_iter=150,
                early_stopping=True, n_iter_no_change=8, random_state=self.random_state,
            ),
            "rf": RandomForestClassifier(
                n_estimators=100, max_depth=8, min_samples_split=4, min_samples_leaf=2,
                max_features="sqrt", random_state=self.random_state, n_jobs=-1,
            ),
            "et": ExtraTreesClassifier(
                n_estimators=100, max_depth=10, min_samples_split=4, min_samples_leaf=2,
                max_features="sqrt", random_state=self.random_state, n_jobs=-1,
            ),
            "hgb": HistGradientBoostingClassifier(
                max_iter=100, max_depth=5, learning_rate=0.05, l2_regularization=1.0,
                random_state=self.random_state,
            ),
            "svc": CalibratedClassifierCV(
                estimator=SVC(C=1.0, kernel="rbf", gamma="scale", random_state=self.random_state),
                cv=2,
            ),
        }

    @staticmethod
    def _build_meta_features(base_probs, X_scaled):
        P = np.column_stack(base_probs)
        mean_p = np.mean(P, axis=1, keepdims=True)
        std_p = np.std(P, axis=1, keepdims=True)
        max_p = np.max(P, axis=1, keepdims=True)
        min_p = np.min(P, axis=1, keepdims=True)
        diff1 = P[:, 0:1] - P[:, 1:2]  # xgb - mlp
        diff2 = P[:, 2:3] - P[:, 3:4]  # rf - et
        diff3 = P[:, 0:1] - P[:, 4:5]  # xgb - hgb
        return np.hstack([P, mean_p, std_p, max_p, min_p, diff1, diff2, diff3, X_scaled])

    def fit(self, X, y, compute_importances=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        X_scaled = self.scaler.fit_transform(X)

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        oof_preds = {name: np.zeros(len(X)) for name in BASE_MODEL_KEYS}

        for tr_idx, va_idx in skf.split(X, y):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va = X[va_idx]
            X_tr_s = self.scaler.transform(X_tr)
            X_va_s = self.scaler.transform(X_va)

            fold_models = self._init_base_models()
            for name, clf in fold_models.items():
                if name in ("mlp", "svc"):
                    clf.fit(X_tr_s, y_tr)
                    oof_preds[name][va_idx] = clf.predict_proba(X_va_s)[:, 1]
                else:
                    clf.fit(X_tr, y_tr)
                    oof_preds[name][va_idx] = clf.predict_proba(X_va)[:, 1]

        meta_X = self._build_meta_features([oof_preds[n] for n in BASE_MODEL_KEYS], X_scaled)
        self.meta_learner = MLPClassifier(
            hidden_layer_sizes=(48, 24), activation="relu", solver="adam",
            alpha=0.005, max_iter=200, early_stopping=True, random_state=self.random_state,
        )
        self.meta_learner.fit(meta_X, y)

        self.base_models = self._init_base_models()
        for name, clf in self.base_models.items():
            if name in ("mlp", "svc"):
                clf.fit(X_scaled, y)
            else:
                clf.fit(X, y)

        self.is_fitted_ = True
        if compute_importances:
            self._compute_feature_importances(X.shape[1])
        return self

    def _compute_feature_importances(self, n_features: int):
        tree_imps = []
        for name in ("xgb", "rf", "et"):
            clf = self.base_models.get(name)
            if clf is not None and hasattr(clf, "feature_importances_"):
                fi = clf.feature_importances_
                tree_imps.append(fi / (fi.sum() + 1e-9))
        if tree_imps:
            avg = np.mean(tree_imps, axis=0)
            self.feature_importances_ = (avg / (avg.sum() + 1e-9)).round(5)
        else:
            self.feature_importances_ = np.full(n_features, 1.0 / n_features)

    def predict_base_breakdown(self, X) -> dict:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        probs = {}
        raw = []
        for name in BASE_MODEL_KEYS:
            clf = self.base_models[name]
            p = float(clf.predict_proba(X_scaled if name in ("mlp", "svc") else X)[0, 1])
            probs[BASE_MODEL_LABELS[name]] = round(p, 4)
            raw.append(p)
        return {
            "base_probabilities": probs,
            "mean": round(float(np.mean(raw)), 4),
            "std": round(float(np.std(raw)), 4),
            "min": round(float(np.min(raw)), 4),
            "max": round(float(np.max(raw)), 4),
        }

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        base_probs = [
            self.base_models[name].predict_proba(X_scaled if name in ("mlp", "svc") else X)[:, 1]
            for name in BASE_MODEL_KEYS
        ]
        meta_X = self._build_meta_features(base_probs, X_scaled)
        return self.meta_learner.predict_proba(meta_X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def predict_proba_pos(self, X):
        return self.predict_proba(X)[:, 1]
