"""
Model training for EduSight prediction system.

Trains all 5 algorithms, evaluates them on a held-out test set,
saves each model + its StandardScaler, and writes a metrics.json
summary for the thesis comparison table.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .features import FEATURE_NAMES

MODELS_DIR = Path(__file__).parent.parent.parent / "saved_models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Algorithm definitions ──────────────────────────────────────────────────────

def _algorithms() -> Dict[str, Any]:
    """Return a fresh dict of untrained estimators."""
    return {
        "RANDOM_FOREST": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBOOST": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        ),
        "LOGISTIC_REGRESSION": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
        "DECISION_TREE": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
    }


# ── Metric computation ─────────────────────────────────────────────────────────

def _compute_metrics(
    model, scaler: StandardScaler, X_test: np.ndarray, y_test: np.ndarray
) -> Dict[str, Any]:
    X_s = scaler.transform(X_test)
    y_pred = model.predict(X_s)
    y_proba = model.predict_proba(X_s)

    return {
        "accuracy":      round(float(accuracy_score(y_test, y_pred)), 4),
        "precision":     round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall":        round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score":      round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "auc_roc":       round(float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")), 4),
        "cohen_kappa":   round(float(cohen_kappa_score(y_test, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def _feature_importance(model, algorithm: str) -> Dict[str, float]:
    """
    Return per-feature importance weights (sums to 1.0).
    Used for the 'Key Risk Factors' display on the admin detail page.
    """
    if algorithm in ("RANDOM_FOREST", "DECISION_TREE", "XGBOOST"):
        imp = model.feature_importances_
    elif algorithm == "LOGISTIC_REGRESSION":
        # Mean absolute coefficient across classes, normalised
        imp = np.mean(np.abs(model.coef_), axis=0)
        imp = imp / imp.sum() if imp.sum() > 0 else imp
    else:
        # SVM with RBF kernel has no direct feature importance
        imp = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    return {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, imp)}


# ── Main training entry point ─────────────────────────────────────────────────

def train_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Train all 5 algorithms on the provided train split.
    Evaluates on test split, saves each model + scaler, writes metrics.json.
    Returns the metrics dict.
    """
    all_metrics: Dict[str, Any] = {}

    for algo_name, model in _algorithms().items():
        print(f"  Training {algo_name}...", end="", flush=True)
        t0 = time.time()

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        model.fit(X_train_s, y_train)

        metrics = _compute_metrics(model, scaler, X_test, y_test)
        feature_imp = _feature_importance(model, algo_name)

        # Persist model and scaler
        joblib.dump(model,  MODELS_DIR / f"{algo_name}_model.pkl")
        joblib.dump(scaler, MODELS_DIR / f"{algo_name}_scaler.pkl")

        elapsed = time.time() - t0
        print(
            f"  Accuracy={metrics['accuracy']:.4f}  "
            f"F1={metrics['f1_score']:.4f}  "
            f"AUC={metrics['auc_roc']:.4f}  "
            f"({elapsed:.1f}s)"
        )

        all_metrics[algo_name] = {**metrics, "feature_importance": feature_imp}

    # Write combined metrics summary
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    return all_metrics
