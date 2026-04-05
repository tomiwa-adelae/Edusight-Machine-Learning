"""
Inference engine for EduSight prediction system.

Loads saved models from disk and runs batch predictions.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from .features import LABEL_INVERSE, derive_risk, encode_batch

MODELS_DIR = Path(__file__).parent.parent.parent / "saved_models"


def _load(algorithm: str):
    """Load a saved model + its scaler.  Raises FileNotFoundError if not trained."""
    model_path  = MODELS_DIR / f"{algorithm}_model.pkl"
    scaler_path = MODELS_DIR / f"{algorithm}_scaler.pkl"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Model '{algorithm}' not found. "
            "Call POST /train to train all models first."
        )

    return joblib.load(model_path), joblib.load(scaler_path)


def get_saved_metrics() -> Optional[Dict[str, Any]]:
    """Return metrics.json content, or None if not trained yet."""
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def predict_batch(
    students: List[Dict[str, Any]],
    algorithm: str,
) -> List[Dict[str, Any]]:
    """
    Run inference on a list of student feature dicts.

    Each dict must contain at least 'student_id', 'current_cgpa',
    'cgpa_trend', 'avg_attendance_rate', and 'level'.  All
    questionnaire fields are optional — missing values fall back to
    neutral medians so the model still produces a result.

    Returns a list of prediction dicts (one per student).
    """
    model, scaler = _load(algorithm)

    # Global feature importance for this algorithm (same for all predictions
    # in this run — per-prediction SHAP would require the shap library)
    saved_metrics = get_saved_metrics()
    feature_imp: Dict[str, float] = (
        saved_metrics.get(algorithm, {}).get("feature_importance", {})
        if saved_metrics else {}
    )

    # Build feature matrix and run prediction
    X = encode_batch(students)
    X_scaled = scaler.transform(X)

    y_pred  = model.predict(X_scaled)
    y_proba = model.predict_proba(X_scaled)   # shape (N, 3)

    results = []
    for i, student in enumerate(students):
        pred_class  = LABEL_INVERSE[int(y_pred[i])]
        probability = float(np.max(y_proba[i]))
        risk_level  = derive_risk(pred_class, probability)

        results.append({
            "student_id":            student.get("student_id"),
            "predicted_class":       pred_class,
            "risk_level":            risk_level,
            "probability":           round(probability, 4),
            "feature_contributions": feature_imp,
        })

    return results
