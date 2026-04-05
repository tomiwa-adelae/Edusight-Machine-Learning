"""EduSight ML Service — FastAPI application.

Endpoints
---------
GET  /health            — liveness + trained-model status
POST /train             — load dataset, train all 5 algorithms, save models
POST /predict           — run inference on a student batch
GET  /models/metrics    — return saved evaluation metrics (for admin Model page)
"""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .schemas import PredictRequest, PredictResponse, TrainResponse
from .ml.predictor import get_saved_metrics, predict_batch

app = FastAPI(
    title="EduSight ML Service",
    description="Academic performance prediction service — EduSight v1.0",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.NESTJS_URL, "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    metrics = get_saved_metrics()
    return {
        "status": "ok",
        "models_trained": metrics is not None,
        "algorithms": list(metrics.keys()) if metrics else [],
    }


# ── Train ──────────────────────────────────────────────────────────────────────

@app.post("/train", response_model=TrainResponse)
def train_models():
    """
    Load the synthetic training dataset and train all 5 algorithms.
    Must be called at least once before /predict will work.

    Prerequisite: run  python data/generate.py  first.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from .ml.features import FEATURE_NAMES, LABEL_MAP
    from .ml.trainer import train_all

    data_path = Path(__file__).parent.parent / "data" / "synthetic_students.csv"
    if not data_path.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                "Training data not found. "
                "Run:  python data/generate.py  then retry."
            ),
        )

    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES].values.astype(float)
    y = df["label"].map(LABEL_MAP).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print(
        f"\nDataset: {len(df)} students  |  "
        f"Train: {len(X_train)}  Test: {len(X_test)}\nTraining...\n"
    )
    t0 = time.time()
    metrics = train_all(X_train, y_train, X_test, y_test)
    duration = round(time.time() - t0, 2)

    # Strip feature_importance from the HTTP response (keep it internal)
    clean = {
        algo: {k: v for k, v in m.items() if k != "feature_importance"}
        for algo, m in metrics.items()
    }

    return TrainResponse(
        message="All 5 models trained and saved successfully.",
        duration_seconds=duration,
        metrics=clean,
    )


# ── Predict ────────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Run inference on a batch of students with the specified algorithm.

    NestJS calls this endpoint, then saves the returned predictions
    to the Prediction and ModelMetric tables.
    """
    if not request.students:
        raise HTTPException(status_code=400, detail="No students provided.")

    supported = {"RANDOM_FOREST", "XGBOOST", "LOGISTIC_REGRESSION", "DECISION_TREE", "SVM"}
    if request.algorithm not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown algorithm '{request.algorithm}'. Supported: {sorted(supported)}",
        )

    try:
        predictions = predict_batch(
            [s.model_dump() for s in request.students],
            request.algorithm,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    saved = get_saved_metrics() or {}
    model_metrics = {
        k: v
        for k, v in saved.get(request.algorithm, {}).items()
        if k != "feature_importance"
    }

    flagged = sum(1 for p in predictions if p["risk_level"] != "LOW")

    return PredictResponse(
        run_id=request.run_id,
        algorithm=request.algorithm,
        total_students=len(predictions),
        flagged_students=flagged,
        predictions=predictions,
        model_metrics=model_metrics,
    )


# ── Model metrics ──────────────────────────────────────────────────────────────

@app.get("/models/metrics")
def model_metrics():
    """
    Return saved evaluation metrics for all trained models.
    Used by the admin 'Model Comparison' page.
    """
    saved = get_saved_metrics()
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="No trained models found. Call POST /train first.",
        )
    return {
        algo: {k: v for k, v in m.items() if k != "feature_importance"}
        for algo, m in saved.items()
    }
