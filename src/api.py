"""FastAPI inference service for CI/CD Build Failure Prediction."""

import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.config import INPUT_FEATURES, MODELS_DIR


class CommitPayload(BaseModel):
    """Commit-time metadata payload matching the CW2 model input schema."""

    gh_team_size: int = Field(..., ge=1, description="Number of contributors in the project team")
    gh_num_commits_in_push: int = Field(..., ge=1, description="Commits included in this push")
    git_diff_src_churn: int = Field(..., ge=0, description="Source code lines added/deleted")
    git_diff_test_churn: int = Field(..., ge=0, description="Test code lines added/deleted")
    gh_diff_files_added: int = Field(..., ge=0)
    gh_diff_files_deleted: int = Field(..., ge=0)
    gh_diff_files_modified: int = Field(..., ge=0)
    gh_diff_tests_added: int = Field(..., ge=0)
    gh_sloc: int = Field(..., ge=0, description="Source lines of code")
    gh_test_lines_per_kloc: float = Field(..., ge=0.0, description="Test density per KLOC")
    build_hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    project_fail_rate_last5: float = Field(..., ge=0.0, le=1.0, description="Failure rate of last 5 builds")

    gh_is_pr: Literal[0, 1]
    gh_by_core_team_member: Literal[0, 1]
    is_weekend: Literal[0, 1]
    is_night_build: Literal[0, 1]
    prev_build_failed: Literal[0, 1]
    test_churn_missing: Literal[0, 1]

    branch_type: str = Field(..., min_length=1)
    gh_lang: str = Field(..., min_length=1)


class BatchPredictRequest(BaseModel):
    """Batch commit prediction request."""

    commits: List[CommitPayload] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Single commit prediction response."""

    build_failed_probability: float
    predicted_failure: int
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    decision_threshold: float
    model_name: str
    inference_ms: float


class ModelService:
    """Loads the champion scikit-learn pipeline once and serves predictions."""

    def __init__(self, model_path: Path, metadata_path: Path):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline = None
        self.metadata: Dict[str, Any] = {}
        self.threshold: float = 0.50
        self.champion_name: str = "unknown"
        self.recent_predictions: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Champion model not found at {self.model_path}")
        self.pipeline = joblib.load(self.model_path)
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.threshold = float(self.metadata.get("decision_threshold", 0.50))
        self.champion_name = str(self.metadata.get("champion_name", "champion_model"))

    def _risk_level(self, prob: float) -> Literal["LOW", "MEDIUM", "HIGH"]:
        if prob >= self.threshold:
            return "HIGH"
        if prob >= 0.35:
            return "MEDIUM"
        return "LOW"

    def predict_batch(self, payloads: List[CommitPayload]) -> List[PredictionResponse]:
        if self.pipeline is None:
            raise RuntimeError("Model pipeline is not loaded.")

        t0 = time.perf_counter()
        rows = [p.model_dump() for p in payloads]
        df = pd.DataFrame(rows, columns=INPUT_FEATURES)
        probs = self.pipeline.predict_proba(df)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(elapsed_ms / len(payloads), 3)

        now_utc = datetime.now(timezone.utc).isoformat()
        responses: List[PredictionResponse] = []
        for payload, prob_val in zip(payloads, probs):
            prob = round(float(prob_val), 4)
            pred = int(prob >= self.threshold)
            risk = self._risk_level(prob)
            resp = PredictionResponse(
                build_failed_probability=prob,
                predicted_failure=pred,
                risk_level=risk,
                decision_threshold=self.threshold,
                model_name=self.champion_name,
                inference_ms=per_item_ms,
            )
            responses.append(resp)
            self.recent_predictions.appendleft(
                {
                    "timestamp_utc": now_utc,
                    "build_failed_probability": prob,
                    "predicted_failure": pred,
                    "risk_level": risk,
                    "gh_lang": payload.gh_lang,
                    "branch_type": payload.branch_type,
                    "inference_ms": per_item_ms,
                }
            )
        return responses

    def predict_one(self, payload: CommitPayload) -> PredictionResponse:
        return self.predict_batch([payload])[0]


def _default_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(MODELS_DIR / "champion_model.joblib")))


def _default_metadata_path() -> Path:
    return Path(os.getenv("METADATA_PATH", str(MODELS_DIR / "champion_metadata.json")))


service = ModelService(_default_model_path(), _default_metadata_path())

app = FastAPI(
    title="CI/CD Build Failure Predictor API",
    description="COM774 CW2 real-time commit-time build failure prediction service.",
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Minimal status landing page with link to interactive Swagger docs."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>CI/CD Build Failure Predictor</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 720px; margin: 40px auto; line-height: 1.6;">
  <h1>CI/CD Build Failure Predictor API</h1>
  <p><strong>Champion Model:</strong> <code>{service.champion_name}</code> (threshold: <code>{service.threshold:.2f}</code>)</p>
  <p><strong>Recent Predictions Logged:</strong> {len(service.recent_predictions)}</p>
  <ul>
    <li><a href="/docs">Interactive API Docs (/docs)</a></li>
    <li><a href="/health">Health Check (/health)</a></li>
    <li><a href="/model-info">Model Metadata (/model-info)</a></li>
    <li><a href="/recent-predictions">Recent Predictions (/recent-predictions)</a></li>
  </ul>
</body>
</html>"""


@app.get("/health")
def health() -> Dict[str, Any]:
    """Readiness and liveness probe endpoint."""
    return {
        "status": "ok",
        "model_loaded": service.pipeline is not None,
        "champion_name": service.champion_name,
        "decision_threshold": service.threshold,
    }


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    """Return champion model governance metadata."""
    if not service.metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return service.metadata


@app.get("/recent-predictions")
def recent_predictions() -> Dict[str, Any]:
    """Return the most recent predictions served by this instance."""
    items = list(service.recent_predictions)
    return {"count": len(items), "predictions": items}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CommitPayload) -> PredictionResponse:
    """Predict build failure probability and risk level for a single commit."""
    return service.predict_one(payload)


@app.post("/predict/batch")
def predict_batch(request: BatchPredictRequest) -> Dict[str, Any]:
    """Predict build failure probabilities for a batch of commits."""
    preds = service.predict_batch(request.commits)
    return {"count": len(preds), "predictions": [p.model_dump() for p in preds]}
