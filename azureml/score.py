"""Azure ML Managed Online Endpoint scoring script for CI/CD Build Failure Predictor."""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

# Ensure repo root (containing src/) is importable when unpickling CommitFeatureTransformer
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR.parent))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.config import INPUT_FEATURES  # noqa: E402

model = None
threshold = 0.60
model_name = "logreg_balanced"


def _risk_level(prob: float, thresh: float) -> str:
    if prob >= thresh:
        return "HIGH"
    if prob >= 0.35:
        return "MEDIUM"
    return "LOW"


def init() -> None:
    """Called once by Azure ML inference server on container startup."""
    global model, threshold, model_name
    model_dir = Path(os.getenv("AZUREML_MODEL_DIR", "models"))
    model_file = model_dir / "champion_model.joblib"
    if not model_file.exists():
        # Support Azure ML wrapping registered folder inside a nested directory
        matches = list(model_dir.rglob("champion_model.joblib"))
        if not matches:
            raise FileNotFoundError(f"champion_model.joblib not found under {model_dir}")
        model_file = matches[0]

    model = joblib.load(model_file)
    meta_file = model_file.parent / "champion_metadata.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        threshold = float(meta.get("decision_threshold", 0.60))
        model_name = str(meta.get("champion_name", "logreg_balanced"))


def run(raw_data: str) -> Dict[str, Any]:
    """Score single commit JSON or {'commits': [...]} batch payload."""
    t0 = time.perf_counter()
    payload = json.loads(raw_data) if isinstance(raw_data, str) else raw_data

    if isinstance(payload, dict) and "commits" in payload:
        rows: List[Dict[str, Any]] = payload["commits"]
        is_batch = True
    elif isinstance(payload, list):
        rows = payload
        is_batch = True
    else:
        rows = [payload]
        is_batch = False

    df = pd.DataFrame(rows, columns=INPUT_FEATURES)
    probs = model.predict_proba(df)[:, 1]
    elapsed_ms = round(((time.perf_counter() - t0) * 1000.0) / max(len(rows), 1), 3)

    results = []
    for p in probs:
        prob = round(float(p), 4)
        results.append(
            {
                "build_failed_probability": prob,
                "predicted_failure": int(prob >= threshold),
                "risk_level": _risk_level(prob, threshold),
                "decision_threshold": threshold,
                "model_name": model_name,
                "inference_ms": elapsed_ms,
            }
        )

    return {"count": len(results), "predictions": results} if is_batch else results[0]
