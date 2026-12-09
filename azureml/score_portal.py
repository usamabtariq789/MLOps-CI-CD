"""Self-contained single-file Azure ML scoring script for Portal UI deployment."""

import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

INPUT_FEATURES = [
    "gh_team_size",
    "gh_num_commits_in_push",
    "git_diff_src_churn",
    "git_diff_test_churn",
    "gh_diff_files_added",
    "gh_diff_files_deleted",
    "gh_diff_files_modified",
    "gh_diff_tests_added",
    "gh_sloc",
    "gh_test_lines_per_kloc",
    "build_hour",
    "project_fail_rate_last5",
    "gh_is_pr",
    "gh_by_core_team_member",
    "is_weekend",
    "is_night_build",
    "prev_build_failed",
    "test_churn_missing",
    "branch_type",
    "gh_lang",
]

BINARY_FEATURES = [
    "gh_is_pr",
    "gh_by_core_team_member",
    "is_weekend",
    "is_night_build",
    "prev_build_failed",
    "test_churn_missing",
]

CATEGORICAL_FEATURES = ["branch_type", "gh_lang"]


class CommitFeatureTransformer(BaseEstimator, TransformerMixin):
    """Engineer commit-time features with outlier capping learned only on training data."""

    def __init__(self, cap_quantile: float = 0.99):
        self.cap_quantile = cap_quantile

    def fit(self, X: pd.DataFrame, y=None):
        src_churn = pd.to_numeric(X["git_diff_src_churn"], errors="coerce").fillna(0.0)
        self.src_churn_cap_ = float(np.quantile(src_churn, self.cap_quantile))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        capped_src = np.clip(
            pd.to_numeric(df["git_diff_src_churn"], errors="coerce").fillna(0.0),
            0.0,
            self.src_churn_cap_,
        )
        test_churn = np.maximum(
            pd.to_numeric(df["git_diff_test_churn"], errors="coerce").fillna(0.0),
            0.0,
        )
        total_churn = capped_src + test_churn
        files_touched = (
            np.maximum(pd.to_numeric(df["gh_diff_files_added"], errors="coerce").fillna(0.0), 0.0)
            + np.maximum(pd.to_numeric(df["gh_diff_files_deleted"], errors="coerce").fillna(0.0), 0.0)
            + np.maximum(pd.to_numeric(df["gh_diff_files_modified"], errors="coerce").fillna(0.0), 0.0)
        )
        sloc = np.maximum(pd.to_numeric(df["gh_sloc"], errors="coerce").fillna(0.0), 0.0)

        out = pd.DataFrame(index=df.index)
        out["gh_team_size"] = pd.to_numeric(df["gh_team_size"], errors="coerce").astype(float)
        out["gh_num_commits_in_push"] = pd.to_numeric(df["gh_num_commits_in_push"], errors="coerce").astype(float)
        out["log_total_churn"] = np.log1p(np.maximum(total_churn, 0.0))
        out["test_churn_ratio"] = test_churn / (total_churn + 1.0)
        out["log_files_touched"] = np.log1p(np.maximum(files_touched, 0.0))
        out["gh_diff_tests_added"] = pd.to_numeric(df["gh_diff_tests_added"], errors="coerce").astype(float)
        out["log_sloc"] = np.log1p(sloc)
        out["gh_test_lines_per_kloc"] = pd.to_numeric(df["gh_test_lines_per_kloc"], errors="coerce").astype(float)
        out["build_hour"] = pd.to_numeric(df["build_hour"], errors="coerce").astype(float)
        out["project_fail_rate_last5"] = pd.to_numeric(df["project_fail_rate_last5"], errors="coerce").astype(float)

        for col in BINARY_FEATURES:
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        for col in CATEGORICAL_FEATURES:
            out[col] = df[col].astype(str).str.strip().str.lower()
        return out


def _register_pickle_shim() -> None:
    """Allow joblib.load to resolve src.pipeline.CommitFeatureTransformer without src/ folder."""
    if "src.pipeline" not in sys.modules:
        src_mod = sys.modules.setdefault("src", types.ModuleType("src"))
        pipe_mod = types.ModuleType("src.pipeline")
        pipe_mod.CommitFeatureTransformer = CommitFeatureTransformer
        src_mod.pipeline = pipe_mod
        sys.modules["src.pipeline"] = pipe_mod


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
    _register_pickle_shim()

    model_dir = Path(os.getenv("AZUREML_MODEL_DIR", "models"))
    model_file = model_dir / "champion_model.joblib"
    if not model_file.exists():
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
