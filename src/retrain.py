"""Iteration 3 automated retraining triggered when drift is detected."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from src.config import (
    DATA_PATH,
    MLFLOW_DB_PATH,
    MODELS_DIR,
    REGRESSION_THRESHOLDS,
    REPORTS_DIR,
    SEED,
    TIMESTAMP_COL,
)
from src.data_loader import load_clean_data, split_features_target
from src.evaluate import check_regression_gate, compute_metrics, tune_threshold
from src.monitor import INCOMING_PATH
from src.pipeline import build_model_pipeline

V3_DATA_PATH = DATA_PATH.parent / "ci_builds_v3_combined.csv"


def run_retraining(force: bool = False, promote: bool = False) -> Dict[str, Any]:
    """Combine Jan-Jun + July drifted builds and train Iteration 3 if drift is flagged."""
    drift_path = REPORTS_DIR / "drift_report.json"
    if not force:
        if not drift_path.exists():
            raise FileNotFoundError("drift_report.json not found. Run `python -m src.monitor` first.")
        drift = json.loads(drift_path.read_text(encoding="utf-8"))
        if not drift.get("drift_detected", False):
            print("No drift detected; skipping Iteration 3 retraining.")
            return {"status": "skipped", "reason": "no_drift_detected"}

    ref_df = load_clean_data(DATA_PATH)
    july_df = load_clean_data(INCOMING_PATH)

    combined = pd.concat([ref_df, july_df], ignore_index=True)
    combined = combined.sort_values([TIMESTAMP_COL, "tr_build_id"], kind="mergesort").reset_index(drop=True)
    combined.to_csv(V3_DATA_PATH, index=False)

    # Chronological split: Jan-Jun + first 50% of July -> train; next 20% July -> val; last 30% July -> holdout test
    n_july = len(july_df)
    july_train_end = int(n_july * 0.50)
    july_val_end = int(n_july * 0.70)

    july_sorted = july_df.sort_values([TIMESTAMP_COL, "tr_build_id"], kind="mergesort").reset_index(drop=True)
    train_df = pd.concat([ref_df, july_sorted.iloc[:july_train_end]], ignore_index=True)
    val_df = july_sorted.iloc[july_train_end:july_val_end].copy().reset_index(drop=True)
    test_df = july_sorted.iloc[july_val_end:].copy().reset_index(drop=True)

    X_train, y_train = split_features_target(train_df)
    X_val, y_val = split_features_target(val_df)
    X_test, y_test = split_features_target(test_df)

    # Evaluate previous Iteration 2 champion on the July holdout set
    old_champion = joblib.load(MODELS_DIR / "champion_model.joblib")
    old_meta = json.loads((MODELS_DIR / "champion_metadata.json").read_text(encoding="utf-8"))
    old_thresh = float(old_meta["decision_threshold"])
    old_probs = old_champion.predict_proba(X_test)[:, 1]
    old_july_metrics = compute_metrics(y_test, old_probs, threshold=old_thresh)

    # Train Iteration 3 retrained model
    pipe3 = build_model_pipeline("logreg", class_weight="balanced", C=1.0)
    pipe3.fit(X_train, y_train)
    val_prob3 = pipe3.predict_proba(X_val)[:, 1]
    new_thresh, _ = tune_threshold(y_val, val_prob3)
    test_prob3 = pipe3.predict_proba(X_test)[:, 1]
    new_july_metrics = compute_metrics(y_test, test_prob3, threshold=new_thresh)

    gate_passed, gate_reasons = check_regression_gate(
        new_july_metrics, old_july_metrics, REGRESSION_THRESHOLDS
    )

    default_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ci_cd_build_failure_prediction")

    with mlflow.start_run(run_name="iteration_3_retrained_after_drift") as run3:
        mlflow.log_params(
            {
                "iteration": 3,
                "trigger": "drift_detected" if not force else "manual_force",
                "model_type": "logreg",
                "class_weight": "balanced",
                "decision_threshold": new_thresh,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "july_holdout_rows": len(test_df),
                "seed": SEED,
            }
        )
        for k, v in new_july_metrics.items():
            mlflow.log_metric(f"july_test_{k}", v)
        mlflow.log_metric("old_champion_july_f1", old_july_metrics["f1"])
        mlflow.log_metric("regression_gate_passed", 1.0 if gate_passed else 0.0)
        mlflow.sklearn.log_model(
            pipe3,
            name="model",
            skops_trusted_types=["src.pipeline.CommitFeatureTransformer"],
        )
        run3_id = run3.info.run_id

    v3_model_path = MODELS_DIR / "retrained_v3_model.joblib"
    joblib.dump(pipe3, v3_model_path)

    if promote and gate_passed:
        joblib.dump(pipe3, MODELS_DIR / "champion_model.joblib")

    summary = {
        "status": "completed",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run3_id,
        "v3_dataset_path": str(V3_DATA_PATH.relative_to(Path(__file__).resolve().parent.parent)),
        "v3_total_rows": int(len(combined)),
        "decision_threshold": new_thresh,
        "old_champion_july_holdout": old_july_metrics,
        "iteration_3_july_holdout": new_july_metrics,
        "regression_gate_passed": gate_passed,
        "regression_gate_reasons": gate_reasons,
        "promoted_to_champion": bool(promote and gate_passed),
    }
    (REPORTS_DIR / "retraining_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Iteration 3 Retraining Summary (July Holdout) ===")
    print(f"Old Champion @ {old_thresh:.2f}: ROC-AUC={old_july_metrics['roc_auc']:.4f} | PR-AUC={old_july_metrics['pr_auc']:.4f} | F1={old_july_metrics['f1']:.4f}")
    print(f"Iteration 3  @ {new_thresh:.2f}: ROC-AUC={new_july_metrics['roc_auc']:.4f} | PR-AUC={new_july_metrics['pr_auc']:.4f} | F1={new_july_metrics['f1']:.4f}")
    print(f"Regression Gate: {'PASSED' if gate_passed else 'FAILED'}")
    print(f"Saved retrained model -> {v3_model_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Iteration 3 drift-triggered retraining.")
    parser.add_argument("--force", action="store_true", help="Retrain even if drift_report.json is absent or false.")
    parser.add_argument("--promote", action="store_true", help="Overwrite champion_model.joblib if gate passes.")
    args = parser.parse_args()
    run_retraining(force=args.force, promote=args.promote)
