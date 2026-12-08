"""Train Iteration 1 & Iteration 2 models, log to MLflow, run regression gate, and save artifacts."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn

from src.config import (
    DATA_PATH,
    INPUT_FEATURES,
    MLFLOW_DB_PATH,
    MLRUNS_DIR,
    MODELS_DIR,
    REGRESSION_THRESHOLDS,
    REPORTS_DIR,
    SEED,
    TIMESTAMP_COL,
)
from src.data_loader import chronological_split, load_clean_data, split_features_target
from src.evaluate import (
    check_regression_gate,
    compute_metrics,
    compute_slice_metrics,
    plot_confusion_matrix,
    plot_iteration_comparison,
    plot_pr_curves,
    tune_threshold,
)
from src.pipeline import build_model_pipeline


def _log_slice_metrics(prefix: str, slices: Dict[str, Dict[str, float]]) -> None:
    """Log slice-level metrics to MLflow with safe metric names."""
    for name, vals in slices.items():
        safe_name = name.replace(" ", "_")
        mlflow.log_metric(f"{prefix}_{safe_name}_f1", vals["f1"])
        mlflow.log_metric(f"{prefix}_{safe_name}_recall", vals["recall"])


def _write_model_card(
    out_path: Path,
    metadata: Dict[str, Any],
    iter1_metrics: Dict[str, float],
    iter2_metrics: Dict[str, float],
    lang_slices: Dict[str, Dict[str, float]],
    branch_slices: Dict[str, Dict[str, float]],
) -> None:
    """Generate a governance Model Card summarizing lineage, performance, slices, and limits."""
    lang_rows = "\n".join(
        f"| `{k}` | {v['support']} | {v['positive_rate']:.1%} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} |"
        for k, v in lang_slices.items()
    )
    branch_rows = "\n".join(
        f"| `{k}` | {v['support']} | {v['positive_rate']:.1%} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} |"
        for k, v in branch_slices.items()
    )

    content = f"""# Model Card — CI/CD Build Failure Predictor (`{metadata['champion_name']}`)

## 1. Model Overview
- **Task:** Binary classification (`build_failed`: `0 = passed`, `1 = failed/errored`) at commit time.
- **Module / Context:** COM774 Intelligence Engineering & Infrastructure (CW2).
- **Selected Champion:** `{metadata['champion_name']}` (`model_type={metadata['model_type']}`, threshold=`{metadata['decision_threshold']:.2f}`).
- **Trained At (UTC):** `{metadata['trained_at_utc']}`
- **MLflow Run ID:** `{metadata['mlflow_run_id']}`

## 2. Dataset & Chronological Split Lineage
- **Source Dataset:** `{metadata['data_path']}` ({metadata['total_rows']} clean rows, seed `{SEED}`).
- **Train Split:** {metadata['splits']['train_rows']} rows ({metadata['splits']['train_start']} -> {metadata['splits']['train_end']})
- **Validation Split:** {metadata['splits']['val_rows']} rows ({metadata['splits']['val_start']} -> {metadata['splits']['val_end']})
- **Test Split (Held-out):** {metadata['splits']['test_rows']} rows ({metadata['splits']['test_start']} -> {metadata['splits']['test_end']})
- **Leakage Guard:** Outlier capping (`99th` percentile of `git_diff_src_churn`) and `StandardScaler` are fitted strictly inside the scikit-learn pipeline on the training split. Post-build attributes (`tr_duration`, `tr_log_num_tests_run`, `tr_log_num_tests_failed`, `tr_status`) are excluded.

## 3. Iteration Comparison (Held-Out Test Set)
| Metric | Iteration 1 (Baseline LogReg @ 0.50) | Iteration 2 ({metadata['champion_name']} @ {metadata['decision_threshold']:.2f}) |
| :--- | :---: | :---: |
| ROC-AUC | {iter1_metrics['roc_auc']:.4f} | {iter2_metrics['roc_auc']:.4f} |
| PR-AUC | {iter1_metrics['pr_auc']:.4f} | {iter2_metrics['pr_auc']:.4f} |
| F1 Score | {iter1_metrics['f1']:.4f} | {iter2_metrics['f1']:.4f} |
| Precision | {iter1_metrics['precision']:.4f} | {iter2_metrics['precision']:.4f} |
| Recall | {iter1_metrics['recall']:.4f} | {iter2_metrics['recall']:.4f} |
| Accuracy | {iter1_metrics['accuracy']:.4f} | {iter2_metrics['accuracy']:.4f} |

**Regression Gate Status:** `{'PASSED' if metadata['regression_gate_passed'] else 'FAILED'}`

## 4. Slice Performance Audits (Held-Out Test Set)
### By Language (`gh_lang`)
| Language | Support | Failure Rate | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
{lang_rows}

### By Branch Type (`branch_type`)
| Branch Type | Support | Failure Rate | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
{branch_rows}

## 5. Known Limitations & Responsible Use
- **Synthetic Origin:** Training data is modeled on the TravisTorrent schema with realistic injected failure drivers; real enterprise repositories may exhibit different base failure rates and require periodic retraining.
- **Advisory Only:** Predictions are intended as pre-merge risk warnings to prioritize CI tests, not as hard merge blockers.
- **Temporal Drift Sensitivity:** Shifts in team size, churn distribution, or test density degrade accuracy over time and require drift monitoring.
"""
    out_path.write_text(content, encoding="utf-8")


def run_training() -> Dict[str, Any]:
    """Execute Iteration 1 and Iteration 2 training, evaluation, MLflow logging, and gating."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

    default_tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", default_tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ci_cd_build_failure_prediction")

    df = load_clean_data(DATA_PATH)
    train_df, val_df, test_df = chronological_split(df, train_frac=0.70, val_frac=0.15)

    X_train, y_train = split_features_target(train_df)
    X_val, y_val = split_features_target(val_df)
    X_test, y_test = split_features_target(test_df)

    split_info = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_start": str(train_df[TIMESTAMP_COL].min()),
        "train_end": str(train_df[TIMESTAMP_COL].max()),
        "val_start": str(val_df[TIMESTAMP_COL].min()),
        "val_end": str(val_df[TIMESTAMP_COL].max()),
        "test_start": str(test_df[TIMESTAMP_COL].min()),
        "test_end": str(test_df[TIMESTAMP_COL].max()),
    }

    # ------------------------------------------------------------------
    # Iteration 1: Baseline Logistic Regression (default threshold 0.50)
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name="iteration_1_baseline_logreg") as run1:
        mlflow.log_params({
            "iteration": 1,
            "model_type": "logreg",
            "class_weight": "none",
            "decision_threshold": 0.50,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "seed": SEED,
        })
        pipe1 = build_model_pipeline("logreg")
        pipe1.fit(X_train, y_train)

        val_prob1 = pipe1.predict_proba(X_val)[:, 1]
        test_prob1 = pipe1.predict_proba(X_test)[:, 1]

        val_metrics1 = compute_metrics(y_val, val_prob1, threshold=0.50)
        test_metrics1 = compute_metrics(y_test, test_prob1, threshold=0.50)

        for k, v in val_metrics1.items():
            mlflow.log_metric(f"val_{k}", v)
        for k, v in test_metrics1.items():
            mlflow.log_metric(f"test_{k}", v)

        lang_slices1 = compute_slice_metrics(test_df, y_test, test_prob1, 0.50, "gh_lang")
        _log_slice_metrics("slice_lang", lang_slices1)
        mlflow.sklearn.log_model(
            pipe1,
            name="model",
            skops_trusted_types=["src.pipeline.CommitFeatureTransformer"],
        )
        run1_id = run1.info.run_id

    # ------------------------------------------------------------------
    # Iteration 2: Balanced Candidates + Validation Threshold Tuning
    # ------------------------------------------------------------------
    candidates = [
        ("logreg_balanced", "logreg", {"class_weight": "balanced", "C": 1.0}),
        ("random_forest_balanced", "rf", {"n_estimators": 200, "max_depth": 10, "class_weight": "balanced"}),
        ("hist_gb_balanced", "hgb", {"max_iter": 200, "max_depth": 5, "learning_rate": 0.05, "class_weight": "balanced"}),
    ]

    candidate_results = []
    for cand_name, m_type, params in candidates:
        pipe = build_model_pipeline(m_type, **params)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pr_auc = compute_metrics(y_val, val_prob, threshold=0.50)["pr_auc"]
        best_thresh, best_val_f1 = tune_threshold(y_val, val_prob)
        candidate_results.append({
            "name": cand_name,
            "model_type": m_type,
            "params": params,
            "pipeline": pipe,
            "val_pr_auc": val_pr_auc,
            "best_threshold": best_thresh,
            "val_f1_tuned": best_val_f1,
        })

    # Select best candidate by validation PR-AUC (tie-break by tuned val F1)
    best_cand = max(candidate_results, key=lambda c: (c["val_pr_auc"], c["val_f1_tuned"]))
    champ_pipe = best_cand["pipeline"]
    champ_thresh = best_cand["best_threshold"]

    val_prob2 = champ_pipe.predict_proba(X_val)[:, 1]
    test_prob2 = champ_pipe.predict_proba(X_test)[:, 1]
    val_metrics2 = compute_metrics(y_val, val_prob2, threshold=champ_thresh)
    test_metrics2 = compute_metrics(y_test, test_prob2, threshold=champ_thresh)

    lang_slices2 = compute_slice_metrics(test_df, y_test, test_prob2, champ_thresh, "gh_lang")
    branch_slices2 = compute_slice_metrics(test_df, y_test, test_prob2, champ_thresh, "branch_type")

    gate_passed, gate_reasons = check_regression_gate(
        test_metrics2, test_metrics1, REGRESSION_THRESHOLDS
    )

    comp_plot = REPORTS_DIR / "iteration_comparison.png"
    pr_plot = REPORTS_DIR / "pr_curve.png"
    cm_plot = REPORTS_DIR / "confusion_matrix.png"
    plot_iteration_comparison(test_metrics1, test_metrics2, comp_plot)
    plot_pr_curves(
        y_test, test_prob1, test_prob2, test_metrics1["pr_auc"], test_metrics2["pr_auc"], pr_plot
    )
    plot_confusion_matrix(y_test, test_prob2, champ_thresh, cm_plot)

    with mlflow.start_run(run_name=f"iteration_2_{best_cand['name']}") as run2:
        mlflow.log_params({
            "iteration": 2,
            "candidate_name": best_cand["name"],
            "model_type": best_cand["model_type"],
            "decision_threshold": champ_thresh,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "seed": SEED,
            **{f"hp_{k}": v for k, v in best_cand["params"].items()},
        })
        for k, v in val_metrics2.items():
            mlflow.log_metric(f"val_{k}", v)
        for k, v in test_metrics2.items():
            mlflow.log_metric(f"test_{k}", v)
        mlflow.log_metric("regression_gate_passed", 1.0 if gate_passed else 0.0)

        _log_slice_metrics("slice_lang", lang_slices2)
        _log_slice_metrics("slice_branch", branch_slices2)

        mlflow.log_artifact(str(comp_plot), artifact_path="plots")
        mlflow.log_artifact(str(pr_plot), artifact_path="plots")
        mlflow.log_artifact(str(cm_plot), artifact_path="plots")
        mlflow.sklearn.log_model(
            champ_pipe,
            name="model",
            skops_trusted_types=["src.pipeline.CommitFeatureTransformer"],
        )
        run2_id = run2.info.run_id

    # Save local champion model & governance metadata
    model_path = MODELS_DIR / "champion_model.joblib"
    joblib.dump(champ_pipe, model_path)

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "champion_name": best_cand["name"],
        "model_type": best_cand["model_type"],
        "decision_threshold": champ_thresh,
        "input_features": INPUT_FEATURES,
        "data_path": str(DATA_PATH.relative_to(Path(__file__).resolve().parent.parent)),
        "total_rows": int(len(df)),
        "splits": split_info,
        "regression_gate_passed": gate_passed,
        "regression_gate_reasons": gate_reasons,
        "mlflow_tracking_uri": tracking_uri,
        "mlflow_run_id": run2_id,
        "iteration_1_run_id": run1_id,
        "trained_at_utc": trained_at,
    }
    (MODELS_DIR / "champion_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    summary = {
        "metadata": metadata,
        "iteration_1": {
            "name": "baseline_logreg",
            "val_metrics": val_metrics1,
            "test_metrics": test_metrics1,
        },
        "iteration_2": {
            "name": best_cand["name"],
            "candidates_val_summary": [
                {
                    "name": c["name"],
                    "val_pr_auc": round(c["val_pr_auc"], 4),
                    "best_threshold": c["best_threshold"],
                    "val_f1_tuned": round(c["val_f1_tuned"], 4),
                }
                for c in candidate_results
            ],
            "val_metrics": val_metrics2,
            "test_metrics": test_metrics2,
            "slice_metrics_lang": lang_slices2,
            "slice_metrics_branch": branch_slices2,
        },
        "regression_gate_passed": gate_passed,
        "regression_gate_reasons": gate_reasons,
    }
    (REPORTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    _write_model_card(
        MODELS_DIR / "model_card.md",
        metadata=metadata,
        iter1_metrics=test_metrics1,
        iter2_metrics=test_metrics2,
        lang_slices=lang_slices2,
        branch_slices=branch_slices2,
    )

    print("\n=== CW2 Training Summary (Held-Out Test Set) ===")
    print(f"Iteration 1 (Baseline LogReg @ 0.50): ROC-AUC={test_metrics1['roc_auc']:.4f} | PR-AUC={test_metrics1['pr_auc']:.4f} | F1={test_metrics1['f1']:.4f} | Recall={test_metrics1['recall']:.4f}")
    print(f"Iteration 2 ({best_cand['name']} @ {champ_thresh:.2f}): ROC-AUC={test_metrics2['roc_auc']:.4f} | PR-AUC={test_metrics2['pr_auc']:.4f} | F1={test_metrics2['f1']:.4f} | Recall={test_metrics2['recall']:.4f}")
    print(f"Regression Gate: {'PASSED' if gate_passed else 'FAILED'}")
    if gate_reasons:
        print("Gate Failure Reasons:", "; ".join(gate_reasons))
    print(f"Champion saved to: {model_path}")
    return summary


if __name__ == "__main__":
    run_training()
