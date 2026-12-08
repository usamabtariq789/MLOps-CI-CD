"""Evaluation metrics, threshold tuning, slicing, regression gating, and plots."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import REGRESSION_THRESHOLDS


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Compute binary classification metrics at the specified decision threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "threshold": float(threshold),
    }


def tune_threshold(y_true, y_prob) -> Tuple[float, float]:
    """Scan thresholds in [0.20, 0.80] on validation probabilities to maximize F1."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.arange(0.20, 0.805, 0.01):
        y_pred = (y_prob_arr >= thresh).astype(int)
        score = float(f1_score(y_true_arr, y_pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(round(thresh, 2))
    return best_thresh, best_f1


def compute_slice_metrics(
    df_slice: pd.DataFrame,
    y_true,
    y_prob,
    threshold: float,
    slice_col: str,
) -> Dict[str, Dict[str, float]]:
    """Compute F1, recall, precision, and support per category for governance audits."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    results: Dict[str, Dict[str, float]] = {}
    values = df_slice[slice_col].astype(str).str.strip().str.lower()
    for val in sorted(values.unique()):
        mask = (values == val).to_numpy()
        yt = y_true_arr[mask]
        yp = y_pred[mask]
        results[val] = {
            "support": int(mask.sum()),
            "positive_rate": float(yt.mean()) if len(yt) else 0.0,
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
        }
    return results


def check_regression_gate(
    challenger_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float],
    thresholds: Dict[str, float] = REGRESSION_THRESHOLDS,
) -> Tuple[bool, List[str]]:
    """Verify challenger exceeds minimum quality bars and does not regress vs. baseline."""
    reasons: List[str] = []

    if challenger_metrics["roc_auc"] < thresholds["min_roc_auc"]:
        reasons.append(
            f"roc_auc {challenger_metrics['roc_auc']:.4f} < min {thresholds['min_roc_auc']:.4f}"
        )
    if challenger_metrics["pr_auc"] < thresholds["min_pr_auc"]:
        reasons.append(
            f"pr_auc {challenger_metrics['pr_auc']:.4f} < min {thresholds['min_pr_auc']:.4f}"
        )
    if challenger_metrics["f1"] < thresholds["min_f1"]:
        reasons.append(
            f"f1 {challenger_metrics['f1']:.4f} < min {thresholds['min_f1']:.4f}"
        )

    if challenger_metrics["f1"] < baseline_metrics["f1"]:
        reasons.append(
            f"f1 regressed vs baseline ({challenger_metrics['f1']:.4f} < {baseline_metrics['f1']:.4f})"
        )
    if challenger_metrics["pr_auc"] < baseline_metrics["pr_auc"] - 0.01:
        reasons.append(
            f"pr_auc regressed vs baseline ({challenger_metrics['pr_auc']:.4f} < {baseline_metrics['pr_auc']:.4f} - 0.01)"
        )

    return len(reasons) == 0, reasons


def plot_iteration_comparison(
    iter1_metrics: Dict[str, float],
    iter2_metrics: Dict[str, float],
    out_path: Path,
) -> None:
    """Save grouped bar chart comparing Iteration 1 vs Iteration 2 test metrics."""
    metric_keys = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    labels = ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]
    v1 = [iter1_metrics[k] for k in metric_keys]
    v2 = [iter2_metrics[k] for k in metric_keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width / 2, v1, width, label="Iteration 1 (Baseline LogReg)", color="#5B8FF9")
    b2 = ax.bar(x + width / 2, v2, width, label="Iteration 2 (Champion Tuned)", color="#5AD8A6")

    ax.set_ylabel("Score")
    ax.set_title("Test Set Performance: Iteration 1 vs. Iteration 2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    y_true,
    prob_iter1,
    prob_iter2,
    ap_iter1: float,
    ap_iter2: float,
    out_path: Path,
) -> None:
    """Save Precision-Recall curves comparing Iteration 1 and Iteration 2."""
    p1, r1, _ = precision_recall_curve(y_true, prob_iter1)
    p2, r2, _ = precision_recall_curve(y_true, prob_iter2)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(r1, p1, label=f"Iteration 1 Baseline (PR-AUC = {ap_iter1:.3f})", linewidth=2)
    ax.plot(r2, p2, label=f"Iteration 2 Champion (PR-AUC = {ap_iter2:.3f})", linewidth=2)
    baseline_rate = float(np.mean(y_true))
    ax.axhline(baseline_rate, linestyle="--", color="gray", label=f"Random Baseline ({baseline_rate:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Held-Out Test Set)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.35)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true,
    y_prob,
    threshold: float,
    out_path: Path,
) -> None:
    """Save test-set confusion matrix heatmap for the champion model."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    classes = ["Passed (0)", "Failed (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual",
        xlabel="Predicted",
        title=f"Champion Confusion Matrix (threshold={threshold:.2f})",
    )

    thresh_color = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh_color else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
