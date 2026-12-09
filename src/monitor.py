"""Data drift and model performance monitoring comparing reference vs. incoming July batch."""

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import DATA_PATH, MODELS_DIR, REPORTS_DIR
from src.data_loader import chronological_split, load_clean_data, split_features_target
from src.evaluate import compute_metrics

INCOMING_PATH = DATA_PATH.parent.parent / "incoming" / "ci_builds_july_drifted.csv"

MONITORED_FEATURES = [
    "git_diff_src_churn",
    "git_diff_test_churn",
    "gh_diff_files_modified",
    "gh_team_size",
    "gh_test_lines_per_kloc",
    "project_fail_rate_last5",
    "gh_is_pr",
    "prev_build_failed",
]


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from reference data."""
    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_arr, quantiles))
    if len(edges) < 3:
        # Fallback for binary / low-cardinality features
        unique_vals = np.unique(np.concatenate([ref_arr, cur_arr]))
        ref_counts = np.array([(ref_arr == v).sum() for v in unique_vals], dtype=float)
        cur_counts = np.array([(cur_arr == v).sum() for v in unique_vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_arr, bins=edges)
        cur_counts, _ = np.histogram(cur_arr, bins=edges)

    eps = 1e-6
    ref_pct = np.maximum(ref_counts / max(len(ref_arr), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur_arr), 1), eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _plot_drift_distributions(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    top_features: List[str],
    out_path: Path,
) -> None:
    """Plot side-by-side distribution shifts for top drifted numeric features."""
    n = min(4, len(top_features))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, top_features[:n]):
        r_vals = np.log1p(np.maximum(ref_df[col].to_numpy(dtype=float), 0.0)) if "churn" in col or "files" in col else ref_df[col].to_numpy(dtype=float)
        c_vals = np.log1p(np.maximum(cur_df[col].to_numpy(dtype=float), 0.0)) if "churn" in col or "files" in col else cur_df[col].to_numpy(dtype=float)
        ax.hist(r_vals, bins=25, density=True, alpha=0.55, label="Jan-Jun Ref", color="#5B8FF9")
        ax.hist(c_vals, bins=25, density=True, alpha=0.55, label="July Incoming", color="#F4664A")
        prefix = "log1p(" + col + ")" if ("churn" in col or "files" in col) else col
        ax.set_title(prefix, fontsize=10)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Feature Distribution Drift: Reference (Jan-Jun) vs. Incoming (July)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_html_report(report: Dict[str, Any], chart_path: Path, out_html: Path) -> None:
    """Write a self-contained HTML drift report with embedded chart."""
    b64_img = base64.b64encode(chart_path.read_bytes()).decode("ascii")
    status_color = "#c0392b" if report["drift_detected"] else "#27ae60"
    status_label = "DRIFT DETECTED — RETRAINING RECOMMENDED" if report["drift_detected"] else "NO SIGNIFICANT DRIFT"

    feat_rows = "\n".join(
        f"<tr><td><code>{f['feature']}</code></td>"
        f"<td>{f['ref_mean']:.2f}</td><td>{f['cur_mean']:.2f}</td>"
        f"<td><strong>{f['psi']:.4f}</strong></td>"
        f"<td>{f['ks_stat']:.4f}</td><td>{f['ks_p_value']:.2e}</td>"
        f"<td>{'HIGH' if f['psi'] >= 0.20 else ('MODERATE' if f['psi'] >= 0.10 else 'LOW')}</td></tr>"
        for f in report["feature_drift"]
    )

    base_m = report["baseline_test_metrics"]
    cur_m = report["incoming_batch_metrics"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>COM774 CW2 — Data &amp; Model Drift Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 32px auto; color: #222; line-height: 1.5; }}
    .banner {{ padding: 14px 18px; border-radius: 8px; color: #fff; background: {status_color}; font-weight: 700; margin-bottom: 20px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 16px 0 28px; font-size: 14px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: left; }}
    th {{ background: #f5f7fa; }}
    img {{ max-width: 100%; border: 1px solid #eee; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>CI/CD Build Failure Predictor — Drift Monitoring Report</h1>
  <p><strong>Generated (UTC):</strong> <code>{report['generated_at_utc']}</code> | <strong>Reference Rows:</strong> {report['reference_rows']} | <strong>Incoming July Rows:</strong> {report['incoming_rows']}</p>
  <div class="banner">{status_label}</div>
  <p><strong>Reasons:</strong> {'; '.join(report['drift_reasons']) if report['drift_reasons'] else 'None'}</p>

  <h2>1. Model Performance Comparison</h2>
  <table>
    <tr><th>Metric</th><th>Jan–Jun Baseline Test</th><th>July Incoming Batch</th><th>Delta</th></tr>
    <tr><td>ROC-AUC</td><td>{base_m['roc_auc']:.4f}</td><td>{cur_m['roc_auc']:.4f}</td><td>{cur_m['roc_auc'] - base_m['roc_auc']:+.4f}</td></tr>
    <tr><td>PR-AUC</td><td>{base_m['pr_auc']:.4f}</td><td>{cur_m['pr_auc']:.4f}</td><td>{cur_m['pr_auc'] - base_m['pr_auc']:+.4f}</td></tr>
    <tr><td>F1 Score</td><td>{base_m['f1']:.4f}</td><td>{cur_m['f1']:.4f}</td><td>{cur_m['f1'] - base_m['f1']:+.4f}</td></tr>
    <tr><td>Recall</td><td>{base_m['recall']:.4f}</td><td>{cur_m['recall']:.4f}</td><td>{cur_m['recall'] - base_m['recall']:+.4f}</td></tr>
    <tr><td>Failure Base Rate</td><td>{report['ref_failure_rate']:.1%}</td><td>{report['incoming_failure_rate']:.1%}</td><td>{report['incoming_failure_rate'] - report['ref_failure_rate']:+.1%}</td></tr>
  </table>

  <h2>2. Feature Drift Diagnostics (PSI &amp; Kolmogorov-Smirnov)</h2>
  <table>
    <tr><th>Feature</th><th>Ref Mean</th><th>July Mean</th><th>PSI</th><th>KS Stat</th><th>KS p-value</th><th>Severity</th></tr>
    {feat_rows}
  </table>

  <h2>3. Distribution Shift Visualization</h2>
  <img src="data:image/png;base64,{b64_img}" alt="Feature Drift Distributions" />
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def run_monitoring(
    reference_path: Path = DATA_PATH,
    incoming_path: Path = INCOMING_PATH,
) -> Dict[str, Any]:
    """Run statistical feature drift + model performance monitoring on incoming batch."""
    if not incoming_path.exists():
        raise FileNotFoundError(
            f"Incoming batch not found at {incoming_path}. Run `python -m src.simulate_july_batch` first."
        )

    ref_full = load_clean_data(reference_path)
    train_ref, _, _ = chronological_split(ref_full)
    cur_df = load_clean_data(incoming_path)

    champion = joblib.load(MODELS_DIR / "champion_model.joblib")
    metadata = json.loads((MODELS_DIR / "champion_metadata.json").read_text(encoding="utf-8"))
    eval_summary = json.loads((REPORTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))

    threshold = float(metadata["decision_threshold"])
    baseline_test = eval_summary["iteration_2"]["test_metrics"]

    X_cur, y_cur = split_features_target(cur_df)
    cur_probs = champion.predict_proba(X_cur)[:, 1]
    cur_metrics = compute_metrics(y_cur, cur_probs, threshold=threshold)

    feature_drift: List[Dict[str, Any]] = []
    for col in MONITORED_FEATURES:
        r_vals = train_ref[col].to_numpy(dtype=float)
        c_vals = cur_df[col].to_numpy(dtype=float)
        psi = compute_psi(r_vals, c_vals)
        ks_stat, ks_p = ks_2samp(r_vals, c_vals)
        feature_drift.append(
            {
                "feature": col,
                "ref_mean": float(np.mean(r_vals)),
                "cur_mean": float(np.mean(c_vals)),
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": float(ks_p),
            }
        )

    feature_drift.sort(key=lambda d: d["psi"], reverse=True)
    major_psi = [d["feature"] for d in feature_drift if d["psi"] >= 0.20]
    moderate_ks = [d["feature"] for d in feature_drift if d["psi"] >= 0.10 and d["ks_p_value"] < 0.01]
    f1_drop = baseline_test["f1"] - cur_metrics["f1"]

    reasons: List[str] = []
    if major_psi:
        reasons.append(f"Major PSI (>=0.20) on features: {', '.join(major_psi)}")
    if len(moderate_ks) >= 2:
        reasons.append(f"Moderate PSI+KS shift on >=2 features: {', '.join(moderate_ks)}")
    if f1_drop > 0.05:
        reasons.append(f"F1 dropped by {f1_drop:.4f} (> 0.05)")

    drift_detected = len(reasons) > 0

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = REPORTS_DIR / "drift_distributions.png"
    top_numeric = [d["feature"] for d in feature_drift if d["feature"] not in ("gh_is_pr", "prev_build_failed")]
    _plot_drift_distributions(train_ref, cur_df, top_numeric, chart_path)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(train_ref)),
        "incoming_rows": int(len(cur_df)),
        "ref_failure_rate": float(train_ref["build_failed"].mean()),
        "incoming_failure_rate": float(cur_df["build_failed"].mean()),
        "drift_detected": drift_detected,
        "drift_reasons": reasons,
        "baseline_test_metrics": baseline_test,
        "incoming_batch_metrics": cur_metrics,
        "feature_drift": feature_drift,
    }

    (REPORTS_DIR / "drift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_html_report(report, chart_path, REPORTS_DIR / "drift_report.html")

    print("\n=== Drift Monitoring Report ===")
    print(f"Drift Detected: {drift_detected}")
    print("Reasons:", "; ".join(reasons) if reasons else "None")
    print(f"Top drifted features: {[(d['feature'], d['psi']) for d in feature_drift[:4]]}")
    print(f"Incoming July failure rate: {report['incoming_failure_rate']:.1%} (ref: {report['ref_failure_rate']:.1%})")
    print(f"Saved HTML report -> {REPORTS_DIR / 'drift_report.html'}")
    return report


if __name__ == "__main__":
    run_monitoring()
