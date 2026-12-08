"""Configuration constants for CW2 CI/CD Build Failure Prediction MLOps pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ci_builds_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

SEED = 774
TARGET_COL = "build_failed"
TIMESTAMP_COL = "gh_build_started_at"

# Columns only known after a build finishes (must never be used as commit-time features)
LEAKAGE_COLS = [
    "tr_duration",
    "tr_log_num_tests_run",
    "tr_log_num_tests_failed",
    "tr_status",
]

RAW_NUMERIC_FEATURES = [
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
]

BINARY_FEATURES = [
    "gh_is_pr",
    "gh_by_core_team_member",
    "is_weekend",
    "is_night_build",
    "prev_build_failed",
    "test_churn_missing",
]

CATEGORICAL_FEATURES = [
    "branch_type",
    "gh_lang",
]

INPUT_FEATURES = RAW_NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_NUMERIC_FEATURES = [
    "gh_team_size",
    "gh_num_commits_in_push",
    "log_total_churn",
    "test_churn_ratio",
    "log_files_touched",
    "gh_diff_tests_added",
    "log_sloc",
    "gh_test_lines_per_kloc",
    "build_hour",
    "project_fail_rate_last5",
]

REGRESSION_THRESHOLDS = {
    "min_roc_auc": 0.70,
    "min_pr_auc": 0.45,
    "min_f1": 0.45,
}
