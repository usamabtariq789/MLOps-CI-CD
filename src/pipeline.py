"""Leak-free scikit-learn feature engineering and model pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    SEED,
)


class CommitFeatureTransformer(BaseEstimator, TransformerMixin):
    """Engineer commit-time features with outlier capping learned only on training data."""

    def __init__(self, cap_quantile: float = 0.99):
        self.cap_quantile = cap_quantile

    def fit(self, X: pd.DataFrame, y=None):
        """Learn the source churn upper cap from training data only."""
        src_churn = pd.to_numeric(X["git_diff_src_churn"], errors="coerce").fillna(0.0)
        self.src_churn_cap_ = float(np.quantile(src_churn, self.cap_quantile))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier cap, ratio, and log transforms deterministically."""
        if not hasattr(self, "src_churn_cap_"):
            raise RuntimeError("CommitFeatureTransformer must be fitted before transform().")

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


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for numeric scaling, binary passthrough, and OHE."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_model_pipeline(model_type: str, **model_params) -> Pipeline:
    """Build an end-to-end scikit-learn Pipeline for the requested classifier type."""
    if model_type == "logreg":
        defaults = {"max_iter": 1000, "random_state": SEED}
        defaults.update(model_params)
        clf = LogisticRegression(**defaults)
    elif model_type == "rf":
        defaults = {
            "n_estimators": 200,
            "max_depth": 10,
            "class_weight": "balanced",
            "random_state": SEED,
            "n_jobs": -1,
        }
        defaults.update(model_params)
        clf = RandomForestClassifier(**defaults)
    elif model_type == "hgb":
        defaults = {
            "max_iter": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "class_weight": "balanced",
            "random_state": SEED,
        }
        defaults.update(model_params)
        clf = HistGradientBoostingClassifier(**defaults)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Expected 'logreg', 'rf', or 'hgb'.")

    return Pipeline(
        steps=[
            ("features", CommitFeatureTransformer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ]
    )
