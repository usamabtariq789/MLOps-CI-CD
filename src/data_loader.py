"""Data loading and chronological splitting utilities."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import (
    DATA_PATH,
    INPUT_FEATURES,
    LEAKAGE_COLS,
    TARGET_COL,
    TIMESTAMP_COL,
)


def load_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned CI builds dataset sorted chronologically."""
    df = pd.read_csv(path)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    sort_cols = [TIMESTAMP_COL, "tr_build_id"] if "tr_build_id" in df.columns else [TIMESTAMP_COL]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return df


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by chronological order to prevent temporal leakage."""
    if train_frac <= 0 or val_frac <= 0 or (train_frac + val_frac) >= 1.0:
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate schema, guard against post-build leakage, and return (X, y)."""
    leaked = set(INPUT_FEATURES).intersection(LEAKAGE_COLS)
    if leaked:
        raise AssertionError(f"Leakage columns detected in INPUT_FEATURES: {sorted(leaked)}")

    missing = [col for col in INPUT_FEATURES + [TARGET_COL] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    X = df[INPUT_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y
