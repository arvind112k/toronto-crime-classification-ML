"""Data loading, cleaning, and schema validation for Toronto Major Crime Indicators."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.toronto_crime.config import (
    CATEGORICAL_FEATURES,
    DROP_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw Toronto Major Crime Indicators CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw crime dataset following and hardening notebook preprocessing steps."""
    cleaned = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()

    # Drop rows with missing coordinates (~1.5% in full dataset)
    cleaned = cleaned.dropna(subset=["LONG_WGS84", "LAT_WGS84"])

    if "REPORT_DATE" in cleaned.columns:
        cleaned["REPORT_DATE"] = pd.to_datetime(cleaned["REPORT_DATE"], errors="coerce")

    for col in ["REPORT_MONTH", "REPORT_DOW", *CATEGORICAL_FEATURES]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    return cleaned


def validate_training_dataframe(df: pd.DataFrame) -> None:
    """Validate that required columns exist and contain valid numeric ranges."""
    required = [*RAW_FEATURE_COLUMNS, TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty after cleaning.")

    if df[required].isna().any().any():
        na_counts = df[required].isna().sum()
        non_zero = na_counts[na_counts > 0].to_dict()
        raise ValueError(f"Dataset contains unexpected missing values: {non_zero}")

    if not df["REPORT_HOUR"].between(0, 23).all():
        raise ValueError("REPORT_HOUR values must be between 0 and 23.")

    if not df["REPORT_DAY"].between(1, 31).all():
        raise ValueError("REPORT_DAY values must be between 1 and 31.")


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate and split cleaned DataFrame into raw features X and target y."""
    validate_training_dataframe(df)
    return df[RAW_FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()
