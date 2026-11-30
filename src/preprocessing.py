"""Deterministic data cleaning, stratified splitting, and sklearn preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DROP_COLS,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ZERO_AS_MISSING_COLS,
)


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, stateless row-level cleaning before train/test splitting.

    - Drops non-predictive ID / leakage columns (DROP_COLS).
    - Removes exact duplicate rows.
    - Converts configured biologically impossible zero values (ZERO_AS_MISSING_COLS) to np.nan.
    - Ensures numeric feature columns have float64 dtype.
    """
    cleaned = df.copy()

    cols_to_drop = [col for col in DROP_COLS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for col in ZERO_AS_MISSING_COLS:
        if col in cleaned.columns:
            cleaned.loc[cleaned[col] == 0, col] = np.nan

    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(np.float64)

    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("").astype(str)

    return cleaned


def create_stratified_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    output_dir: Path | None = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified train/test split and optionally persist to CSV."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(out_path / "train.csv", index=False)
        test_df.to_csv(out_path / "test.csv", index=False)

    return train_df, test_df


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build an ONNX-compatible scikit-learn ColumnTransformer.

    Numeric pipeline: SimpleImputer(strategy="median") -> StandardScaler()
    Categorical pipeline: SimpleImputer(strategy="most_frequent") -> OneHotEncoder(handle_unknown="ignore")
    """
    num_cols = list(NUMERIC_FEATURES if numeric_features is None else numeric_features)
    cat_cols = list(CATEGORICAL_FEATURES if categorical_features is None else categorical_features)

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, num_cols))

    if cat_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(missing_values="", strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
