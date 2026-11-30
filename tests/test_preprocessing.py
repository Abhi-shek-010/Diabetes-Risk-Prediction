"""Unit tests for src.preprocessing (zero leakage, cleaning, and robustness)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_CLASSES, TARGET_COL
from src.preprocessing import build_preprocessor, clean_raw_data, create_stratified_split


def _make_sample_df(n_rows: int = 30) -> pd.DataFrame:
    """Create a balanced synthetic dataset matching the discovered schema."""
    classes = [TARGET_CLASSES[i % len(TARGET_CLASSES)] for i in range(n_rows)]
    return pd.DataFrame(
        {
            "patient_id": list(range(1, n_rows + 1)),
            "age": [30 + (i % 40) for i in range(n_rows)],
            "gender": ["Male" if i % 2 == 0 else "Female" for i in range(n_rows)],
            "city": ["Mumbai" if i % 3 == 0 else "Delhi" for i in range(n_rows)],
            "bmi": [20.0 + (i % 15) for i in range(n_rows)],
            "family_history_diabetes": ["Yes" if i % 2 == 0 else "No" for i in range(n_rows)],
            "physical_activity_level": ["Moderate" if i % 2 == 0 else "Active" for i in range(n_rows)],
            "diet_type": ["Vegetarian" for _ in range(n_rows)],
            "smoking_status": ["Never" for _ in range(n_rows)],
            "alcohol_consumption": ["Never" for _ in range(n_rows)],
            "hours_sleep_per_night": [7.0 + (i % 3) * 0.5 for i in range(n_rows)],
            "stress_level": [1 + (i % 10) for i in range(n_rows)],
            "fasting_blood_sugar": [100.0 + i * 2.0 for i in range(n_rows)],
            "hba1c_level": [5.5 + (i % 5) * 0.4 for i in range(n_rows)],
            "blood_pressure_systolic": [120.0 + (i % 20) for i in range(n_rows)],
            "blood_pressure_diastolic": [80.0 + (i % 10) for i in range(n_rows)],
            "waist_circumference_cm": [85.0 + (i % 20) for i in range(n_rows)],
            "income_bracket": ["Middle" for _ in range(n_rows)],
            TARGET_COL: classes,
        }
    )


def test_clean_raw_data_drops_id_duplicates_and_zeros() -> None:
    """clean_raw_data drops patient_id, removes duplicates, and maps impossible 0s to NaN."""
    df = _make_sample_df(10)
    # Duplicate row 0 (same features, different patient_id -> after dropping patient_id it's a duplicate)
    dup = df.iloc[[0]].copy()
    dup["patient_id"] = 999
    df = pd.concat([df, dup], ignore_index=True)
    df.loc[1, "bmi"] = 0.0
    df.loc[2, "fasting_blood_sugar"] = 0.0

    cleaned = clean_raw_data(df)
    assert "patient_id" not in cleaned.columns
    assert len(cleaned) == 10
    assert np.isnan(cleaned.loc[1, "bmi"])
    assert np.isnan(cleaned.loc[2, "fasting_blood_sugar"])


def test_create_stratified_split_no_overlap_and_stratified(tmp_path: Path) -> None:
    """Stratified split preserves class ratios, has zero overlap, and writes CSVs."""
    df = clean_raw_data(_make_sample_df(60))
    # Use unique ages so we can check row identity
    df["age"] = np.arange(100, 160, dtype=np.float64)

    train_df, test_df = create_stratified_split(
        df, target_col=TARGET_COL, test_size=0.20, random_state=42, output_dir=tmp_path
    )

    assert len(train_df) == 48
    assert len(test_df) == 12
    assert set(train_df["age"]).isdisjoint(set(test_df["age"]))
    assert (tmp_path / "train.csv").exists()
    assert (tmp_path / "test.csv").exists()

    train_dist = train_df[TARGET_COL].value_counts(normalize=True)
    test_dist = test_df[TARGET_COL].value_counts(normalize=True)
    for cls in TARGET_CLASSES:
        assert abs(train_dist[cls] - test_dist[cls]) < 0.05


def test_preprocessor_zero_data_leakage() -> None:
    """Fitting preprocessor on train_df must not read statistics from test_df."""
    df = clean_raw_data(_make_sample_df(20))
    train_df = df.iloc[:15].copy()
    test_df = df.iloc[15:].copy()

    # Inject extreme values into test_df that would shift median/mean/std if leaked
    test_df["bmi"] = 9999.0
    test_df["fasting_blood_sugar"] = 9999.0

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    prep_train_only = build_preprocessor()
    prep_train_only.fit(train_df[feature_cols])

    num_pipe = prep_train_only.named_transformers_["num"]
    imputer_medians = num_pipe.named_steps["imputer"].statistics_
    scaler_means = num_pipe.named_steps["scaler"].mean_

    bmi_idx = NUMERIC_FEATURES.index("bmi")
    fbs_idx = NUMERIC_FEATURES.index("fasting_blood_sugar")
    assert np.isclose(imputer_medians[bmi_idx], train_df["bmi"].median())
    assert np.isclose(scaler_means[fbs_idx], train_df["fasting_blood_sugar"].mean())


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    """Preprocessor handles NaN in all columns and unseen categorical values cleanly."""
    df = clean_raw_data(_make_sample_df(20))
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_df = df.iloc[:15][feature_cols].copy()
    test_df = df.iloc[15:][feature_cols].copy()

    test_df.loc[test_df.index[0], "bmi"] = np.nan
    test_df.loc[test_df.index[1], "alcohol_consumption"] = np.nan
    test_df.loc[test_df.index[2], "city"] = "UnseenTestCity"
    test_df.loc[test_df.index[3], "diet_type"] = "Keto"

    prep = build_preprocessor()
    prep.fit(train_df)
    transformed = prep.transform(test_df)

    assert transformed.shape[0] == len(test_df)
    assert not np.isnan(transformed).any()
