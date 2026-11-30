"""Unit tests for src.data_validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
)
from src.data_validation import (
    DataValidationError,
    build_eda_summary,
    detect_anomalies,
    load_raw_data,
    run_validation,
    validate_schema,
)


def _make_valid_df(n_rows: int = 6) -> pd.DataFrame:
    """Build a small valid DataFrame matching the discovered schema."""
    classes = [TARGET_CLASSES[i % len(TARGET_CLASSES)] for i in range(n_rows)]
    return pd.DataFrame(
        {
            "patient_id": list(range(1, n_rows + 1)),
            "age": [35 + i for i in range(n_rows)],
            "gender": ["Male" if i % 2 == 0 else "Female" for i in range(n_rows)],
            "city": ["Mumbai" for _ in range(n_rows)],
            "bmi": [22.5 + i * 0.5 for i in range(n_rows)],
            "family_history_diabetes": ["Yes" if i % 2 == 0 else "No" for i in range(n_rows)],
            "physical_activity_level": ["Moderate" for _ in range(n_rows)],
            "diet_type": ["Vegetarian" for _ in range(n_rows)],
            "smoking_status": ["Never" for _ in range(n_rows)],
            "alcohol_consumption": ["Never" for _ in range(n_rows)],
            "hours_sleep_per_night": [7.0 for _ in range(n_rows)],
            "stress_level": [5 for _ in range(n_rows)],
            "fasting_blood_sugar": [110 + i * 10 for i in range(n_rows)],
            "hba1c_level": [5.5 + i * 0.3 for i in range(n_rows)],
            "blood_pressure_systolic": [120 + i * 2 for i in range(n_rows)],
            "blood_pressure_diastolic": [80 + i for i in range(n_rows)],
            "waist_circumference_cm": [90.0 + i for i in range(n_rows)],
            "income_bracket": ["Middle" for _ in range(n_rows)],
            TARGET_COL: classes,
        }
    )


def test_load_raw_data_missing_file(tmp_path: Path) -> None:
    """Missing file should raise DataValidationError."""
    with pytest.raises(DataValidationError, match="not found"):
        load_raw_data(tmp_path / "nonexistent.csv")


def test_load_raw_data_empty_csv(tmp_path: Path) -> None:
    """Empty CSV (header only) should raise DataValidationError."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("patient_id,age,diabetes_risk\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        load_raw_data(empty_csv)


def test_validate_schema_passes_valid_df() -> None:
    """Valid DataFrame should pass schema validation without raising."""
    df = _make_valid_df()
    validate_schema(df)


def test_validate_schema_missing_column() -> None:
    """Dropping a required column should raise DataValidationError."""
    df = _make_valid_df().drop(columns=["hba1c_level"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_schema(df)


def test_validate_schema_non_numeric_dtype() -> None:
    """String values in a numeric column should raise DataValidationError."""
    df = _make_valid_df()
    df["bmi"] = df["bmi"].astype(str)
    with pytest.raises(DataValidationError, match="non-numeric dtype"):
        validate_schema(df)


def test_validate_schema_invalid_target_class() -> None:
    """Unexpected target class label should raise DataValidationError."""
    df = _make_valid_df()
    df.loc[0, TARGET_COL] = "Critical"
    with pytest.raises(DataValidationError, match="unexpected classes"):
        validate_schema(df)


def test_validate_schema_missing_target() -> None:
    """Missing values in target column should raise DataValidationError."""
    df = _make_valid_df()
    df.loc[0, TARGET_COL] = None
    with pytest.raises(DataValidationError, match="missing values"):
        validate_schema(df)


def test_detect_anomalies_duplicates_zeros_and_bp() -> None:
    """Detect duplicate rows, zero-as-missing values, and diastolic >= systolic BP."""
    df = _make_valid_df(6)
    # Create an exact duplicate row and a non-ID duplicate row
    dup_exact = df.iloc[[0]].copy()
    dup_non_id = df.iloc[[1]].copy()
    dup_non_id["patient_id"] = 999
    df = pd.concat([df, dup_exact, dup_non_id], ignore_index=True)

    # Inject zero-as-missing in bmi and inverted blood pressure
    df.loc[2, "bmi"] = 0.0
    df.loc[3, "blood_pressure_diastolic"] = 140
    df.loc[3, "blood_pressure_systolic"] = 120

    anomalies = detect_anomalies(df)
    assert anomalies["exact_duplicate_rows"] == 1
    assert anomalies["duplicate_rows_excluding_id"] == 2
    assert anomalies["zero_as_missing_counts"]["bmi"] == 1
    assert anomalies["diastolic_ge_systolic_count"] == 1


def test_build_eda_summary_structure() -> None:
    """EDA summary should contain all expected keys and per-feature stats."""
    df = _make_valid_df(9)
    summary = build_eda_summary(df)

    assert summary["dataset"]["rows"] == 9
    assert summary["dataset"]["cols"] == 19
    assert summary["target"]["column"] == TARGET_COL
    assert set(summary["numeric_features"].keys()) == set(NUMERIC_FEATURES)
    assert set(summary["categorical_features"].keys()) == set(CATEGORICAL_FEATURES)

    bmi_hist = summary["numeric_features"]["bmi"]["histogram"]
    assert len(bmi_hist["bin_edges"]) == len(bmi_hist["total_counts"]) + 1
    assert set(bmi_hist["counts_by_class"].keys()) == set(TARGET_CLASSES)


def test_run_validation_on_real_dataset(tmp_path: Path) -> None:
    """End-to-end validation on data/raw/diabetes_risk.csv outputs valid JSON."""
    out_file = tmp_path / "eda_summary.json"
    summary = run_validation(data_path=RAW_DATA_PATH, output_path=out_file)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["dataset"]["rows"] == 15000
    assert loaded["dataset"]["cols"] == 19
    assert loaded["target"]["class_counts"] == {
        "Low": 9000,
        "Moderate": 3750,
        "High": 2250,
    }
    assert summary["anomalies"]["diastolic_ge_systolic_count"] == 2
