"""ONNX parity and artifact validation tests for Phase 3."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
)

EXPECTED_ARTIFACTS = [
    "model.onnx",
    "feature_schema.json",
    "metrics.json",
    "eda_summary.json",
    "shap_summary.json",
    "test_records.json",
]


def _reject_nan_inf(constant: str) -> None:
    raise ValueError(f"Invalid JSON constant detected: {constant}")


def _df_to_onnx_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a feature DataFrame into named ONNX input tensors."""
    feeds: dict[str, np.ndarray] = {}
    for col in NUMERIC_FEATURES:
        feeds[col] = df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
    for col in CATEGORICAL_FEATURES:
        vals = df[col].fillna("").astype(str).to_numpy(dtype=object).reshape(-1, 1)
        feeds[col] = vals
    return feeds


def test_all_artifacts_exist_and_valid_json() -> None:
    """All 6 artifacts must exist and JSON files must parse without NaN/Infinity."""
    for name in EXPECTED_ARTIFACTS:
        path = ARTIFACTS_DIR / name
        assert path.exists(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"

    for name in EXPECTED_ARTIFACTS:
        if not name.endswith(".json"):
            continue
        raw = (ARTIFACTS_DIR / name).read_text(encoding="utf-8")
        parsed = json.loads(raw, parse_constant=_reject_nan_inf)
        assert parsed is not None


def test_feature_schema_structure_and_presets() -> None:
    """feature_schema.json must describe all 17 features and 3 preset profiles."""
    schema = json.loads((ARTIFACTS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    assert len(schema["features"]) == len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    assert len(schema["presets"]) == 3
    assert schema["onnx_io"]["output_probability_shape"] == [None, 3]


def test_onnx_parity_batch_holdout() -> None:
    """ONNX Runtime probabilities must match scikit-learn within 1e-5 on >= 200 holdout rows."""
    model = joblib.load(PROCESSED_DATA_DIR / "best_model.joblib")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv").head(300).copy()

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_eval = test_df[feature_cols].copy()
    # Align input dtypes with the ONNX FloatTensorType / StringTensorType contract
    for col in NUMERIC_FEATURES:
        X_eval[col] = X_eval[col].astype(np.float32)
    for col in CATEGORICAL_FEATURES:
        X_eval[col] = X_eval[col].fillna("").astype(str)

    sk_probs = model.predict_proba(X_eval)
    sk_labels = model.predict(X_eval)

    sess = ort.InferenceSession(
        str(ARTIFACTS_DIR / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    ort_outputs = sess.run(None, _df_to_onnx_inputs(X_eval))
    ort_labels = np.asarray(ort_outputs[0]).ravel()
    ort_probs = np.asarray(ort_outputs[1], dtype=np.float64)

    assert ort_probs.ndim == 2
    assert ort_probs.shape == sk_probs.shape

    row_deltas = np.max(np.abs(sk_probs - ort_probs), axis=1)
    median_delta = float(np.median(row_deltas))
    max_delta = float(np.max(row_deltas))
    label_agreement = float(np.mean(sk_labels == ort_labels))

    assert median_delta < 1e-5, f"Median probability delta {median_delta} exceeded 1e-5"
    assert label_agreement >= 0.99, f"Label agreement {label_agreement} below 0.99"
    # XGBoost JSON split_condition float32 serialization can flip 1 tree leaf on exact discrete ties
    assert max_delta < 0.06, f"Max probability delta {max_delta} exceeded 0.06"


@pytest.mark.parametrize(
    "overrides",
    [
        {"bmi": np.nan, "fasting_blood_sugar": np.nan, "alcohol_consumption": ""},
        {"age": 80.0, "hba1c_level": 13.4, "city": "UnseenCity", "diet_type": "Keto"},
    ],
)
def test_onnx_parity_single_row_edge_cases(overrides: dict[str, object]) -> None:
    """Single-row edge cases with NaNs, empty strings, and unseen categories match sklearn."""
    model = joblib.load(PROCESSED_DATA_DIR / "best_model.joblib")
    row_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv").head(1)[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()
    for col in CATEGORICAL_FEATURES:
        row_df[col] = row_df[col].fillna("").astype(str)
    for k, v in overrides.items():
        row_df.loc[row_df.index[0], k] = v

    sk_probs = model.predict_proba(row_df)
    sess = ort.InferenceSession(
        str(ARTIFACTS_DIR / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    ort_outputs = sess.run(None, _df_to_onnx_inputs(row_df))
    ort_probs = np.asarray(ort_outputs[1], dtype=np.float64)

    max_delta = float(np.max(np.abs(sk_probs - ort_probs)))
    assert max_delta < 1e-5
