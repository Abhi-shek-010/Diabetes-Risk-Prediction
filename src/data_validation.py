"""Data validation and EDA summary generation for the Diabetes Risk Prediction dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DROP_COLS,
    EDA_SUMMARY_PATH,
    NUMERIC_FEATURES,
    PHYSIOLOGICAL_BOUNDS,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
    TARGET_ORDINAL_MAP,
    ZERO_AS_MISSING_COLS,
)


class DataValidationError(ValueError):
    """Raised when critical schema or data integrity checks fail."""


def load_raw_data(data_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset after verifying it exists and is non-empty."""
    path = Path(data_path)
    if not path.exists():
        raise DataValidationError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DataValidationError(f"Dataset path is not a file: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise DataValidationError(f"Dataset is empty: {path}")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Verify required columns, numeric dtypes, and target class validity."""
    required_cols = set(DROP_COLS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(
                f"Numeric feature '{col}' has non-numeric dtype: {df[col].dtype}"
            )

    if df[TARGET_COL].isna().any():
        n_na = int(df[TARGET_COL].isna().sum())
        raise DataValidationError(f"Target column '{TARGET_COL}' contains {n_na} missing values.")

    observed_classes = set(df[TARGET_COL].astype(str).unique())
    unexpected_classes = sorted(observed_classes - set(TARGET_CLASSES))
    if unexpected_classes:
        raise DataValidationError(
            f"Target column '{TARGET_COL}' contains unexpected classes: {unexpected_classes}"
        )


def detect_anomalies(df: pd.DataFrame) -> dict[str, Any]:
    """Detect duplicates, missingness, zeros-as-missing, and physiological anomalies."""
    exact_duplicates = int(df.duplicated().sum())
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    non_id_duplicates = int(df.duplicated(subset=feature_cols).sum())

    zero_as_missing_counts: dict[str, int] = {}
    for col in ZERO_AS_MISSING_COLS:
        if col in df.columns:
            zero_as_missing_counts[col] = int((df[col] == 0).sum())

    negative_counts: dict[str, int] = {}
    out_of_bounds_counts: dict[str, int] = {}
    for col in NUMERIC_FEATURES:
        series = df[col].dropna()
        neg_count = int((series < 0).sum())
        if neg_count > 0:
            negative_counts[col] = neg_count

        if col in PHYSIOLOGICAL_BOUNDS:
            low, high = PHYSIOLOGICAL_BOUNDS[col]
            oob_count = int(((series < low) | (series > high)).sum())
            if oob_count > 0:
                out_of_bounds_counts[col] = oob_count

    diastolic_ge_systolic = 0
    if "blood_pressure_diastolic" in df.columns and "blood_pressure_systolic" in df.columns:
        valid_bp = df[["blood_pressure_diastolic", "blood_pressure_systolic"]].dropna()
        diastolic_ge_systolic = int(
            (valid_bp["blood_pressure_diastolic"] >= valid_bp["blood_pressure_systolic"]).sum()
        )

    missing_summary = {
        col: {
            "count": int(df[col].isna().sum()),
            "pct": round(float(df[col].isna().mean() * 100.0), 4),
        }
        for col in df.columns
        if df[col].isna().any()
    }

    return {
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_rows_excluding_id": non_id_duplicates,
        "zero_as_missing_counts": zero_as_missing_counts,
        "negative_counts": negative_counts,
        "out_of_bounds_counts": out_of_bounds_counts,
        "diastolic_ge_systolic_count": diastolic_ge_systolic,
        "missing_summary": missing_summary,
    }


def _compute_numeric_stats(df: pd.DataFrame, bins: int = 15) -> dict[str, Any]:
    """Compute summary statistics and class-split histograms for numeric features."""
    stats: dict[str, Any] = {}
    n_rows = len(df)

    for col in NUMERIC_FEATURES:
        series = df[col].dropna()
        missing_count = int(df[col].isna().sum())
        zero_count = int((series == 0).sum()) if col in ZERO_AS_MISSING_COLS else 0

        if len(series) > 0:
            counts, bin_edges = np.histogram(series.to_numpy(), bins=bins)
            counts_by_class: dict[str, list[int]] = {}
            for cls in TARGET_CLASSES:
                cls_vals = df.loc[df[TARGET_COL] == cls, col].dropna().to_numpy()
                cls_counts, _ = np.histogram(cls_vals, bins=bin_edges)
                counts_by_class[cls] = [int(x) for x in cls_counts]

            col_stats: dict[str, Any] = {
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
                "missing_count": missing_count,
                "missing_pct": round(float(missing_count / n_rows * 100.0), 4),
                "zero_as_missing_count": zero_count,
                "histogram": {
                    "bin_edges": [round(float(e), 4) for e in bin_edges],
                    "total_counts": [int(c) for c in counts],
                    "counts_by_class": counts_by_class,
                },
            }
        else:
            col_stats = {
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
                "missing_count": missing_count,
                "missing_pct": 100.0,
                "zero_as_missing_count": zero_count,
                "histogram": {"bin_edges": [], "total_counts": [], "counts_by_class": {}},
            }

        stats[col] = col_stats
    return stats


def _compute_categorical_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute category counts and class breakdowns for categorical features."""
    stats: dict[str, Any] = {}
    n_rows = len(df)

    for col in CATEGORICAL_FEATURES:
        missing_count = int(df[col].isna().sum())
        vc = df[col].dropna().astype(str).value_counts()

        counts_by_class: dict[str, dict[str, int]] = {}
        for cls in TARGET_CLASSES:
            cls_vc = df.loc[df[TARGET_COL] == cls, col].dropna().astype(str).value_counts()
            counts_by_class[cls] = {str(k): int(v) for k, v in cls_vc.items()}

        stats[col] = {
            "unique_count": int(vc.shape[0]),
            "missing_count": missing_count,
            "missing_pct": round(float(missing_count / n_rows * 100.0), 4),
            "value_counts": {str(k): int(v) for k, v in vc.items()},
            "counts_by_class": counts_by_class,
        }
    return stats


def _compute_target_correlations(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute Pearson correlations of numeric features with ordinal-encoded target."""
    target_num = df[TARGET_COL].map(TARGET_ORDINAL_MAP)
    correlations: list[dict[str, Any]] = []

    for col in NUMERIC_FEATURES:
        valid = df[[col]].copy()
        valid["_target"] = target_num
        valid = valid.dropna()
        if len(valid) > 1 and valid[col].std() > 0 and valid["_target"].std() > 0:
            corr = float(valid[col].corr(valid["_target"]))
        else:
            corr = 0.0
        correlations.append(
            {
                "feature": col,
                "pearson_r": round(corr, 4),
                "abs_pearson_r": round(abs(corr), 4),
            }
        )

    correlations.sort(key=lambda item: item["abs_pearson_r"], reverse=True)
    return correlations


def build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build the complete EDA summary dictionary from a validated DataFrame."""
    anomalies = detect_anomalies(df)

    class_counts_raw = df[TARGET_COL].value_counts()
    n_rows = len(df)
    class_counts = {cls: int(class_counts_raw.get(cls, 0)) for cls in TARGET_CLASSES}
    class_percentages = {
        cls: round(float(class_counts[cls] / n_rows * 100.0), 4) for cls in TARGET_CLASSES
    }

    return {
        "dataset": {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "duplicate_count": anomalies["exact_duplicate_rows"],
            "duplicate_rows_excluding_id": anomalies["duplicate_rows_excluding_id"],
            "drop_cols": DROP_COLS,
            "numeric_feature_count": len(NUMERIC_FEATURES),
            "categorical_feature_count": len(CATEGORICAL_FEATURES),
        },
        "target": {
            "column": TARGET_COL,
            "classes": TARGET_CLASSES,
            "class_counts": class_counts,
            "class_percentages": class_percentages,
        },
        "anomalies": anomalies,
        "numeric_features": _compute_numeric_stats(df),
        "categorical_features": _compute_categorical_stats(df),
        "top_target_correlations": _compute_target_correlations(df),
    }


def run_validation(
    data_path: Path = RAW_DATA_PATH,
    output_path: Path = EDA_SUMMARY_PATH,
) -> dict[str, Any]:
    """Run full data validation and write eda_summary.json."""
    df = load_raw_data(data_path)
    validate_schema(df)
    summary = build_eda_summary(df)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> int:
    """CLI entrypoint for data validation and EDA summary export."""
    try:
        summary = run_validation()
    except DataValidationError as exc:
        print(f"[ERROR] Data validation failed: {exc}", file=sys.stderr)
        return 1

    ds = summary["dataset"]
    tgt = summary["target"]
    anom = summary["anomalies"]

    print("=== Diabetes Risk Data Validation Passed ===")
    print(f"Rows: {ds['rows']:,} | Columns: {ds['cols']}")
    print(
        f"Duplicates (exact / excl. ID): "
        f"{ds['duplicate_count']} / {ds['duplicate_rows_excluding_id']}"
    )
    print(f"Target '{tgt['column']}' distribution:")
    for cls in tgt["classes"]:
        print(f"  - {cls}: {tgt['class_counts'][cls]:,} ({tgt['class_percentages'][cls]:.2f}%)")

    print("Detected Anomalies:")
    print(f"  - Missing columns: {list(anom['missing_summary'].keys())}")
    for col, info in anom["missing_summary"].items():
        print(f"      * {col}: {info['count']:,} ({info['pct']:.2f}%)")
    print(f"  - Zero-as-missing hits: {sum(anom['zero_as_missing_counts'].values())}")
    print(f"  - Diastolic >= Systolic BP rows: {anom['diastolic_ge_systolic_count']}")

    print("Top Target Correlations (Pearson r):")
    for item in summary["top_target_correlations"][:5]:
        print(f"  - {item['feature']}: {item['pearson_r']:+.4f}")

    print(f"Exported EDA summary to: {EDA_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
