"""Holdout evaluation, SHAP explainability, and JSON artifact generation."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_CLASSES,
    TARGET_COL,
    TARGET_ORDINAL_MAP,
)
from src.train import compute_classification_metrics, compute_ece


def _get_git_commit() -> str:
    """Return short git commit hash or 'local' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or "local"
    except Exception:
        return "local"


def _downsample_indices(n: int, max_points: int = 150) -> np.ndarray:
    """Return evenly spaced indices capped at max_points, preserving endpoints."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))


def _sanitize_json_value(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf to strict JSON-safe Python values."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def _assign_risk_tier(p_elev: float, p_high: float, thresholds: dict[str, Any]) -> str:
    """Assign Low, Moderate, or High risk tier using calibrated thresholds."""
    low_max = float(thresholds.get("low_max", 0.19))
    moderate_max = float(thresholds.get("moderate_max", 0.37))
    if p_elev < low_max:
        return "Low"
    if p_high >= moderate_max or p_elev >= 0.85:
        return "High"
    return "Moderate"


def _compute_metrics_json(
    y_test: np.ndarray,
    y_proba: np.ndarray,
    training_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build metrics.json payload from holdout predictions and Phase 2 summary."""
    thr_info = training_summary["threshold_optimization"]
    opt_thr = float(thr_info["elevated_f2_optimal_threshold"])
    risk_tiers = thr_info["risk_tier_thresholds"]

    y_elev = (y_test >= 1).astype(int)
    p_elev = np.clip(1.0 - y_proba[:, 0], 0.0, 1.0)
    y_pred_opt = (p_elev >= opt_thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_elev, y_pred_opt, labels=[0, 1]).ravel()
    specificity_opt = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    multiclass_m = compute_classification_metrics(y_test, y_proba)

    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_elev, p_elev)), 5),
        "pr_auc": round(float(average_precision_score(y_elev, p_elev)), 5),
        "accuracy": round(float(accuracy_score(y_elev, y_pred_opt)), 5),
        "precision": round(float(precision_score(y_elev, y_pred_opt, zero_division=0)), 5),
        "recall": round(float(recall_score(y_elev, y_pred_opt, zero_division=0)), 5),
        "specificity": round(specificity_opt, 5),
        "f1": round(float(f1_score(y_elev, y_pred_opt, zero_division=0)), 5),
        "f2": round(float(fbeta_score(y_elev, y_pred_opt, beta=2, zero_division=0)), 5),
        "brier_score": round(float(brier_score_loss(y_elev, p_elev)), 5),
        "ece": round(float(compute_ece(y_elev, p_elev)), 5),
        "optimal_threshold": opt_thr,
        "confusion_matrix_at_optimal": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        },
        "multiclass": {
            "roc_auc_ovr_macro": multiclass_m["roc_auc_ovr_macro"],
            "pr_auc_macro": multiclass_m["pr_auc_macro"],
            "recall_macro": multiclass_m["recall_macro"],
            "precision_macro": multiclass_m["precision_macro"],
            "f1_macro": multiclass_m["f1_macro"],
            "f2_macro": multiclass_m["f2_macro"],
            "specificity_macro": multiclass_m["specificity_macro"],
            "brier_score_multiclass": multiclass_m["brier_score_multiclass"],
        },
    }

    # ROC curve (downsampled <= 150 points)
    fpr_arr, tpr_arr, roc_thr = roc_curve(y_elev, p_elev)
    roc_idx = _downsample_indices(len(fpr_arr), max_points=150)
    roc_points = [
        {
            "fpr": round(float(fpr_arr[i]), 5),
            "tpr": round(float(tpr_arr[i]), 5),
            "threshold": round(float(np.clip(roc_thr[i], 0.0, 1.0)), 5),
        }
        for i in roc_idx
    ]

    # PR curve (downsampled <= 150 points)
    prec_arr, rec_arr, pr_thr = precision_recall_curve(y_elev, p_elev)
    pr_idx = _downsample_indices(len(prec_arr) - 1, max_points=150)
    pr_points = [
        {
            "precision": round(float(prec_arr[i]), 5),
            "recall": round(float(rec_arr[i]), 5),
            "threshold": round(float(pr_thr[i]), 5),
        }
        for i in pr_idx
    ]

    # Calibration curve (10 bins)
    prob_true, prob_pred = calibration_curve(y_elev, p_elev, n_bins=10, strategy="uniform")
    bins = np.linspace(0.0, 1.0, 11)
    bin_counts = [
        int(
            np.sum(
                (p_elev >= bins[i])
                & (p_elev < bins[i + 1] if i < 9 else p_elev <= bins[i + 1])
            )
        )
        for i in range(10)
    ]
    non_empty_counts = [c for c in bin_counts if c > 0]
    calibration_points = [
        {
            "mean_predicted_prob": round(float(mp), 5),
            "fraction_of_positives": round(float(fp_val), 5),
            "bin_count": int(cnt),
        }
        for mp, fp_val, cnt in zip(prob_pred, prob_true, non_empty_counts)
    ]

    # Threshold sweep 0.05..0.95 (step 0.01)
    sweep_rows: list[dict[str, Any]] = []
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = (p_elev >= thr).astype(int)
        s_tn, s_fp, s_fn, s_tp = confusion_matrix(y_elev, pred, labels=[0, 1]).ravel()
        s_prec = float(s_tp / (s_tp + s_fp)) if (s_tp + s_fp) > 0 else 0.0
        s_rec = float(s_tp / (s_tp + s_fn)) if (s_tp + s_fn) > 0 else 0.0
        s_spec = float(s_tn / (s_tn + s_fp)) if (s_tn + s_fp) > 0 else 0.0
        s_f1 = float(2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0
        s_f2 = float(5 * s_prec * s_rec / (4 * s_prec + s_rec)) if (4 * s_prec + s_rec) > 0 else 0.0
        sweep_rows.append(
            {
                "threshold": float(thr),
                "tp": int(s_tp),
                "fp": int(s_fp),
                "fn": int(s_fn),
                "tn": int(s_tn),
                "precision": round(s_prec, 5),
                "recall": round(s_rec, 5),
                "specificity": round(s_spec, 5),
                "f1": round(s_f1, 5),
                "f2": round(s_f2, 5),
            }
        )

    return {
        "metadata": {
            "model_name": training_summary["selected_model"],
            "model_family": training_summary["selected_family"],
            "tuned_params": training_summary["tuning"]["best_params"],
            "calibration_method": training_summary["calibration"]["selected_method"],
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _get_git_commit(),
            "train_rows": training_summary["dataset"]["train_rows"],
            "test_rows": training_summary["dataset"]["test_rows"],
            "target_col": TARGET_COL,
            "target_classes": TARGET_CLASSES,
            "optimal_threshold": opt_thr,
            "risk_tier_thresholds": risk_tiers,
        },
        "model_comparison": training_summary["cv_benchmark"],
        "holdout_metrics": holdout_metrics,
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "calibration_curve": calibration_points,
        "threshold_sweep": sweep_rows,
    }


def _compute_shap_summary(model: Any, X_test: pd.DataFrame) -> dict[str, Any]:
    """Compute global SHAP importance aggregated back to original input features."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_trans = preprocessor.transform(X_test)
    feature_names_out = list(preprocessor.get_feature_names_out())

    explainer_target = classifier
    if hasattr(classifier, "calibrated_classifiers_") and classifier.calibrated_classifiers_:
        explainer_target = classifier.calibrated_classifiers_[0].estimator

    explainer = shap.TreeExplainer(explainer_target)
    shap_vals = explainer.shap_values(X_trans)

    # Normalize multiclass SHAP output to (N, F, C)
    if isinstance(shap_vals, list):
        shap_arr = np.stack(shap_vals, axis=-1)
    else:
        shap_arr = np.asarray(shap_vals)
        if shap_arr.ndim == 2:
            shap_arr = shap_arr[:, :, np.newaxis]

    # Elevated risk push: Moderate (idx 1) + High (idx 2) - Low (idx 0)
    if shap_arr.shape[-1] >= 3:
        shap_elev = shap_arr[:, :, 1] + shap_arr[:, :, 2]
        shap_abs_total = np.mean(np.abs(shap_arr), axis=(0, 2))
    else:
        shap_elev = shap_arr[:, :, -1]
        shap_abs_total = np.mean(np.abs(shap_arr[:, :, -1]), axis=0)

    # Map transformed column names back to original parent features
    parent_abs_imp: dict[str, float] = {col: 0.0 for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    parent_elev_matrix: dict[str, np.ndarray] = {
        col: np.zeros(len(X_test), dtype=np.float64)
        for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES
    }

    for idx, fname in enumerate(feature_names_out):
        if fname.startswith("num__"):
            raw_name = fname.replace("num__", "", 1)
            if raw_name in parent_abs_imp:
                parent_abs_imp[raw_name] += float(shap_abs_total[idx])
                parent_elev_matrix[raw_name] += shap_elev[:, idx]
        elif fname.startswith("cat__"):
            rest = fname.replace("cat__", "", 1)
            matched = next(
                (c for c in sorted(CATEGORICAL_FEATURES, key=len, reverse=True) if rest.startswith(f"{c}_")),
                None,
            )
            if matched is not None:
                parent_abs_imp[matched] += float(shap_abs_total[idx])
                parent_elev_matrix[matched] += shap_elev[:, idx]

    features_summary: list[dict[str, Any]] = []
    total_imp = sum(parent_abs_imp.values()) or 1.0

    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        imp = parent_abs_imp[col]
        if col in NUMERIC_FEATURES:
            vals = X_test[col].to_numpy(dtype=np.float64)
            valid = ~np.isnan(vals)
            if np.sum(valid) > 1 and np.std(vals[valid]) > 0 and np.std(parent_elev_matrix[col][valid]) > 0:
                corr = float(np.corrcoef(vals[valid], parent_elev_matrix[col][valid])[0, 1])
            else:
                corr = 0.0
            direction = "increases_risk" if corr > 0.05 else ("decreases_risk" if corr < -0.05 else "neutral")
        else:
            corr = None
            direction = "categorical"

        features_summary.append(
            {
                "feature": col,
                "feature_type": "numeric" if col in NUMERIC_FEATURES else "categorical",
                "mean_abs_shap": round(float(imp), 6),
                "normalized_importance": round(float(imp / total_imp), 5),
                "directional_corr": round(corr, 4) if corr is not None else None,
                "direction": direction,
            }
        )

    features_summary.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    return {
        "explainer_type": "TreeExplainer",
        "sample_size": int(len(X_test)),
        "global_importance": features_summary,
        "top_drivers": [f["feature"] for f in features_summary[:5]],
        "notes": (
            "SHAP values are aggregated across one-hot encoded levels back to parent features. "
            "Directional correlation reflects whether higher numeric values push elevated risk "
            "(Moderate + High) upward."
        ),
    }


def _compute_test_records(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    opt_thr: float,
    risk_tiers: dict[str, Any],
    max_records: int = 500,
) -> list[dict[str, Any]]:
    """Build up to max_records stratified holdout test records for frontend inspection."""
    n_total = len(test_df)
    if n_total > max_records:
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=max_records, random_state=RANDOM_STATE
        )
        sel_idx, _ = next(splitter.split(test_df, y_test))
    else:
        sel_idx = np.arange(n_total)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    records: list[dict[str, Any]] = []

    for rec_id, idx in enumerate(sel_idx, start=1):
        row = test_df.iloc[idx]
        probs = y_proba[idx]
        p_low, p_mod, p_high = float(probs[0]), float(probs[1]), float(probs[2])
        p_elev = float(np.clip(1.0 - p_low, 0.0, 1.0))

        actual_cls = str(row[TARGET_COL])
        actual_elev = int(y_test[idx] >= 1)
        pred_elev = int(p_elev >= opt_thr)

        if actual_elev == 1 and pred_elev == 1:
            outcome = "TP"
        elif actual_elev == 0 and pred_elev == 1:
            outcome = "FP"
        elif actual_elev == 1 and pred_elev == 0:
            outcome = "FN"
        else:
            outcome = "TN"

        records.append(
            {
                "id": rec_id,
                "features": {col: _sanitize_json_value(row[col]) for col in feature_cols},
                "actual_label": actual_cls,
                "actual_elevated": actual_elev,
                "predicted_prob": round(p_elev, 5),
                "class_probs": {
                    "Low": round(p_low, 5),
                    "Moderate": round(p_mod, 5),
                    "High": round(p_high, 5),
                },
                "predicted_label": pred_elev,
                "risk_tier": _assign_risk_tier(p_elev, p_high, risk_tiers),
                "outcome_type": outcome,
            }
        )

    return records


def run_evaluation(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Run holdout evaluation and write metrics.json, shap_summary.json, and test_records.json."""
    proc_dir = Path(processed_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(proc_dir / "best_model.joblib")
    test_df = pd.read_csv(proc_dir / "test.csv")
    for col in CATEGORICAL_FEATURES:
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna("").astype(str)
    training_summary = json.loads((proc_dir / "training_summary.json").read_text(encoding="utf-8"))

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].map(TARGET_ORDINAL_MAP).to_numpy()
    y_proba = model.predict_proba(X_test)

    metrics_payload = _compute_metrics_json(y_test, y_proba, training_summary)
    shap_payload = _compute_shap_summary(model, X_test)

    thr_info = training_summary["threshold_optimization"]
    records_payload = _compute_test_records(
        test_df=test_df,
        y_test=y_test,
        y_proba=y_proba,
        opt_thr=float(thr_info["elevated_f2_optimal_threshold"]),
        risk_tiers=thr_info["risk_tier_thresholds"],
        max_records=500,
    )

    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (out_dir / "shap_summary.json").write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")
    (out_dir / "test_records.json").write_text(
        json.dumps(records_payload, indent=2), encoding="utf-8"
    )

    return {
        "metrics": metrics_payload,
        "shap": shap_payload,
        "records_count": len(records_payload),
    }


def main() -> int:
    """CLI entrypoint for holdout evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate winning model on holdout test set.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    res = run_evaluation(processed_dir=args.processed_dir, output_dir=args.output_dir)
    hm = res["metrics"]["holdout_metrics"]
    print("=== Phase 3: Holdout Test Evaluation Complete ===")
    print(
        f"Elevated Screening: ROC-AUC={hm['roc_auc']:.4f} | PR-AUC={hm['pr_auc']:.4f} | "
        f"Recall={hm['recall']:.4f} | Specificity={hm['specificity']:.4f} | "
        f"F2={hm['f2']:.4f} | Brier={hm['brier_score']:.4f} | ECE={hm['ece']:.4f}"
    )
    print(f"Top SHAP Drivers: {res['shap']['top_drivers']}")
    print(f"Exported metrics.json, shap_summary.json, and {res['records_count']} test_records.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
