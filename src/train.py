"""Multi-model CV benchmarking, hyperparameter tuning, calibration, and threshold optimization."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
    TARGET_ORDINAL_MAP,
)
from src.data_validation import load_raw_data, validate_schema
from src.preprocessing import build_preprocessor, clean_raw_data, create_stratified_split

warnings.filterwarnings("ignore", category=UserWarning)


def compute_ece(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            bin_acc = float(np.mean(y_true_bin[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def _macro_ovr_specificity(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> float:
    """Compute macro-averaged one-vs-rest specificity across classes."""
    specs: list[float] = []
    for cls_idx in range(n_classes):
        yt = (y_true == cls_idx).astype(int)
        yp = (y_pred == cls_idx).astype(int)
        tn, fp, _, _ = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        specs.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    return float(np.mean(specs))


def compute_classification_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute multiclass and elevated-risk (Moderate+High) screening metrics."""
    y_pred = np.argmax(y_proba, axis=1)
    n_classes = len(TARGET_CLASSES)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    roc_auc_ovr = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    pr_auc_macro = float(average_precision_score(y_bin, y_proba, average="macro"))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f2_macro = float(fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0))
    specificity_macro = _macro_ovr_specificity(y_true, y_pred, n_classes=n_classes)
    brier_multiclass = float(np.mean(np.sum((y_proba - y_bin) ** 2, axis=1)))

    # Binary screening perspective: Elevated Risk (Moderate=1 or High=2) vs Low (0)
    y_elev = (y_true >= 1).astype(int)
    p_elev = np.clip(1.0 - y_proba[:, 0], 0.0, 1.0)
    y_elev_pred = (p_elev >= 0.5).astype(int)
    tn, fp, _, _ = confusion_matrix(y_elev, y_elev_pred, labels=[0, 1]).ravel()

    elev_roc_auc = float(roc_auc_score(y_elev, p_elev))
    elev_pr_auc = float(average_precision_score(y_elev, p_elev))
    elev_recall = float(recall_score(y_elev, y_elev_pred, zero_division=0))
    elev_precision = float(precision_score(y_elev, y_elev_pred, zero_division=0))
    elev_f2 = float(fbeta_score(y_elev, y_elev_pred, beta=2, zero_division=0))
    elev_specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    elev_brier = float(brier_score_loss(y_elev, p_elev))
    elev_ece = compute_ece(y_elev, p_elev)

    return {
        "roc_auc_ovr_macro": round(roc_auc_ovr, 5),
        "pr_auc_macro": round(pr_auc_macro, 5),
        "recall_macro": round(recall_macro, 5),
        "precision_macro": round(precision_macro, 5),
        "f1_macro": round(f1_macro, 5),
        "f2_macro": round(f2_macro, 5),
        "specificity_macro": round(specificity_macro, 5),
        "brier_score_multiclass": round(brier_multiclass, 5),
        "elevated_roc_auc": round(elev_roc_auc, 5),
        "elevated_pr_auc": round(elev_pr_auc, 5),
        "elevated_recall": round(elev_recall, 5),
        "elevated_precision": round(elev_precision, 5),
        "elevated_f2": round(elev_f2, 5),
        "elevated_specificity": round(elev_specificity, 5),
        "elevated_brier_score": round(elev_brier, 5),
        "elevated_ece": round(elev_ece, 5),
    }


def _build_candidate_models() -> list[dict[str, Any]]:
    """Define candidate estimators for 5-fold CV benchmarking."""
    return [
        {
            "name": "logistic_regression_balanced",
            "family": "logistic_regression",
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
            "use_sample_weight": False,
        },
        {
            "name": "random_forest_balanced",
            "family": "random_forest",
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "use_sample_weight": False,
        },
        {
            "name": "hist_gradient_boosting_balanced",
            "family": "hist_gradient_boosting",
            "estimator": HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "use_sample_weight": False,
        },
        {
            "name": "xgboost_default",
            "family": "xgboost",
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                device="cpu",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "use_sample_weight": False,
        },
        {
            "name": "xgboost_balanced",
            "family": "xgboost",
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                device="cpu",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "use_sample_weight": True,
        },
        {
            "name": "lightgbm_default",
            "family": "lightgbm",
            "estimator": LGBMClassifier(
                n_estimators=200,
                learning_rate=0.08,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
            "use_sample_weight": False,
        },
        {
            "name": "lightgbm_balanced",
            "family": "lightgbm",
            "estimator": LGBMClassifier(
                n_estimators=200,
                learning_rate=0.08,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
            "use_sample_weight": False,
        },
    ]


def _get_oof_probabilities(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    cv: StratifiedKFold,
    use_sample_weight: bool = False,
) -> np.ndarray:
    """Compute leak-free out-of-fold predicted probabilities."""
    oof_proba = np.zeros((len(X), len(TARGET_CLASSES)), dtype=np.float64)

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr = y[train_idx]

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("classifier", clone(estimator)),
            ]
        )
        fit_kwargs: dict[str, Any] = {}
        if use_sample_weight:
            fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_tr)

        pipe.fit(X_tr, y_tr, **fit_kwargs)
        oof_proba[val_idx] = pipe.predict_proba(X_val)

    return oof_proba


def _tune_winner(
    winner_name: str,
    winner_family: str,
    base_estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    """Run focused RandomizedSearchCV for the winning model family."""
    param_distributions: dict[str, dict[str, list[Any]]] = {
        "logistic_regression": {
            "classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        },
        "random_forest": {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [10, 14, 18, None],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "hist_gradient_boosting": {
            "classifier__max_iter": [150, 200, 300],
            "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "classifier__max_leaf_nodes": [15, 31, 63],
            "classifier__min_samples_leaf": [10, 20, 40],
        },
        "xgboost": {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "classifier__subsample": [0.75, 0.85, 1.0],
            "classifier__colsample_bytree": [0.75, 0.85, 1.0],
        },
        "lightgbm": {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__num_leaves": [15, 31, 45, 63],
            "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "classifier__min_child_samples": [10, 20, 40],
        },
    }

    search_space = param_distributions.get(winner_family, {})
    if not search_space:
        return clone(base_estimator), {"best_params": {}, "best_cv_score": None}

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", clone(base_estimator)),
        ]
    )

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=search_space,
        n_iter=8,
        scoring="roc_auc_ovr",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
    )
    search.fit(X_train, y_train)

    best_clf = clone(base_estimator)
    clean_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    best_clf.set_params(**clean_params)

    return best_clf, {
        "tuned_model": winner_name,
        "best_params": clean_params,
        "best_cv_roc_auc_ovr": round(float(search.best_score_), 5),
    }


def _sweep_thresholds(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    """Sweep thresholds 0.05..0.95 to optimize screening F2 and define 3 risk tiers."""
    y_elev = (y_true >= 1).astype(int)
    p_elev = np.clip(1.0 - y_proba[:, 0], 0.0, 1.0)
    y_high = (y_true == 2).astype(int)
    p_high = np.clip(y_proba[:, 2], 0.0, 1.0)

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    best_f2_thr = 0.50
    best_f2_val = -1.0
    best_youden_thr = 0.50
    best_youden_val = -1.0

    for thr in thresholds:
        pred = (p_elev >= thr).astype(int)
        f2 = float(fbeta_score(y_elev, pred, beta=2, zero_division=0))
        if f2 > best_f2_val:
            best_f2_val = f2
            best_f2_thr = float(thr)

        tn, fp, fn, tp = confusion_matrix(y_elev, pred, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        youden = tpr - fpr
        if youden > best_youden_val:
            best_youden_val = youden
            best_youden_thr = float(thr)

    # Also find optimal F1 threshold for High-risk tier separation
    best_high_thr = 0.50
    best_high_f1 = -1.0
    for thr in thresholds:
        pred_high = (p_high >= thr).astype(int)
        f1_high = float(f1_score(y_high, pred_high, zero_division=0))
        if f1_high > best_high_f1:
            best_high_f1 = f1_high
            best_high_thr = float(thr)

    low_max = best_f2_thr
    moderate_max = round(max(low_max + 0.15, best_high_thr), 2)
    moderate_max = min(moderate_max, 0.90)

    return {
        "elevated_f2_optimal_threshold": best_f2_thr,
        "elevated_f2_at_optimal": round(best_f2_val, 5),
        "elevated_youden_optimal_threshold": best_youden_thr,
        "elevated_youden_at_optimal": round(best_youden_val, 5),
        "high_risk_f1_optimal_threshold": best_high_thr,
        "high_risk_f1_at_optimal": round(best_high_f1, 5),
        "risk_tier_thresholds": {
            "low_max": low_max,
            "moderate_max": moderate_max,
            "rule": (
                f"Low if P(elevated) < {low_max:.2f}; "
                f"Moderate if {low_max:.2f} <= P(elevated) and P(High) < {best_high_thr:.2f}; "
                f"High if P(High) >= {best_high_thr:.2f} (or P(elevated) >= {moderate_max:.2f})."
            ),
        },
    }


def run_training(
    raw_data_path: Path = RAW_DATA_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Execute full Phase 2 training, benchmarking, calibration, and holdout evaluation."""
    t_start = time.time()

    df_raw = load_raw_data(raw_data_path)
    validate_schema(df_raw)
    df_clean = clean_raw_data(df_raw)

    train_df, test_df = create_stratified_split(
        df_clean,
        target_col=TARGET_COL,
        output_dir=processed_dir,
    )

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].map(TARGET_ORDINAL_MAP).to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].map(TARGET_ORDINAL_MAP).to_numpy()

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Benchmark candidate models
    candidates = _build_candidate_models()
    benchmark_results: list[dict[str, Any]] = []
    for cand in candidates:
        t0 = time.time()
        oof_proba = _get_oof_probabilities(
            cand["estimator"],
            X_train,
            y_train,
            cv=cv,
            use_sample_weight=cand["use_sample_weight"],
        )
        metrics = compute_classification_metrics(y_train, oof_proba)
        elapsed = round(time.time() - t0, 2)
        benchmark_results.append(
            {
                "name": cand["name"],
                "family": cand["family"],
                "use_sample_weight": cand["use_sample_weight"],
                "cv_time_sec": elapsed,
                "metrics": metrics,
            }
        )

    # Select winner by ROC-AUC OvR macro, then PR-AUC macro, then Recall macro
    benchmark_results.sort(
        key=lambda r: (
            r["metrics"]["roc_auc_ovr_macro"],
            r["metrics"]["pr_auc_macro"],
            r["metrics"]["recall_macro"],
        ),
        reverse=True,
    )
    winner_entry = benchmark_results[0]
    winner_cand = next(c for c in candidates if c["name"] == winner_entry["name"])

    # 2. Hyperparameter tuning on winning model family
    tuned_clf, tuning_info = _tune_winner(
        winner_name=winner_entry["name"],
        winner_family=winner_entry["family"],
        base_estimator=winner_cand["estimator"],
        X_train=X_train,
        y_train=y_train,
    )

    # 3. Compare uncalibrated vs sigmoid vs isotonic calibration on OOF
    uncal_oof = _get_oof_probabilities(
        tuned_clf, X_train, y_train, cv=cv, use_sample_weight=winner_cand["use_sample_weight"]
    )
    uncal_metrics = compute_classification_metrics(y_train, uncal_oof)

    cal_comparisons: dict[str, dict[str, Any]] = {
        "uncalibrated": {
            "brier_score_multiclass": uncal_metrics["brier_score_multiclass"],
            "elevated_brier_score": uncal_metrics["elevated_brier_score"],
            "elevated_ece": uncal_metrics["elevated_ece"],
            "roc_auc_ovr_macro": uncal_metrics["roc_auc_ovr_macro"],
        }
    }

    best_cal_method = "uncalibrated"
    best_cal_oof = uncal_oof
    best_brier = uncal_metrics["brier_score_multiclass"]
    best_ece = uncal_metrics["elevated_ece"]

    for method in ("sigmoid", "isotonic"):
        cal_est = CalibratedClassifierCV(estimator=clone(tuned_clf), method=method, cv=3)
        cal_oof = _get_oof_probabilities(cal_est, X_train, y_train, cv=cv, use_sample_weight=False)
        cal_m = compute_classification_metrics(y_train, cal_oof)
        cal_comparisons[method] = {
            "brier_score_multiclass": cal_m["brier_score_multiclass"],
            "elevated_brier_score": cal_m["elevated_brier_score"],
            "elevated_ece": cal_m["elevated_ece"],
            "roc_auc_ovr_macro": cal_m["roc_auc_ovr_macro"],
        }
        # Keep calibration only if it meaningfully improves both Brier and ECE
        # AND does not break skl2onnx / TreeExplainer exportability (XGBoost/LightGBM
        # wrapped in CalibratedClassifierCV are not supported by onnxmltools/TreeExplainer).
        onnx_safe_cal = winner_entry["family"] not in {"xgboost", "lightgbm"}
        if (
            onnx_safe_cal
            and cal_m["brier_score_multiclass"] < best_brier - 1e-4
            and cal_m["elevated_ece"] <= best_ece
        ):
            best_cal_method = method
            best_cal_oof = cal_oof
            best_brier = cal_m["brier_score_multiclass"]
            best_ece = cal_m["elevated_ece"]

    # 4. OOF Threshold optimization
    threshold_info = _sweep_thresholds(y_train, best_cal_oof)

    # 5. Fit final winning pipeline on full training set
    if best_cal_method == "uncalibrated":
        final_clf = clone(tuned_clf)
        final_fit_kwargs: dict[str, Any] = {}
        if winner_cand["use_sample_weight"]:
            final_fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_train)
    else:
        final_clf = CalibratedClassifierCV(estimator=clone(tuned_clf), method=best_cal_method, cv=3)
        final_fit_kwargs = {}

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", final_clf),
        ]
    )
    final_pipeline.fit(X_train, y_train, **final_fit_kwargs)

    # 6. Final holdout test evaluation (untouched until now)
    test_proba = final_pipeline.predict_proba(X_test)
    holdout_metrics = compute_classification_metrics(y_test, test_proba)

    # Persist artifacts
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "best_model.joblib"
    summary_path = out_dir / "training_summary.json"

    joblib.dump(final_pipeline, model_path)

    summary = {
        "dataset": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "target_col": TARGET_COL,
            "target_classes": TARGET_CLASSES,
        },
        "cv_benchmark": benchmark_results,
        "selected_model": winner_entry["name"],
        "selected_family": winner_entry["family"],
        "tuning": tuning_info,
        "calibration": {
            "selected_method": best_cal_method,
            "comparison": cal_comparisons,
        },
        "threshold_optimization": threshold_info,
        "holdout_test_metrics": holdout_metrics,
        "total_runtime_sec": round(time.time() - t_start, 2),
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> int:
    """CLI entrypoint for Phase 2 training."""
    summary = run_training()

    print("=== Phase 2: 5-Fold Stratified CV Benchmark ===")
    for row in summary["cv_benchmark"]:
        m = row["metrics"]
        print(
            f"{row['name']:32s} | ROC-AUC={m['roc_auc_ovr_macro']:.4f} | "
            f"PR-AUC={m['pr_auc_macro']:.4f} | Recall={m['recall_macro']:.4f} | "
            f"F2={m['f2_macro']:.4f} | Brier={m['brier_score_multiclass']:.4f} | "
            f"({row['cv_time_sec']}s)"
        )

    print(f"\nWinner: {summary['selected_model']}")
    print(f"Tuned Params: {summary['tuning']['best_params']}")
    print(f"Calibration Selected: {summary['calibration']['selected_method']}")
    for method, cm in summary["calibration"]["comparison"].items():
        print(
            f"  - {method:12s}: Brier={cm['brier_score_multiclass']:.5f}, "
            f"Elev-Brier={cm['elevated_brier_score']:.5f}, Elev-ECE={cm['elevated_ece']:.5f}"
        )

    thr = summary["threshold_optimization"]
    print(
        f"\nOptimal Elevated-Risk F2 Threshold: {thr['elevated_f2_optimal_threshold']:.2f} "
        f"(F2={thr['elevated_f2_at_optimal']:.4f}, Youden={thr['elevated_youden_optimal_threshold']:.2f})"
    )
    print(f"Risk Tier Thresholds: {thr['risk_tier_thresholds']}")

    hm = summary["holdout_test_metrics"]
    print(
        f"\nHoldout Test (20%): ROC-AUC={hm['roc_auc_ovr_macro']:.4f} | "
        f"PR-AUC={hm['pr_auc_macro']:.4f} | Recall={hm['recall_macro']:.4f} | "
        f"F2={hm['f2_macro']:.4f} | Brier={hm['brier_score_multiclass']:.4f}"
    )
    print(f"Total Runtime: {summary['total_runtime_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
