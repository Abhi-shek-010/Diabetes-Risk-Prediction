"""Export ONNX model, feature_schema.json, and all frontend JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper
import pandas as pd
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common._container import ModelComponentContainer
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_CLASSES,
    TARGET_COL,
    ZERO_AS_MISSING_COLS,
)
from src.data_validation import run_validation
from src.evaluate import run_evaluation

FEATURE_UNITS: dict[str, str] = {
    "age": "years",
    "bmi": "kg/m²",
    "hours_sleep_per_night": "hrs",
    "stress_level": "1–10",
    "fasting_blood_sugar": "mg/dL",
    "hba1c_level": "%",
    "blood_pressure_systolic": "mmHg",
    "blood_pressure_diastolic": "mmHg",
    "waist_circumference_cm": "cm",
}

FEATURE_STEPS: dict[str, float] = {
    "age": 1.0,
    "bmi": 0.1,
    "hours_sleep_per_night": 0.5,
    "stress_level": 1.0,
    "fasting_blood_sugar": 1.0,
    "hba1c_level": 0.1,
    "blood_pressure_systolic": 1.0,
    "blood_pressure_diastolic": 1.0,
    "waist_circumference_cm": 0.1,
}

FEATURE_LABELS: dict[str, str] = {
    "age": "Age",
    "gender": "Gender",
    "city": "City",
    "bmi": "Body Mass Index (BMI)",
    "family_history_diabetes": "Family History of Diabetes",
    "physical_activity_level": "Physical Activity Level",
    "diet_type": "Diet Type",
    "smoking_status": "Smoking Status",
    "alcohol_consumption": "Alcohol Consumption",
    "hours_sleep_per_night": "Sleep Duration",
    "stress_level": "Stress Level",
    "fasting_blood_sugar": "Fasting Blood Sugar",
    "hba1c_level": "HbA1c Level",
    "blood_pressure_systolic": "Systolic Blood Pressure",
    "blood_pressure_diastolic": "Diastolic Blood Pressure",
    "waist_circumference_cm": "Waist Circumference",
    "income_bracket": "Income Bracket",
}


def _register_onnx_converters() -> None:
    """Register XGBClassifier converter for skl2onnx with ZipMap disabled."""
    update_registered_converter(
        XGBClassifier,
        "XGBoostXGBClassifier",
        calculate_linear_classifier_output_shapes,
        convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )


def export_onnx_model(model: Any, output_path: Path) -> Path:
    """Convert fitted sklearn Pipeline to ONNX with explicit named inputs and zipmap=False."""
    _register_onnx_converters()

    initial_types: list[tuple[str, Any]] = []
    for col in NUMERIC_FEATURES:
        initial_types.append((col, FloatTensorType([None, 1])))
    for col in CATEGORICAL_FEATURES:
        initial_types.append((col, StringTensorType([None, 1])))

    classifier = model.named_steps["classifier"]
    orig_add_node = ModelComponentContainer.add_node

    def _patched_add_node(
        self: Any,
        op_type: str,
        inputs: Any,
        outputs: Any,
        op_domain: str = "",
        op_version: int = 1,
        name: str | None = None,
        **attrs: Any,
    ) -> Any:
        # onnxmltools 1.12 emits Python bools for nodes_missing_value_tracks_true,
        # which onnx 1.17+ rejects in AttributeProto.ints unless cast to int.
        if "nodes_missing_value_tracks_true" in attrs and attrs["nodes_missing_value_tracks_true"] is not None:
            attrs["nodes_missing_value_tracks_true"] = [
                int(x) for x in attrs["nodes_missing_value_tracks_true"]
            ]
        return orig_add_node(
            self,
            op_type,
            inputs,
            outputs,
            op_domain=op_domain,
            op_version=op_version,
            name=name,
            **attrs,
        )

    ModelComponentContainer.add_node = _patched_add_node  # type: ignore[method-assign]
    try:
        onnx_model = convert_sklearn(
            model,
            name="diabetes_risk_pipeline",
            initial_types=initial_types,
            target_opset={"": 15, "ai.onnx.ml": 3},
            options={id(classifier): {"zipmap": False}},
        )
    finally:
        ModelComponentContainer.add_node = orig_add_node  # type: ignore[method-assign]

    # Replace ai.onnx.ml.Scaler (float32) with exact float64 (Cast -> Sub -> Div -> Cast)
    # matching scikit-learn StandardScaler precision so XGBoost split boundaries never flip.
    scaler = model.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    mean_f64 = np.asarray(scaler.mean_, dtype=np.float64)
    scale_f64 = np.asarray(scaler.scale_, dtype=np.float64)

    new_nodes = []
    replaced = False
    for node in onnx_model.graph.node:
        if node.op_type == "Scaler" and not replaced:
            replaced = True
            inp_name = node.input[0]
            out_name = node.output[0]
            mean_init = helper.make_tensor(
                "scaler_mean_f64", TensorProto.DOUBLE, [len(mean_f64)], mean_f64.tolist()
            )
            scale_init = helper.make_tensor(
                "scaler_scale_f64", TensorProto.DOUBLE, [len(scale_f64)], scale_f64.tolist()
            )
            onnx_model.graph.initializer.extend([mean_init, scale_init])

            new_nodes.extend(
                [
                    helper.make_node("Cast", [inp_name], ["scaler_in_f64"], to=TensorProto.DOUBLE),
                    helper.make_node("Sub", ["scaler_in_f64", "scaler_mean_f64"], ["scaler_diff_f64"]),
                    helper.make_node("Div", ["scaler_diff_f64", "scaler_scale_f64"], ["scaler_out_f64"]),
                    helper.make_node("Cast", ["scaler_out_f64"], [out_name], to=TensorProto.FLOAT),
                ]
            )
        else:
            new_nodes.append(node)

    del onnx_model.graph.node[:]
    onnx_model.graph.node.extend(new_nodes)
    onnx.checker.check_model(onnx_model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())
    return output_path


def _build_presets(train_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build 3 realistic preset profiles (Low, Moderate, High) from training quantiles."""
    presets: list[dict[str, Any]] = []
    preset_meta = [
        ("Low", "Low Risk Profile", "Typical low-risk clinical & lifestyle baseline"),
        ("Moderate", "Borderline / Moderate Risk", "Elevated glycemic markers with moderate risk factors"),
        ("High", "High Risk Profile", "High glycemic & metabolic risk profile"),
    ]

    for cls, title, desc in preset_meta:
        sub = train_df[train_df[TARGET_COL] == cls]
        values: dict[str, Any] = {}
        for col in NUMERIC_FEATURES:
            med = float(sub[col].median())
            step = FEATURE_STEPS.get(col, 0.1)
            values[col] = round(round(med / step) * step, 2)
        for col in CATEGORICAL_FEATURES:
            mode_series = sub[col].dropna().astype(str).mode()
            values[col] = str(mode_series.iloc[0]) if not mode_series.empty else ""

        presets.append(
            {
                "id": cls.lower(),
                "label": title,
                "description": desc,
                "target_class": cls,
                "values": values,
            }
        )
    return presets


def build_feature_schema(train_df: pd.DataFrame) -> dict[str, Any]:
    """Build feature_schema.json describing all model inputs and presets."""
    ordered_features = [
        "age",
        "gender",
        "bmi",
        "waist_circumference_cm",
        "fasting_blood_sugar",
        "hba1c_level",
        "blood_pressure_systolic",
        "blood_pressure_diastolic",
        "family_history_diabetes",
        "physical_activity_level",
        "diet_type",
        "smoking_status",
        "alcohol_consumption",
        "hours_sleep_per_night",
        "stress_level",
        "city",
        "income_bracket",
    ]

    features_list: list[dict[str, Any]] = []
    for col in ordered_features:
        if col in NUMERIC_FEATURES:
            series = train_df[col].dropna()
            features_list.append(
                {
                    "name": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "type": "numeric",
                    "onnx_type": "float32",
                    "min": round(float(series.min()), 2),
                    "max": round(float(series.max()), 2),
                    "median": round(float(series.median()), 2),
                    "mean": round(float(series.mean()), 2),
                    "std": round(float(series.std(ddof=1)), 2),
                    "step": FEATURE_STEPS.get(col, 0.1),
                    "unit": FEATURE_UNITS.get(col),
                    "options": None,
                    "zero_invalid": col in ZERO_AS_MISSING_COLS,
                }
            )
        else:
            options = sorted(
                [o for o in train_df[col].dropna().astype(str).unique().tolist() if o != ""]
            )
            ftype = "binary" if len(options) == 2 else "categorical"
            mode_val = str(train_df[col].dropna().astype(str).mode().iloc[0])
            features_list.append(
                {
                    "name": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "type": ftype,
                    "onnx_type": "string",
                    "min": None,
                    "max": None,
                    "median": None,
                    "mean": None,
                    "std": None,
                    "step": None,
                    "unit": None,
                    "default": mode_val,
                    "options": options,
                    "zero_invalid": False,
                }
            )

    return {
        "schema_version": "1.0.0",
        "target": {
            "column": TARGET_COL,
            "classes": TARGET_CLASSES,
            "elevated_classes": ["Moderate", "High"],
        },
        "onnx_io": {
            "input_names": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            "output_label_name": "output_label",
            "output_probability_name": "output_probability",
            "output_probability_shape": [None, len(TARGET_CLASSES)],
        },
        "features": features_list,
        "presets": _build_presets(train_df),
    }


def export_all_artifacts(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Path]:
    """Generate and verify all 6 production artifacts in output_dir."""
    proc_dir = Path(processed_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. eda_summary.json
    eda_path = out_dir / "eda_summary.json"
    run_validation(data_path=RAW_DATA_PATH, output_path=eda_path)

    # 2. metrics.json, shap_summary.json, test_records.json
    run_evaluation(processed_dir=proc_dir, output_dir=out_dir)

    # 3. feature_schema.json
    train_df = pd.read_csv(proc_dir / "train.csv")
    schema_payload = build_feature_schema(train_df)
    schema_path = out_dir / "feature_schema.json"
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    # 4. model.onnx
    model = joblib.load(proc_dir / "best_model.joblib")
    onnx_path = export_onnx_model(model, out_dir / "model.onnx")

    return {
        "model.onnx": onnx_path,
        "feature_schema.json": schema_path,
        "metrics.json": out_dir / "metrics.json",
        "eda_summary.json": eda_path,
        "shap_summary.json": out_dir / "shap_summary.json",
        "test_records.json": out_dir / "test_records.json",
    }


def main() -> int:
    """CLI entrypoint for artifact export."""
    parser = argparse.ArgumentParser(description="Export ONNX model and JSON artifacts.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    paths = export_all_artifacts(processed_dir=args.processed_dir, output_dir=args.output_dir)
    print("=== Phase 3: Artifact Export Complete ===")
    for name, p in paths.items():
        size_kb = p.stat().st_size / 1024.0
        print(f"  - {name:22s}: {size_kb:8.2f} KB ({p})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
