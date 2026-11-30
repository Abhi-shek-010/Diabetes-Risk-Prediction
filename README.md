# Diabetes Risk Prediction System

End-to-end, schema-driven machine learning system for predicting diabetes risk, featuring reproducible Python data validation, training, calibration, and ONNX export (`src/`), paired with a static client-side inference web application (`web/`).

## Architecture Overview

1. **Data Profiling & Validation (`src/data_validation.py`)**: Validates `data/raw/diabetes_risk.csv` against expected schema, detects duplicates and biologically impossible values, and exports `web/public/artifacts/eda_summary.json`.
2. **Training, Calibration & ONNX Export (`src/`)**: Leakage-free `scikit-learn` pipeline, model comparison, calibration, SHAP explainability, and ONNX export (`web/public/artifacts/model.onnx`) for client-side inference. *(Upcoming phases)*
3. **Static Web App (`web/`)**: Client-side inference using `onnxruntime-web` (WASM) with schema-driven forms and interactive visualizations. *(Upcoming phases)*

## Repository Structure

```
├── data/
│   ├── raw/                 # Raw dataset (diabetes_risk.csv)
│   └── processed/           # Intermediate processed datasets (gitignored)
├── docs/
│   └── phases/              # Phase walkthroughs and testing reports
├── notebooks/               # Exploratory data analysis and prototyping
├── src/                     # Production Python modules
├── tests/                   # Pytest unit and integration tests
├── web/
│   └── public/artifacts/    # Exported JSON artifacts & ONNX model
├── requirements.txt
└── README.md
```

## Quickstart (Phase 1: Data Validation)

```bash
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt

# Run data validation and generate eda_summary.json
python -m src.data_validation

# Run unit tests
pytest -v
```
