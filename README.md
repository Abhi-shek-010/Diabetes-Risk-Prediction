# Diabetes Risk Prediction System

[![Train & Deploy to GitHub Pages](https://github.com/abhi-shek-010/diabetes-risk-prediction/actions/workflows/train-and-deploy.yml/badge.svg)](https://github.com/abhi-shek-010/diabetes-risk-prediction/actions/workflows/train-and-deploy.yml)
[![Live Demo](https://img.shields.io/badge/Live%20App-GitHub%20Pages-0d9488)](https://abhi-shek-010.github.io/diabetes-risk-prediction/)

An end-to-end, schema-driven machine learning and client-side clinical screening application for predicting diabetes risk (`Low`, `Moderate`, `High`). All model training, calibration, SHAP explainability, and ONNX export run reproducibly in GitHub Actions, while live patient inference executes **100% client-side in the browser** via `onnxruntime-web` (WebAssembly) — zero patient data ever leaves the user's device.

**Live Application:** [https://abhi-shek-010.github.io/diabetes-risk-prediction/](https://abhi-shek-010.github.io/diabetes-risk-prediction/)

---

## System Architecture

```mermaid
flowchart LR
    A["data/raw/diabetes_risk.csv\n(15,000 rows x 19 cols)"] --> B["GitHub Actions CI/CD\n(Python 3.11 + Node 20)"]
    B --> C["src/data_validation.py\n& src/train.py"]
    C --> D["src/evaluate.py\n& src/export_artifacts.py"]
    D --> E["web/public/artifacts/\nmodel.onnx + 5 JSONs"]
    E --> F["Vite Static Build\n(web/dist/ + ort/*.wasm)"]
    F --> G["GitHub Pages\n(/diabetes-risk-prediction/)"]
    G --> H["Browser ONNX Runtime Web\n(100% Client-Side WASM)"]
```

---

## Model Performance Summary (20% Holdout Test Set, $n = 3,000$)

Winning model: **`xgboost_default`** (`n_estimators=150`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.75`, `colsample_bytree=0.85`), selected over 7 candidates via 5-fold stratified CV.

| Evaluation Perspective | ROC-AUC | PR-AUC | Recall | Specificity | F2 Score | Brier Score | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Elevated-Risk Screening** (`Moderate + High` at thr `0.19`) | **0.9314** | **0.9095** | **94.08%** | 67.50% | **0.8666** | **0.1028** | **0.0126** |
| **Multiclass Macro** (`Low`, `Moderate`, `High`) | **0.9127** | **0.7942** | 72.25% | 87.29% | 0.7282 | 0.2883 | — |

Top SHAP drivers: `fasting_blood_sugar` (42.5%), `hba1c_level` (30.5%), `age` (11.2%), `bmi` (5.6%), `family_history_diabetes` (4.3%).

---

## Repository Structure

```text
├── .github/workflows/       # GitHub Actions CI (pr-checks.yml) & CD (train-and-deploy.yml)
├── data/
│   ├── raw/                 # Source dataset (diabetes_risk.csv)
│   └── processed/           # Stratified splits, best_model.joblib, training_summary.json (gitignored)
├── docs/phases/             # Phase 1–6 walkthroughs and implementation/testing reports
├── notebooks/               # Exploratory data analysis notebook
├── src/                     # Python ML pipeline (validation, preprocessing, training, evaluation, ONNX export)
├── tests/                   # Pytest suite (schema, zero-leakage, ONNX parity)
├── web/                     # React + Vite + Tailwind v4 + onnxruntime-web frontend
│   ├── public/artifacts/    # Exported model.onnx + 5 JSON artifacts
│   ├── public/ort/          # ONNX Runtime Web WASM binaries
│   └── src/                 # 5-tab SPA (Predictor, Performance, Records, Explorer, Model Card)
├── requirements.txt
└── README.md
```

---

## Local Development

### 1. Python ML Pipeline (Python 3.11)

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt

python -m src.data_validation
python -m src.train
python -m src.evaluate
python -m src.export_artifacts --output-dir web/public/artifacts
pytest tests/ -v
```

### 2. Static Web Application (Node.js 20+)

```bash
cd web
npm ci
npm run dev      # Start local dev server
npm run build    # Build production bundle into web/dist/
npm run preview  # Preview production bundle under /diabetes-risk-prediction/
```

---

## Enabling GitHub Pages Deployment

1. Push this repository to GitHub (`main` or `master` branch).
2. Open your repository on GitHub and go to **Settings → Pages**.
3. Under **Build and deployment → Source**, select **GitHub Actions**.
4. Trigger **Train ML Pipeline & Deploy to GitHub Pages** via a push or from the **Actions** tab (**Run workflow**).
5. Once the `deploy` job completes, the live app will be available at `https://<username>.github.io/diabetes-risk-prediction/`.

> **Medical Disclaimer:** This software is an educational and research screening demonstration only. It is not a certified medical device and must not be used for clinical diagnosis or treatment decisions.
