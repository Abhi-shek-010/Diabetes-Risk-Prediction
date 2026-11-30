"""Centralized configuration for the Diabetes Risk Prediction ML system."""

from pathlib import Path

# Repository paths
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "diabetes_risk.csv"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
ARTIFACTS_DIR: Path = ROOT_DIR / "web" / "public" / "artifacts"
MODELS_DIR: Path = ROOT_DIR / "models"
EDA_SUMMARY_PATH: Path = ARTIFACTS_DIR / "eda_summary.json"

# Reproducibility & splitting
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# Target specification (discovered from data/raw/diabetes_risk.csv)
TARGET_COL: str = "diabetes_risk"
TARGET_CLASSES: list[str] = ["Low", "Moderate", "High"]
TARGET_ORDINAL_MAP: dict[str, int] = {"Low": 0, "Moderate": 1, "High": 2}

# Feature & identifier columns
DROP_COLS: list[str] = ["patient_id"]

NUMERIC_FEATURES: list[str] = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "stress_level",
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "city",
    "family_history_diabetes",
    "physical_activity_level",
    "diet_type",
    "smoking_status",
    "alcohol_consumption",
    "income_bracket",
]

# Columns where 0 is biologically/physically impossible and indicates missingness
ZERO_AS_MISSING_COLS: list[str] = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]

# Plausible physiological bounds for anomaly detection
PHYSIOLOGICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (1.0, 120.0),
    "bmi": (10.0, 80.0),
    "hours_sleep_per_night": (0.5, 24.0),
    "stress_level": (1.0, 10.0),
    "fasting_blood_sugar": (30.0, 600.0),
    "hba1c_level": (3.0, 20.0),
    "blood_pressure_systolic": (50.0, 260.0),
    "blood_pressure_diastolic": (30.0, 160.0),
    "waist_circumference_cm": (40.0, 220.0),
}

# Default risk tier thresholds (placeholders to be calibrated/tuned in Phase 2)
RISK_TIER_THRESHOLDS: dict[str, float] = {
    "low_max": 0.33,
    "moderate_max": 0.66,
}
