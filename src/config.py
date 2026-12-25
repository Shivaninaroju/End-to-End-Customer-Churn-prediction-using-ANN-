"""Central configuration for paths, feature ordering, and inference defaults."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_PATH = DATA_DIR / "Churn_Modelling.csv"
MODEL_PATH = MODELS_DIR / "model.h5"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder_gender.pkl"
ONEHOT_ENCODER_PATH = MODELS_DIR / "onehot_encoder_geo.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

# Exact column order expected by models/scaler.pkl (feature_names_in_)
EXPECTED_FEATURE_COLUMNS: tuple[str, ...] = (
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_France",
    "Geography_Germany",
    "Geography_Spain",
)

CHURN_THRESHOLD: float = 0.5

# UI input bounds and defaults
CREDIT_SCORE_MIN = 300
CREDIT_SCORE_MAX = 900
CREDIT_SCORE_DEFAULT = 650

AGE_MIN = 18
AGE_MAX = 92
AGE_DEFAULT = 40

TENURE_MIN = 0
TENURE_MAX = 10
TENURE_DEFAULT = 3

PRODUCTS_MIN = 1
PRODUCTS_MAX = 4
PRODUCTS_DEFAULT = 2

BALANCE_MIN = 0.0
BALANCE_DEFAULT = 60000.0

SALARY_MIN = 0.0
SALARY_DEFAULT = 50000.0
