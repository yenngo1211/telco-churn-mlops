from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = (
    RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Artifact paths
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"

# MLflow configuration
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
EXPERIMENT_NAME = "Telco Churn - XGBoost"

# Training configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.3
# XGBoost best hyperparameters from Optuna
XGB_PARAMS = {
    "n_estimators": 532,
    "learning_rate": 0.132001373926169,
    "max_depth": 3,
    "subsample": 0.9486247510330976,
    "colsample_bytree": 0.5471762938833955,
    "min_child_weight": 2,
    "gamma": 2.5224643329239096,
    "reg_alpha": 1.5757681858038288,
    "reg_lambda": 4.872211245156153
}