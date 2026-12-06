import pandas as pd

from configs.config import PROJECT_ROOT, TARGET_COLUMN

from src.data.data_loader import load_data
from src.data.data_validation import validate_data
from src.features.preprocessing import clean_data
from src.utils.drift_detector import detect_drift
from src.utils.prediction_logger import PREDICTION_LOG_PATH

from scripts.monitor_predictions import load_predictions


MIN_PREDICTIONS = 100
MIN_NEW_SAMPLES = 100
DRIFT_THRESHOLD = 0.30

NEW_DATA_PATH = (
    PROJECT_ROOT / "data" / "external" / "new_customers.csv"
)


def should_retrain(report: pd.DataFrame) -> bool:

    tested = report["drift_detected"].dropna()

    if tested.empty:
        return False

    drift_ratio = tested.eq(True).mean()

    print(f"Drift ratio: {drift_ratio:.2%}")

    return bool(drift_ratio >= DRIFT_THRESHOLD)


def check_new_data() -> bool:

    if not NEW_DATA_PATH.is_file():
        print("No new labeled dataset available.")
        return False

    new_data = pd.read_csv(NEW_DATA_PATH)

    if len(new_data) < MIN_NEW_SAMPLES:
        print("Not enough new training samples.")
        return False

    if TARGET_COLUMN not in new_data.columns:
        print("Target column is missing.")
        return False

    validate_data(new_data)

    print("New dataset passed basic validation.")

    return True


def main():

    # 1. Check prediction logs
    if not PREDICTION_LOG_PATH.is_file():
        print("No prediction logs available.")
        return

    logs = load_predictions()

    if len(logs) < MIN_PREDICTIONS:

        print(f"Current predictions: {len(logs)}")
        print(f"Required predictions: {MIN_PREDICTIONS}")

        return

    # 2. Prepare reference and current data
    reference = clean_data(load_data())

    current = pd.json_normalize(logs["input_data"])

    current = clean_data(current)

    # 3. Check features
    missing = set(reference.columns) - set(current.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    current = current[reference.columns]

    # 4. Detect drift
    report = detect_drift(reference, current)

    print(report.to_string(index=False))

    # 5. Check retraining conditions
    if not should_retrain(report):

        print("Continue monitoring.")
        return

    print("Significant data drift detected.")

    # 6. Check new labeled data
    if not check_new_data():

        print("Retraining postponed.")
        return

    print("Retraining review required.")
    print("New labeled data is available.")
    print("Review data before training a candidate model.")


if __name__ == "__main__":
    main()