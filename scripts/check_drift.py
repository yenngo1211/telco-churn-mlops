import pandas as pd

from src.data.data_loader import load_data
from src.features.preprocessing import clean_data
from src.utils.drift_detector import detect_drift

from scripts.monitor_predictions import load_predictions


def main():

    # 1. Load reference data
    reference = clean_data(load_data())

    # 2. Load production predictions
    logs = load_predictions()

    if len(logs) < 30:

        print("Not enough predictions for drift detection.")
        print(f"Current predictions: {len(logs)}")
        print("Minimum required: 30")

        return

    # 3. Extract input features
    current = pd.json_normalize(logs["input_data"])

    # 4. Apply the same cleaning
    current = clean_data(current)

    # 5. Check missing features
    missing_columns = set(reference.columns) - set(current.columns)

    if missing_columns:

        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    current = current[reference.columns]

    # 6. Detect drift
    report = detect_drift(
        reference=reference,
        current=current,
        alpha=0.05
    )

    # 7. Summarize results
    drift_count = int(
        (report["drift_detected"] == True).sum()
    )

    tested_count = report["drift_detected"].notna().sum()

    print("\n===== DATA DRIFT REPORT =====")

    print(report.to_string(index=False))

    print("\n===== SUMMARY =====")

    print(f"Reference samples: {len(reference)}")
    print(f"Current samples: {len(current)}")
    print(f"Total features: {len(report)}")
    print(f"Tested features: {tested_count}")
    print(f"Drifted features: {drift_count}")

    if tested_count == 0:

        print("Insufficient data for drift detection.")

    elif drift_count > 0:

        print("WARNING: Data drift detected!")

    else:

        print("No significant drift detected.")


if __name__ == "__main__":
    main()