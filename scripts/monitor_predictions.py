import pandas as pd

from src.utils.prediction_logger import PREDICTION_LOG_PATH


def load_predictions() -> pd.DataFrame:

    if not PREDICTION_LOG_PATH.is_file():

        raise FileNotFoundError(
            f"Prediction log not found: {PREDICTION_LOG_PATH}"
        )

    df = pd.read_json(
        PREDICTION_LOG_PATH,
        lines=True
    )

    return df


def summarize_predictions(df: pd.DataFrame) -> dict:

    total = len(df)

    churn_count = int(
        (df["churn_prediction"] == 1).sum()
    )

    non_churn_count = int(
        (df["churn_prediction"] == 0).sum()
    )

    summary = {
        "total_predictions": total,
        "churn_count": churn_count,
        "non_churn_count": non_churn_count,
        "predicted_churn_rate": churn_count / total,
        "average_churn_probability": df["churn_probability"].mean()
    }

    return summary


def summarize_inputs(df: pd.DataFrame) -> pd.DataFrame:

    inputs = pd.json_normalize(df["input_data"])

    return inputs.describe(include="all")


def main():

    df = load_predictions()

    if df.empty:
        print("No predictions available.")
        return

    summary = summarize_predictions(df)

    print("\n===== PREDICTION MONITORING =====")

    for name, value in summary.items():
        print(f"{name}: {value}")

    print("\n===== INPUT DATA STATISTICS =====")

    print(summarize_inputs(df))


if __name__ == "__main__":
    main()