import json

from datetime import datetime, timezone

from configs.config import PROJECT_ROOT


LOG_DIR = PROJECT_ROOT / "logs"

PREDICTION_LOG_PATH = LOG_DIR / "predictions.jsonl"


def log_prediction(
    input_data: dict,
    probability: float,
    prediction: int
) -> None:

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_data": input_data,
        "churn_probability": probability,
        "churn_prediction": prediction
    }

    with open(
        PREDICTION_LOG_PATH,
        mode="a",
        encoding="utf-8"
    ) as file:

        file.write(json.dumps(record) + "\n")