import pandas as pd
import joblib

from sklearn.pipeline import Pipeline

from configs.config import MODEL_PATH, THRESHOLD
from src.features.preprocessing import clean_data


def load_model() -> Pipeline:

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    pipeline = joblib.load(MODEL_PATH)

    return pipeline


def predict(
    pipeline: Pipeline,
    data: pd.DataFrame,
    threshold: float = THRESHOLD
) -> pd.DataFrame:

    X = clean_data(data)

    probabilities = pipeline.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "churn_probability": probabilities,
        "churn_prediction": predictions
    })

    return results