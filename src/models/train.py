import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from configs.config import RANDOM_STATE, MODEL_PATH, XGB_PARAMS
from src.features.preprocessing import build_preprocessor


def build_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:

    preprocessor = build_preprocessor(X_train)

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    model = XGBClassifier(
        **XGB_PARAMS,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:

    pipeline = build_model(X_train, y_train)

    pipeline.fit(X_train, y_train)

    return pipeline


def save_model(pipeline: Pipeline) -> None:

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")