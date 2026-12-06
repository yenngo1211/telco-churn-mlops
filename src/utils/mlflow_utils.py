import mlflow

from configs.config import (
    MLFLOW_DB_PATH,
    EXPERIMENT_NAME,
    MODEL_PATH
)


def setup_mlflow() -> None:

    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)


def log_parameters(params: dict) -> None:

    mlflow.log_params(params)


def log_metrics(metrics: dict) -> None:

    mlflow.log_metrics(metrics)


def log_model_artifact() -> None:

    mlflow.log_artifact(str(MODEL_PATH))