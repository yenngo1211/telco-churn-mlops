import mlflow

from sklearn.model_selection import train_test_split

from configs.config import (
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    THRESHOLD,
    XGB_PARAMS
)

from src.data.data_loader import load_data
from src.data.data_validation import validate_data
from src.features.preprocessing import clean_data

from src.models.train import train_model, save_model
from src.models.predict import load_model
from src.models.evaluate import evaluate_model

from src.utils.mlflow_utils import (
    setup_mlflow,
    log_parameters,
    log_metrics,
    log_model_artifact
)


def should_replace_model(
    old_metrics: dict,
    new_metrics: dict
) -> bool:

    return (
        new_metrics["recall"] >= old_metrics["recall"]
        and
        new_metrics["f1"] > old_metrics["f1"]
    )


def main():

    # 1. Load and validate data
    df = load_data()

    validate_data(df)

    # 2. Prepare features and target
    X = clean_data(df)

    y = df[TARGET_COLUMN].map({
        "Yes": 1,
        "No": 0
    })

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 4. Load current model
    old_model = load_model()

    # 5. Setup MLflow
    setup_mlflow()

    with mlflow.start_run(run_name="Retraining Pipeline"):

        log_parameters({
            **XGB_PARAMS,
            "threshold": THRESHOLD,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE
        })

        # 6. Evaluate current model
        print("\nEvaluating current model...")

        old_metrics = evaluate_model(
            old_model,
            X_test,
            y_test
        )

        # 7. Train candidate model
        print("\nTraining candidate model...")

        new_model = train_model(X_train, y_train)

        # 8. Evaluate candidate model
        new_metrics = evaluate_model(
            new_model,
            X_test,
            y_test
        )

        # 9. Log both models' metrics
        log_metrics({
            f"old_{name}": value
            for name, value in old_metrics.items()
        })

        log_metrics({
            f"new_{name}": value
            for name, value in new_metrics.items()
        })

        # 10. Model Quality Gate
        if should_replace_model(
            old_metrics,
            new_metrics
        ):

            save_model(new_model)

            log_model_artifact()

            mlflow.set_tag(
                "deployment_decision",
                "accepted"
            )

            print("New model accepted.")

        else:

            mlflow.set_tag(
                "deployment_decision",
                "rejected"
            )

            print("New model rejected.")
            print("Keeping current model.")


if __name__ == "__main__":
    main()