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
from src.features.preprocessing import clean_data
from src.models.train import train_model, save_model
from src.models.evaluate import evaluate_model

from src.utils.mlflow_utils import (
    setup_mlflow,
    log_parameters,
    log_metrics,
    log_model_artifact
)
from src.data.data_validation import validate_data

def main():

    # 1. Load data
    df = load_data()
    validate_data(df)
    # 2. Prepare features and target
    X = clean_data(df)

    y = df[TARGET_COLUMN].map({
        "Yes": 1,
        "No": 0
    })

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 4. Setup MLflow
    setup_mlflow()

    # 5. Start MLflow run
    with mlflow.start_run(run_name="XGBoost Pipeline") as run:

        # Log parameters
        params = {
            **XGB_PARAMS,
            "threshold": THRESHOLD,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": (
                (y_train == 0).sum() /
                (y_train == 1).sum()
            )
        }

        log_parameters(params)

        # Train model
        print("Training model...")

        pipeline = train_model(X_train, y_train)

        # Evaluate model
        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
            threshold=THRESHOLD
        )

        # Log metrics
        log_metrics(metrics)

        # Display metrics
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        # Save model locally
        save_model(pipeline)

        # Log model artifact to MLflow
        log_model_artifact()

        print(f"MLflow Run ID: {run.info.run_id}")

    print("Training completed successfully.")


if __name__ == "__main__":
    main()