from src.models.predict import load_model, predict
from src.data.data_loader import load_data
from configs.config import THRESHOLD


def test_load_model():

    pipeline = load_model()

    assert pipeline is not None
    assert hasattr(pipeline, "predict_proba")


def test_predict():

    # Arrange
    pipeline = load_model()
    data = load_data().head(5)

    # Act
    results = predict(pipeline, data)

    # Assert
    assert len(results) == len(data)

    assert "churn_probability" in results.columns
    assert "churn_prediction" in results.columns

    assert results["churn_probability"].between(0, 1).all()

    assert results["churn_prediction"].isin([0, 1]).all()

    expected = (
        results["churn_probability"] >= THRESHOLD
    ).astype(int)

    assert results["churn_prediction"].equals(expected)