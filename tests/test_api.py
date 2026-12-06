from fastapi.testclient import TestClient

from app.main import app
from src.data.data_loader import load_data
from configs.config import THRESHOLD


def test_health():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}


def test_predict():

    customer = load_data().iloc[0].to_dict()

    customer.pop("customerID")
    customer.pop("Churn")

    with TestClient(app) as client:

        response = client.post("/predict", json=customer)

        assert response.status_code == 200

        result = response.json()

        assert "churn_probability" in result
        assert "churn_prediction" in result

        assert 0 <= result["churn_probability"] <= 1
        assert result["churn_prediction"] in [0, 1]

        assert result["churn_prediction"] == int(
            result["churn_probability"] >= THRESHOLD
        )


def test_invalid_input():

    with TestClient(app) as client:

        response = client.post(
            "/predict",
            json={"tenure": -10}
        )

        assert response.status_code == 422