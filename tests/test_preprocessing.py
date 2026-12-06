import pandas as pd

from src.features.preprocessing import clean_data


def test_clean_data():

    df = pd.DataFrame({
        "customerID": ["001", "002"],
        "tenure": [12, 24],
        "TotalCharges": ["120.5", " "],
        "Churn": ["Yes", "No"]
    })

    result = clean_data(df)

    assert "customerID" not in result.columns
    assert "Churn" not in result.columns
    assert pd.api.types.is_numeric_dtype(result["TotalCharges"])
    assert pd.isna(result["TotalCharges"].iloc[1])
    assert len(result) == len(df)