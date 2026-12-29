import pandas as pd

from src.features.build_features import (
    prepare_features,
    build_preprocessor
)

def test_prepare_features():

    df = pd.DataFrame({
        "customerID": ["C001", "C002"],
        "tenure": [12, 24],
        "Contract": ["Month-to-month", "One year"],
        "Churn": ["No", "Yes"]
    })

    X, y = prepare_features(df)

    assert "Churn" not in X.columns
    assert "customerID" not in X.columns
    assert y.tolist() == [0, 1]

def test_build_preprocessor():

    X = pd.DataFrame({
        "tenure": [12, 24, 36],
        "MonthlyCharges": [50.0, 60.0, 70.0],
        "Contract": ["Monthly", "Yearly", "Monthly"]
    })

    preprocessor = build_preprocessor(X)

    transformed_data = preprocessor.fit_transform(X)

    assert transformed_data.shape[0] == 3
    assert transformed_data.shape[1] > 0

def test_invalid_churn_values():

    df = pd.DataFrame({
        "customerID": ["C001", "C002"],
        "tenure": [12, 24],
        "Churn": ["No", "Maybe"]
    })

    import pytest

    with pytest.raises(ValueError):
        prepare_features(df)    