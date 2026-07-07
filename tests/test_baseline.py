"""The seasonal-naive baseline must exactly return sales from SEASONAL_LAG days
ago, clip negatives, and fall back gracefully when history is missing."""
import numpy as np
import pandas as pd

from src.modeling.model_training import seasonal_naive_predict
from src.config import SEASONAL_LAG


def test_naive_returns_seasonal_lag():
    X = pd.DataFrame({
        f"sales_lag_{SEASONAL_LAG}": [10.0, 25.0, 0.0, 7.0],
        "sales_lag_1": [1.0, 2.0, 3.0, 4.0],
    })
    pred = seasonal_naive_predict(X)
    assert np.allclose(pred, [10.0, 25.0, 0.0, 7.0])


def test_naive_falls_back_to_lag1_then_zero():
    X = pd.DataFrame({
        f"sales_lag_{SEASONAL_LAG}": [np.nan, np.nan],
        "sales_lag_1": [5.0, np.nan],
    })
    pred = seasonal_naive_predict(X)
    assert np.allclose(pred, [5.0, 0.0])


def test_naive_is_non_negative():
    X = pd.DataFrame({
        f"sales_lag_{SEASONAL_LAG}": [-3.0, 4.0],
        "sales_lag_1": [0.0, 0.0],
    })
    assert (seasonal_naive_predict(X) >= 0).all()
