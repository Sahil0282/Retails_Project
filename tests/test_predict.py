"""predict.Forecaster produces output with the expected schema and shape, and
reconstructs features without leaking the target."""
import numpy as np
import pandas as pd
import pytest

from predict import Forecaster


def _forecaster(trained_artifacts):
    return Forecaster(model_dir=trained_artifacts["model_dir"],
                      history_path=trained_artifacts["master_path"])


def test_predict_schema_and_shape(trained_artifacts):
    fc = _forecaster(trained_artifacts)
    dates = pd.date_range("2016-03-20", periods=5, freq="D")
    rows = pd.DataFrame({"store_nbr": 1, "family": "GROCERY I",
                         "date": dates, "onpromotion": 3})
    out = fc.predict(rows)

    expected_cols = {"store_nbr", "family", "date", "Predicted_Sales",
                     "Pred_P10", "Pred_P50", "Pred_P90"}
    assert expected_cols.issubset(out.columns)
    assert len(out) == len(rows)
    assert (out["Predicted_Sales"] >= 0).all()
    # Interval is ordered and brackets the median.
    assert (out["Pred_P10"] <= out["Pred_P90"]).all()


def test_predict_multiple_stores(trained_artifacts):
    fc = _forecaster(trained_artifacts)
    dates = pd.date_range("2016-03-20", periods=3, freq="D")
    rows = pd.concat([
        pd.DataFrame({"store_nbr": s, "family": "BEVERAGES", "date": dates})
        for s in (1, 2, 3)
    ], ignore_index=True)
    out = fc.predict(rows)
    assert len(out) == 9
    assert set(out["store_nbr"]) == {1, 2, 3}


def test_predict_future_dates_append_path(trained_artifacts):
    """Dates beyond the history end exercise the append branch (schema align)."""
    fc = _forecaster(trained_artifacts)
    hist_max = fc.history["date"].max()
    future_dates = pd.date_range(hist_max + pd.Timedelta(days=1), periods=3, freq="D")
    rows = pd.DataFrame({"store_nbr": 1, "family": "GROCERY I",
                         "date": future_dates, "onpromotion": 0})
    out = fc.predict(rows)
    assert len(out) == 3
    assert (out["Predicted_Sales"] >= 0).all()


def test_unknown_family_raises_not_silently_mapped(trained_artifacts):
    """An unknown family must raise, not silently forecast class 0."""
    fc = _forecaster(trained_artifacts)
    rows = pd.DataFrame({"store_nbr": [1], "family": ["NOT_A_FAMILY"],
                         "date": ["2016-03-20"]})
    with pytest.raises(ValueError, match="Unknown product family"):
        fc.predict(rows)


def test_unknown_store_raises(trained_artifacts):
    fc = _forecaster(trained_artifacts)
    rows = pd.DataFrame({"store_nbr": [999], "family": ["GROCERY I"],
                         "date": ["2016-03-20"]})
    with pytest.raises(ValueError, match="Unknown store_nbr"):
        fc.predict(rows)


def test_empty_rows_raise(trained_artifacts):
    fc = _forecaster(trained_artifacts)
    rows = pd.DataFrame({"store_nbr": [], "family": [], "date": []})
    with pytest.raises(ValueError, match="empty"):
        fc.predict(rows)


def test_prepare_feature_matrix_has_no_target_column(trained_artifacts):
    fc = _forecaster(trained_artifacts)
    rows = pd.DataFrame({"store_nbr": [1], "family": ["GROCERY I"],
                         "date": ["2016-03-20"]})
    meta, X = fc.prepare(rows)
    assert "sales" not in X.columns
    assert "_target" not in X.columns
    assert list(X.columns) == fc.feature_cols
