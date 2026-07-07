"""
Shared pytest fixtures. Everything is built from a small **synthetic** panel so
the test-suite is hermetic — it never needs the Kaggle download.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def synthetic_frames():
    """Five raw frames mimicking the Kaggle schema: 3 stores × 2 families × 90 days."""
    rng = np.random.default_rng(0)
    stores_list = [1, 2, 3]
    families = ["GROCERY I", "BEVERAGES"]
    dates = pd.date_range("2016-01-01", periods=90, freq="D")

    rows = []
    _id = 0
    for s in stores_list:
        for fam in families:
            base = rng.integers(20, 200)
            for d in dates:
                sales = max(0.0, base + 10 * np.sin(d.dayofweek) + rng.normal(0, 5))
                rows.append((_id, d, s, fam, round(sales, 2), int(rng.integers(0, 30))))
                _id += 1
    train = pd.DataFrame(rows, columns=["id", "date", "store_nbr", "family", "sales", "onpromotion"])
    train["date"] = train["date"].astype(str)

    stores = pd.DataFrame({
        "store_nbr": stores_list,
        "city": ["Quito", "Quito", "Guayaquil"],
        "state": ["Pichincha", "Pichincha", "Guayas"],
        "type": ["A", "B", "C"],
        "cluster": [1, 2, 3],
    })
    txn = pd.DataFrame([
        (str(d.date()), s, int(rng.integers(500, 3000)))
        for s in stores_list for d in dates
    ], columns=["date", "store_nbr", "transactions"])
    holidays = pd.DataFrame({
        "date": ["2016-01-01", "2016-02-15"],
        "type": ["Holiday", "Holiday"],
        "locale": ["National", "Local"],
        "locale_name": ["Ecuador", "Quito"],
        "description": ["New Year", "Fiesta"],
        "transferred": [False, False],
    })
    oil = pd.DataFrame({
        "date": [str(d.date()) for d in dates],
        "dcoilwtico": 40 + np.cumsum(rng.normal(0, 0.5, len(dates))),
    })
    return dict(train=train, stores=stores, transactions=txn, holidays=holidays, oil=oil)


@pytest.fixture(scope="session")
def master_df(synthetic_frames):
    from src.data.preprocessing import (
        convert_dates, handle_missing_oil, preprocess_holidays, merge_datasets,
    )
    f = synthetic_frames
    train, txn, hol, oil = convert_dates(
        [f["train"].copy(), f["transactions"].copy(), f["holidays"].copy(), f["oil"].copy()])
    oil = handle_missing_oil(oil)
    hol = preprocess_holidays(hol)
    return merge_datasets(train, f["stores"].copy(), txn, hol, oil)


@pytest.fixture(scope="session")
def feature_bundle(master_df):
    """Return (feature_df, encoders, master_df)."""
    from src.features.feature_engineering import generate_features
    feat, encoders = generate_features(master_df.copy())
    return feat, encoders, master_df


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory, feature_bundle):
    """Train tiny models and persist all artefacts to a temp dir; return dir + master path."""
    import joblib, json
    from src.modeling.model_training import time_series_split, train_lightgbm
    from src.modeling.intervals import train_quantile_models
    from src.config import QUANTILES

    feat, encoders, master = feature_bundle
    model_dir = tmp_path_factory.mktemp("models")
    out_dir = tmp_path_factory.mktemp("outputs")
    master_path = os.path.join(out_dir, "master_dataset.parquet")
    master.to_parquet(master_path, index=False)

    sp = time_series_split(feat, test_days=14, val_days=14)
    lgbm = train_lightgbm(sp["X_train"], sp["y_train"], sp["X_val"], sp["y_val"])
    qmodels = train_quantile_models(sp["X_train"], sp["y_train"], sp["X_val"], sp["y_val"])

    joblib.dump(lgbm, os.path.join(model_dir, "best_model.pkl"))
    joblib.dump(encoders, os.path.join(model_dir, "label_encoders.pkl"))
    joblib.dump(qmodels, os.path.join(model_dir, "quantile_models.pkl"))
    with open(os.path.join(model_dir, "model_metadata.json"), "w") as fh:
        json.dump({"best_model": "LightGBM",
                   "feature_columns": list(sp["X_train"].columns),
                   "quantiles": QUANTILES, "p10_p90_coverage": 0.8,
                   "backtest_summary": []}, fh)
    return {"model_dir": str(model_dir), "master_path": master_path}
