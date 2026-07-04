"""
Model training – feature/target assembly, the chronological split, the
seasonal-naive baseline, and the three learners
(Linear Regression, XGBoost, LightGBM).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

from src.utils import log as _log
from src.config import (
    TARGET, NON_FEATURE_COLS, CATEGORICAL_COLS, SEASONAL_LAG,
    XGB_PARAMS, LGB_PARAMS, EARLY_STOPPING_ROUNDS,
)


# ── Feature/target assembly ──────────────────────────────────────────────
def feature_columns(df):
    """Model feature columns = everything except identifiers / target / the
    leaked contemporaneous columns listed in config.NON_FEATURE_COLS."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def split_xy(df):
    """Return (X, y) for modelling."""
    cols = feature_columns(df)
    return df[cols].copy(), df[TARGET].copy()


def time_series_split(df, target_col=TARGET, test_days=30, val_days=30, logger=None):
    """Chronological train / validation / test split (single reported split)."""
    _log(logger, f"Chronological split: val={val_days}d, test={test_days}d")
    df = df.sort_values("date").reset_index(drop=True)
    max_date = df["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    train = df[df["date"] < val_start]
    val = df[(df["date"] >= val_start) & (df["date"] < test_start)]
    test = df[df["date"] >= test_start]

    cols = feature_columns(df)
    out = dict(
        X_train=train[cols], y_train=train[target_col],
        X_val=val[cols], y_val=val[target_col],
        X_test=test[cols], y_test=test[target_col],
        test_dates=test["date"].values,
        test_family=test["family"].values,
        test_store=test["store_nbr"].values,
    )
    _log(logger, f"  Train : {train[cols].shape}  ({train['date'].min().date()} → {train['date'].max().date()})")
    _log(logger, f"  Val   : {val[cols].shape}  ({val['date'].min().date()} → {val['date'].max().date()})")
    _log(logger, f"  Test  : {test[cols].shape}  ({test['date'].min().date()} → {test['date'].max().date()})")
    return out


# ── Seasonal-naive baseline (mandatory reference) ────────────────────────
def seasonal_naive_predict(X):
    """Forecast = sales from ``SEASONAL_LAG`` days ago (same weekday last week).

    This is the honest reference every ML model must beat. It reads the
    already-engineered ``sales_lag_{SEASONAL_LAG}`` column; early-history gaps
    fall back to lag-1, then 0. Predictions are clipped at 0.
    """
    col = f"sales_lag_{SEASONAL_LAG}"
    pred = X[col].to_numpy(dtype="float64", copy=True)
    if "sales_lag_1" in X.columns:
        fallback = X["sales_lag_1"].to_numpy(dtype="float64")
        pred = np.where(np.isnan(pred), fallback, pred)
    pred = np.nan_to_num(pred, nan=0.0)
    return np.clip(pred, 0, None)


# ── Linear Regression (fixed one-hot gate + NaN imputation) ──────────────
def build_linear_regression(X_columns):
    """Linear Regression pipeline.

    Fix vs. the original: genuine categoricals (family=33, store_nbr=54, …) are
    ONE-HOT encoded regardless of cardinality instead of being scaled as if the
    label-encoded integers were magnitudes. Numerics are median-imputed (lag
    NaNs) then standardised. One-hot output stays sparse to keep memory sane.
    """
    cat_cols = [c for c in CATEGORICAL_COLS if c in X_columns]
    num_cols = [c for c in X_columns if c not in cat_cols]

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])


def train_linear_regression(X_train, y_train, logger=None):
    _log(logger, "Training Linear Regression (one-hot categoricals + imputed numerics)...")
    model = build_linear_regression(list(X_train.columns))
    model.fit(X_train, y_train)
    _log(logger, "  Linear Regression trained.")
    return model


# ── Gradient boosting (NaN-native, early stopping) ───────────────────────
def train_xgboost(X_train, y_train, X_val, y_val, params=None, logger=None):
    _log(logger, "Training XGBoost Regressor...")
    params = {**XGB_PARAMS, **(params or {})}
    model = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    _log(logger, f"  XGBoost trained. Best iteration: {model.best_iteration}")
    return model


def train_lightgbm(X_train, y_train, X_val, y_val, params=None, logger=None):
    _log(logger, "Training LightGBM Regressor...")
    params = {**LGB_PARAMS, **(params or {})}
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)], eval_metric="rmse",
        callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    _log(logger, f"  LightGBM trained. Best iteration: {model.best_iteration_}")
    return model
