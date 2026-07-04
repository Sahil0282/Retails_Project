"""
Model training – chronological split and training for
Linear Regression (with ColumnTransformer), XGBoost, and LightGBM.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb


def time_series_split(df, target_col='sales', test_days=30, val_days=30, logger=None):
    """
    Chronological split into train / validation / test.
    Returns X_train, y_train, X_val, y_val, X_test, y_test
    and also test_dates for forecast plotting.
    """
    _log(logger, f"Chronological split: val={val_days}d, test={test_days}d")

    df = df.sort_values('date').reset_index(drop=True)
    max_date = df['date'].max()

    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    train = df[df['date'] < val_start].copy()
    val = df[(df['date'] >= val_start) & (df['date'] < test_start)].copy()
    test = df[df['date'] >= test_start].copy()

    # Save test dates for later plotting
    test_dates = test['date'].values

    # Drop non-feature columns
    cols_to_drop = [c for c in ['date', 'id'] if c in df.columns]

    X_train = train.drop(columns=[target_col] + cols_to_drop)
    y_train = train[target_col]

    X_val = val.drop(columns=[target_col] + cols_to_drop)
    y_val = val[target_col]

    X_test = test.drop(columns=[target_col] + cols_to_drop)
    y_test = test[target_col]

    _log(logger, f"  Train : {X_train.shape}  ({train['date'].min().date()} → {train['date'].max().date()})")
    _log(logger, f"  Val   : {X_val.shape}  ({val['date'].min().date()} → {val['date'].max().date()})")
    _log(logger, f"  Test  : {X_test.shape}  ({test['date'].min().date()} → {test['date'].max().date()})")

    return X_train, y_train, X_val, y_val, X_test, y_test, test_dates


def train_linear_regression(X_train, y_train, logger=None):
    """
    Train Linear Regression using ColumnTransformer:
      - OneHotEncoder for low-cardinality categoricals
      - StandardScaler for numeric features
    """
    _log(logger, "Training Linear Regression (with ColumnTransformer)...")

    # Identify categorical-like columns (label-encoded ints with low cardinality)
    cat_cols = [c for c in X_train.columns
                if X_train[c].nunique() <= 30 and c not in ['year']]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ],
        remainder='passthrough',
    )

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression()),
    ])

    model.fit(X_train, y_train)
    _log(logger, "  Linear Regression trained. ✓")
    return model


def train_xgboost(X_train, y_train, X_val, y_val, logger=None):
    """Train XGBoost with tuned hyperparameters and early stopping."""
    _log(logger, "Training XGBoost Regressor...")

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        tree_method='hist',
        early_stopping_rounds=20,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    _log(logger, f"  XGBoost trained. Best iteration: {model.best_iteration}")
    return model


def train_lightgbm(X_train, y_train, X_val, y_val, logger=None):
    """Train LightGBM with tuned hyperparameters and early stopping."""
    _log(logger, "Training LightGBM Regressor...")

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        force_col_wise=True,
        verbosity=-1,
    )

    callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False)]
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=callbacks,
    )

    _log(logger, f"  LightGBM trained. Best iteration: {model.best_iteration_}")
    return model


def _log(logger, msg):
    if logger:
        logger.info(msg)
    else:
        print(msg)
