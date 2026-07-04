"""
Prediction intervals via quantile LightGBM.

A point forecast alone can't drive an inventory decision — you need "how
uncertain?". We train one LightGBM per quantile (P10 / P50 / P90) so every
forecast ships with a lower/median/upper band.
"""
import numpy as np
import lightgbm as lgb

from src.utils import log as _log
from src.config import LGB_PARAMS, QUANTILES, EARLY_STOPPING_ROUNDS


def train_quantile_models(X_train, y_train, X_val, y_val,
                          quantiles=QUANTILES, logger=None):
    """Train one LightGBM regressor per quantile. Returns {alpha: model}."""
    _log(logger, f"Training quantile LightGBM models for {quantiles}...")
    params = {k: v for k, v in LGB_PARAMS.items() if k not in ("verbosity",)}
    models = {}
    for a in quantiles:
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, verbosity=-1, **params)
        m.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)], eval_metric="quantile",
            callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        models[a] = m
        _log(logger, f"  q={a}: best_iteration={m.best_iteration_}")
    return models


def predict_intervals(models, X, quantiles=QUANTILES):
    """
    Return an (n_rows × n_quantiles) array of non-negative, monotonic quantile
    forecasts. Quantiles are sorted row-wise so the band never crosses.
    """
    preds = np.column_stack([np.clip(models[a].predict(X), 0, None) for a in quantiles])
    preds = np.sort(preds, axis=1)      # enforce P10 ≤ P50 ≤ P90
    return preds
