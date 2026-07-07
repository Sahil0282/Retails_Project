"""
Rolling-origin (walk-forward) cross-validation.

Replaces the single 30-day split with several contiguous forecast windows so
every model is judged on mean ± std across folds — a far more honest estimate
of forecasting skill than one lucky/unlucky month. The seasonal-naive baseline
is scored on exactly the same folds so its value-add is directly comparable.
"""
import gc
import numpy as np
import pandas as pd

from src.utils import log as _log
from src.config import (
    TARGET, N_SPLITS, FOLD_HORIZON_DAYS, VAL_DAYS, OUTPUT_DIR,
)
from src.modeling.model_training import (
    feature_columns, seasonal_naive_predict,
    train_linear_regression, train_xgboost, train_lightgbm,
)
from src.modeling.evaluation import compute_metrics


def _fold_windows(dates, n_splits, horizon, val_days):
    """Yield (train_end/val/test) date boundaries for each walk-forward fold."""
    max_date = pd.Timestamp(dates.max())
    for k in range(n_splits):
        test_start = max_date - pd.Timedelta(days=(n_splits - k) * horizon - 1)
        test_end = max_date - pd.Timedelta(days=(n_splits - 1 - k) * horizon)
        val_start = test_start - pd.Timedelta(days=val_days)
        yield k, val_start, test_start, test_end


def rolling_origin_backtest(df, n_splits=N_SPLITS, horizon=FOLD_HORIZON_DAYS,
                            val_days=VAL_DAYS, logger=None):
    """
    Walk-forward backtest of naive / LR / XGBoost / LightGBM.

    Returns ``(folds_df, summary_df)`` where ``summary_df`` holds mean ± std of
    each metric per model across folds. Both are also written to ``outputs/``.
    """
    _log(logger, f"\n{'='*60}\nROLLING-ORIGIN BACKTEST ({n_splits} folds × {horizon}d)\n{'='*60}")
    df = df.sort_values("date").reset_index(drop=True)
    cols = feature_columns(df)
    records = []

    for k, val_start, test_start, test_end in _fold_windows(df["date"], n_splits, horizon, val_days):
        tr = df[df["date"] < val_start]
        va = df[(df["date"] >= val_start) & (df["date"] < test_start)]
        te = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
        if len(tr) == 0 or len(te) == 0:
            _log(logger, f"  Fold {k}: insufficient data, skipping.")
            continue

        Xtr, ytr = tr[cols], tr[TARGET]
        Xva, yva = va[cols], va[TARGET]
        Xte, yte = te[cols], te[TARGET]
        _log(logger, f"\n  Fold {k}: train≤{val_start.date()} | test {test_start.date()}→{test_end.date()} "
                     f"(train={len(tr):,}, test={len(te):,})")

        preds = {"Seasonal_Naive": seasonal_naive_predict(Xte)}

        lr = train_linear_regression(Xtr, ytr, logger=None)
        preds["Linear_Regression"] = np.clip(lr.predict(Xte), 0, None)

        xgbm = train_xgboost(Xtr, ytr, Xva, yva, logger=None)
        preds["XGBoost"] = np.clip(xgbm.predict(Xte), 0, None)

        lgbm = train_lightgbm(Xtr, ytr, Xva, yva, logger=None)
        preds["LightGBM"] = np.clip(lgbm.predict(Xte), 0, None)

        for name, yhat in preds.items():
            m = compute_metrics(yte, yhat)
            records.append({"fold": k, "Model": name,
                            "test_start": test_start.date(), "test_end": test_end.date(),
                            **{key: round(val, 4) for key, val in m.items()}})
            _log(logger, f"    {name:<18} RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  R2={m['R2']:.4f}")

        del lr, xgbm, lgbm, preds
        gc.collect()

    folds_df = pd.DataFrame(records)
    summary_df = _summarise(folds_df)

    folds_df.to_csv(f"{OUTPUT_DIR}/backtest_folds.csv", index=False)
    summary_df.to_csv(f"{OUTPUT_DIR}/backtest_metrics.csv", index=False)
    _log(logger, "\n" + "=" * 60 + "\nBACKTEST SUMMARY (mean ± std across folds)\n" + "=" * 60)
    _log(logger, "\n" + summary_df.to_string(index=False))
    return folds_df, summary_df


def _summarise(folds_df):
    """Aggregate fold metrics into mean ± std per model, ordered by RMSE."""
    if folds_df.empty:
        return folds_df
    metrics = ["MAE", "RMSE", "MAPE", "R2"]
    g = folds_df.groupby("Model")[metrics].agg(["mean", "std"])
    rows = []
    for model, r in g.iterrows():
        row = {"Model": model, "n_folds": int((folds_df["Model"] == model).sum())}
        for met in metrics:
            mean, std = r[(met, "mean")], r[(met, "std")]
            row[f"{met}_mean"] = round(float(mean), 4)
            row[f"{met}_std"] = round(float(0.0 if pd.isna(std) else std), 4)
            row[f"{met}"] = f"{mean:.3f} ± {0.0 if pd.isna(std) else std:.3f}"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("RMSE_mean").reset_index(drop=True)
