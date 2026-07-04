"""
Main orchestrator – executes the full retail demand forecasting pipeline:

  load → clean/merge → feature-engineer → EDA → rolling-origin backtest →
  final split (naive + LR + XGBoost + LightGBM) → per-family metrics →
  feature importance → prediction intervals → SHAP → persist model + metadata.
"""
import os
import gc
import sys
import json
import datetime as dt

import numpy as np
import pandas as pd

# Make `src` importable when run from the project root.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import config as C
from src.utils import setup_logger, reduce_mem_usage, log
from src.data_loader import load_data, display_basic_info
from src.preprocessing import (
    convert_dates, handle_missing_oil, preprocess_holidays, merge_datasets,
)
from src.feature_engineering import generate_features
from src.visualization import run_all_eda
from src.backtest import rolling_origin_backtest
from src.model_training import (
    time_series_split, seasonal_naive_predict,
    train_linear_regression, train_xgboost, train_lightgbm, feature_columns,
)
from src.evaluation import (
    evaluate_model, create_comparison_table, per_family_metrics,
    plot_feature_importance,
)
from src.intervals import train_quantile_models, predict_intervals
from src.explain import global_summary
from src.forecasting import plot_forecast_results, plot_residuals, save_artifacts


def main():
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    logger = setup_logger("retail_forecast", C.LOG_FILE)
    log(logger, "=" * 50)
    log(logger, "Starting Retail Demand Forecasting Pipeline")
    log(logger, "=" * 50)

    if not os.path.exists(os.path.join(C.DATA_DIR, "train.csv")):
        log(logger, f"Dataset not found in {C.DATA_DIR}/. Run: python data/download_data.py")
        sys.exit(1)

    # ── LOAD ─────────────────────────────────────────────────────────────
    log(logger, "\n[1] Loading data")
    train, stores, transactions, holidays, oil = load_data(C.DATA_DIR, logger)
    for df, name in zip([train, stores, transactions, holidays, oil],
                        ["Train", "Stores", "Transactions", "Holidays", "Oil"]):
        display_basic_info(df, name, logger)

    # ── CLEAN & MERGE → MASTER (pre-feature-engineering) ─────────────────
    log(logger, "\n[2] Cleaning & integration")
    train, transactions, holidays, oil = convert_dates(
        [train, transactions, holidays, oil], "date", logger)
    oil = handle_missing_oil(oil, logger)
    holidays = preprocess_holidays(holidays, logger)
    master = merge_datasets(train, stores, transactions, holidays, oil, logger)
    del train, stores, transactions, holidays, oil
    gc.collect()

    master = reduce_mem_usage(master, logger)
    # master_dataset = merged but NOT yet feature-engineered (as the README claims)
    master.to_parquet(f"{C.OUTPUT_DIR}/master_dataset.parquet", index=False)
    log(logger, f"  Saved {C.OUTPUT_DIR}/master_dataset.parquet {master.shape}")

    # ── FEATURE ENGINEERING → FEATURE dataset (genuinely different) ──────
    log(logger, "\n[3] Feature engineering")
    feat, encoders = generate_features(master, logger)
    del master
    gc.collect()
    feat = reduce_mem_usage(feat, logger)
    feat.to_parquet(f"{C.OUTPUT_DIR}/feature_engineered_dataset.parquet", index=False)
    log(logger, f"  Saved {C.OUTPUT_DIR}/feature_engineered_dataset.parquet {feat.shape}")

    # ── EDA ──────────────────────────────────────────────────────────────
    log(logger, "\n[4] Exploratory data analysis")
    run_all_eda(feat, logger)

    # ── ROLLING-ORIGIN BACKTEST (primary, honest evaluation) ─────────────
    log(logger, "\n[5] Rolling-origin backtest")
    _, backtest_summary = rolling_origin_backtest(feat, logger=logger)
    ml_summary = backtest_summary[backtest_summary["Model"] != "Seasonal_Naive"]
    best_model_name = ml_summary.iloc[0]["Model"]          # best ML by mean RMSE
    if backtest_summary.iloc[0]["Model"] == "Seasonal_Naive":
        log(logger, "  WARNING: Seasonal_Naive outperformed every ML model in the "
                    "backtest — the ML models add no value; investigate before deploying.")
    log(logger, f"\n  Best ML model by backtest mean RMSE: {best_model_name}")

    # ── FINAL SINGLE SPLIT (reported table, forecast plot, deployed model) ─
    log(logger, "\n[6] Final chronological split & training")
    sp = time_series_split(feat, test_days=C.TEST_DAYS, val_days=C.VAL_DAYS, logger=logger)
    Xtr, ytr = sp["X_train"], sp["y_train"]
    Xva, yva = sp["X_val"], sp["y_val"]
    Xte, yte = sp["X_test"], sp["y_test"]

    models, results, preds = {}, [], {}
    preds["Seasonal_Naive"] = seasonal_naive_predict(Xte)
    results.append(evaluate_model(yte, preds["Seasonal_Naive"], "Seasonal_Naive"))

    lr = train_linear_regression(Xtr, ytr, logger)
    preds["Linear_Regression"] = np.clip(lr.predict(Xte), 0, None)
    results.append(evaluate_model(yte, preds["Linear_Regression"], "Linear_Regression"))
    models["Linear_Regression"] = lr

    xgbm = train_xgboost(Xtr, ytr, Xva, yva, logger=logger)
    preds["XGBoost"] = np.clip(xgbm.predict(Xte), 0, None)
    results.append(evaluate_model(yte, preds["XGBoost"], "XGBoost"))
    models["XGBoost"] = xgbm

    lgbm = train_lightgbm(Xtr, ytr, Xva, yva, logger=logger)
    preds["LightGBM"] = np.clip(lgbm.predict(Xte), 0, None)
    results.append(evaluate_model(yte, preds["LightGBM"], "LightGBM"))
    models["LightGBM"] = lgbm

    comparison, best_single = create_comparison_table(results, logger=logger)
    best_preds = preds[best_model_name]
    best_model = models[best_model_name]

    # ── PER-FAMILY METRICS (pooled R² is misleading on its own) ──────────
    log(logger, "\n[7] Per-family metrics")
    fam_names = encoders["family"].inverse_transform(sp["test_family"].astype(int))
    per_family_metrics(yte, best_preds, fam_names, best_model_name, top_n=10, logger=logger)

    # ── FEATURE IMPORTANCE ───────────────────────────────────────────────
    log(logger, "\n[8] Feature importance")
    feat_names = feature_columns(feat)
    plot_feature_importance(xgbm, feat_names, "XGBoost", logger=logger)
    plot_feature_importance(lgbm, feat_names, "LightGBM", logger=logger)

    # ── PREDICTION INTERVALS (quantile LightGBM) ─────────────────────────
    log(logger, "\n[9] Prediction intervals")
    qmodels = train_quantile_models(Xtr, ytr, Xva, yva, logger=logger)
    q = predict_intervals(qmodels, Xte)
    p10, p50, p90 = q[:, 0], q[:, 1], q[:, 2]
    coverage = float(np.mean((yte.values >= p10) & (yte.values <= p90)))
    log(logger, f"  Empirical P10–P90 coverage on test: {coverage:.3f} (target ≈ 0.80)")

    # ── SHAP GLOBAL EXPLANATIONS ─────────────────────────────────────────
    log(logger, "\n[10] SHAP explanations")
    try:
        global_summary(best_model, Xte, logger=logger)
    except Exception as e:                    # SHAP must never break the pipeline
        log(logger, f"  SHAP step skipped ({type(e).__name__}: {e})")

    # ── FORECAST & RESIDUAL PLOTS ────────────────────────────────────────
    log(logger, "\n[11] Forecast & residual plots")
    plot_forecast_results(yte.values, best_preds, sp["test_dates"], best_model_name,
                          logger=logger, lower=p10, upper=p90)
    plot_residuals(yte.values, best_preds, best_model_name, logger=logger)

    # ── PERSIST MODELS + METADATA ────────────────────────────────────────
    log(logger, "\n[12] Persisting models & metadata")
    metadata = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "best_model": best_model_name,
        "selection_basis": "lowest mean RMSE across rolling-origin backtest",
        "backtest_summary": backtest_summary.to_dict(orient="records"),
        "single_split_metrics": comparison.to_dict(orient="records"),
        "p10_p90_coverage": round(coverage, 4),
        "feature_columns": feat_names,
        "quantiles": C.QUANTILES,
        "n_backtest_folds": C.N_SPLITS,
        "test_period": [str(pd.Timestamp(sp["test_dates"].min()).date()),
                        str(pd.Timestamp(sp["test_dates"].max()).date())],
    }
    save_artifacts(models, encoders, best_model_name, metadata,
                   quantile_models=qmodels, logger=logger)

    pred_df = pd.DataFrame({
        "Date": sp["test_dates"],
        "store_nbr": sp["test_store"],
        "family": fam_names,
        "Actual_Sales": yte.values,
        "Predicted_Sales": best_preds,
        "Pred_P10": p10, "Pred_P50": p50, "Pred_P90": p90,
    })
    pred_df.to_csv(f"{C.OUTPUT_DIR}/predictions.csv", index=False)
    pred_df.to_csv(f"{C.OUTPUT_DIR}/forecast.csv", index=False)
    log(logger, f"  Saved predictions.csv / forecast.csv {pred_df.shape}")

    log(logger, "\n" + "=" * 50)
    log(logger, "Pipeline completed successfully.")
    log(logger, f"Best model: {best_model_name} | test P10–P90 coverage: {coverage:.3f}")
    log(logger, "=" * 50)


if __name__ == "__main__":
    main()
