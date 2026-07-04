"""
Main orchestrator script – executes the full retail demand forecasting pipeline.
"""
import os
import gc
import sys
import pandas as pd
import numpy as np

# Add src to Python path if running from another dir
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import setup_logger, reduce_mem_usage
from src.data_loader import load_data, display_basic_info
from src.preprocessing import convert_dates, handle_missing_oil, preprocess_holidays, merge_datasets
from src.feature_engineering import generate_features
from src.visualization import run_all_eda
from src.model_training import time_series_split, train_linear_regression, train_xgboost, train_lightgbm
from src.evaluation import evaluate_model, create_comparison_table, plot_feature_importance
from src.forecasting import plot_forecast_results, plot_residuals, save_models


def main():
    os.makedirs('outputs', exist_ok=True)
    logger = setup_logger('retail_forecast', 'outputs/retail_forecast.log')
    logger.info("==================================================")
    logger.info("Starting Retail Demand Forecasting Pipeline")
    logger.info("==================================================")

    data_dir = '.'
    if not os.path.exists(os.path.join(data_dir, 'train.csv')):
        logger.error("Dataset not found in root directory!")
        sys.exit(1)

    # ──────────────────────────────────────────────────────────────────
    # STEP 1 & 2: LOAD DATA
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 1 & 2] Loading Data")
    train, stores, transactions, holidays, oil = load_data(data_dir, logger)

    for df, name in zip([train, stores, transactions, holidays, oil],
                        ['Train', 'Stores', 'Transactions', 'Holidays', 'Oil']):
        display_basic_info(df, name, logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 3 & 4: DATA CLEANING & INTEGRATION
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 3 & 4] Data Cleaning & Integration")
    dfs_w_dates = convert_dates([train, transactions, holidays, oil], 'date', logger)
    train, transactions, holidays, oil = dfs_w_dates
    
    oil = handle_missing_oil(oil, logger)
    holidays = preprocess_holidays(holidays, logger)

    master = merge_datasets(train, stores, transactions, holidays, oil, logger)

    # Free memory
    del train, stores, transactions, holidays, oil
    gc.collect()

    master = reduce_mem_usage(master, logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 5 & 6: FEATURE ENGINEERING & ENCODING
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 5 & 6] Feature Engineering & Encoding")
    master, encoders = generate_features(master, logger)
    master = reduce_mem_usage(master, logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 7: EXPORT MASTER & FEATURE ENGINEERED
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 7] Exporting Datasets")
    master.to_csv('outputs/master_dataset.csv', index=False, chunksize=100000)
    master.to_csv('outputs/feature_engineered_dataset.csv', index=False, chunksize=100000)
    logger.info("  Saved master_dataset.csv and feature_engineered_dataset.csv")

    # ──────────────────────────────────────────────────────────────────
    # STEP 8: EXPLORATORY DATA ANALYSIS
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 8] Exploratory Data Analysis")
    run_all_eda(master, logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 9 & 10: TIME SERIES SPLIT
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 9 & 10] Time Series Split")
    # 30 days for validation (early stopping), 30 days for final testing
    X_train, y_train, X_val, y_val, X_test, y_test, test_dates = time_series_split(
        master, target_col='sales', test_days=30, val_days=30, logger=logger
    )

    del master
    gc.collect()

    models_dict = {}
    results = []
    best_preds = None

    # ──────────────────────────────────────────────────────────────────
    # STEP 11: MODEL 1 - LINEAR REGRESSION
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 11] Model 1: Linear Regression")
    lr_model = train_linear_regression(X_train, y_train, logger)
    lr_preds = np.clip(lr_model.predict(X_test), 0, None)  # Sales cannot be negative
    results.append(evaluate_model(y_test, lr_preds, 'Linear_Regression'))
    models_dict['Linear_Regression'] = lr_model

    # ──────────────────────────────────────────────────────────────────
    # STEP 12: MODEL 2 - XGBOOST
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 12] Model 2: XGBoost")
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val, logger)
    xgb_preds = np.clip(xgb_model.predict(X_test), 0, None)
    results.append(evaluate_model(y_test, xgb_preds, 'XGBoost'))
    models_dict['XGBoost'] = xgb_model

    # ──────────────────────────────────────────────────────────────────
    # STEP 13: MODEL 3 - LIGHTGBM
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 13] Model 3: LightGBM")
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val, logger)
    lgb_preds = np.clip(lgb_model.predict(X_test), 0, None)
    results.append(evaluate_model(y_test, lgb_preds, 'LightGBM'))
    models_dict['LightGBM'] = lgb_model

    # ──────────────────────────────────────────────────────────────────
    # STEP 14: MODEL COMPARISON
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 14] Model Comparison")
    df_comp, best_model_name = create_comparison_table(results, logger=logger)
    
    if best_model_name == 'XGBoost':
        best_preds = xgb_preds
    elif best_model_name == 'LightGBM':
        best_preds = lgb_preds
    else:
        best_preds = lr_preds

    # ──────────────────────────────────────────────────────────────────
    # STEP 15: FEATURE IMPORTANCE
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 15] Feature Importance")
    feature_names = X_train.columns.tolist()
    plot_feature_importance(xgb_model, feature_names, 'XGBoost', logger=logger)
    plot_feature_importance(lgb_model, feature_names, 'LightGBM', logger=logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 16: FORECAST VISUALIZATION
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 16] Forecast Visualization")
    plot_forecast_results(y_test.values, best_preds, test_dates, best_model_name, logger=logger)
    plot_residuals(y_test.values, best_preds, best_model_name, logger=logger)

    # ──────────────────────────────────────────────────────────────────
    # STEP 17 & 18: EXPORT MODELS & PREDICTIONS
    # ──────────────────────────────────────────────────────────────────
    logger.info("\n[STEP 17 & 18] Exporting Models and Predictions")
    save_models(models_dict, encoders, best_model_name, logger=logger)

    pred_df = pd.DataFrame({
        'Date': test_dates,
        'Actual_Sales': y_test.values,
        'Predicted_Sales': best_preds
    })
    pred_df.to_csv('outputs/predictions.csv', index=False)
    pred_df.to_csv('outputs/forecast.csv', index=False)

    logger.info("\n==================================================")
    logger.info("Pipeline Execution Completed Successfully! OK")
    logger.info("==================================================")


if __name__ == '__main__':
    main()
