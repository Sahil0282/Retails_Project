# AI-Based Smart Retail Product Demand Forecasting

## Project Overview
This project predicts future retail product demand using machine learning by integrating multiple data sources including historical sales, promotions, store information, transactions, holiday events, oil prices, and seasonal calendar features. It is built as a complete, production-quality, research-quality machine learning project.

## Folder Structure
```
RetailDemandForecasting/
│
├── data/                    # Processed data will be saved here (source data in root)
├── notebooks/               # For exploratory Jupyter notebooks
├── src/                     # Source code modules
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── visualization.py
│   ├── model_training.py
│   ├── evaluation.py
│   ├── forecasting.py
│   └── utils.py
├── models/                  # Saved models (.pkl)
├── outputs/                 # Output CSVs (predictions, master dataset)
│   └── figures/             # Generated EDA and Evaluation plots
├── reports/                 # Research reports in markdown format
├── dashboard/               # Power BI suggestions and instructions
├── requirements.txt         # Project dependencies
├── main.py                  # Orchestrator script to run the full pipeline
└── README.md                # This file
```

## Installation
1. Ensure you have Python 3.8+ installed.
2. Clone or download this project.
3. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Execution Steps
To run the entire pipeline from start to finish:
```bash
python main.py
```

This will automatically:
1. Load all datasets (`train`, `stores`, `transactions`, `holidays_events`, `oil`).
2. Clean and integrate data (handling interpolations and transferred holidays intelligently).
3. Engineer robust features (lags, rolling means, rolling standard deviations, holiday strength, and promotion bins).
4. Apply optimal memory downcasting to significantly reduce RAM consumption.
5. Generate extensive EDA plots in `outputs/figures/`.
6. Apply a Chronological Time Series Split (preserving the final 30 days purely for testing).
7. Train Linear Regression (via `ColumnTransformer` + `StandardScaler`), XGBoost, and LightGBM models.
8. Evaluate and compare models using MAE, RMSE, MAPE, and R².
9. Output feature importance tables and visual error distributions.
10. Export all finalized models to `models/` and export all critical datasets to `outputs/` for Power BI ingestion.

## Requirements
See `requirements.txt`. Key libraries include `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, and `seaborn`.

## Expected Outputs
- **Models**: `models/best_model.pkl`, `models/model_xgboost.pkl`, `models/model_lightgbm.pkl`, `models/model_linear_regression.pkl`, `models/label_encoders.pkl`
- **Plots**: Distributions, trends, heatmaps, actual vs predicted, residuals, and feature importance in `outputs/figures/`.
- **Data**: `outputs/model_comparison.csv`, `outputs/predictions.csv`, `outputs/forecast.csv`, `outputs/master_dataset.csv`, `outputs/feature_engineered_dataset.csv`, `outputs/feature_importance_xgboost.csv`, `outputs/feature_importance_lightgbm.csv`.
