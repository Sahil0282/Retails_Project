# Power BI Integration Guide

This project exports datasets into the `outputs/` directory for ingestion into Microsoft Power BI (or Tableau). The two large intermediate datasets are written as **Parquet** (much smaller/faster than CSV); Power BI reads Parquet natively (**Get Data > Parquet**). Summary tables and predictions are CSV.

## Step 1: Load the Datasets
Open Power BI Desktop and load the following from the `outputs/` folder:

1. **`master_dataset.parquet`**: The merged historical dataset **before** feature engineering. Useful for basic historical EDA.
2. **`feature_engineered_dataset.parquet`**: All engineered features (lags, rolling means, holiday strength, promo flags). Essential for deep-dive analysis into *why* sales happen.
3. **`forecast.csv`** (= `predictions.csv`): `Date`, `store_nbr`, `family`, `Actual_Sales`, `Predicted_Sales`, and the **`Pred_P10` / `Pred_P50` / `Pred_P90`** interval columns. The core dataset for visualizing forecast performance *with uncertainty*.
4. **`model_comparison.csv`** and **`backtest_metrics.csv`**: Final-split metrics and the walk-forward mean ± std per model (incl. the seasonal-naive baseline).
5. **`per_family_metrics.csv`**: Error broken down by product family.
6. **`feature_importance_lightgbm.csv`** (and XGBoost): Ranking of variables that drive sales.

## Step 2: Establish Relationships (Data Modeling)
In the Power BI Model View:
- Create a primary `DateTable` if you wish to slice by custom financial calendars.
- Link the `Date` column in `forecast.csv` to the `date` column in `feature_engineered_dataset.parquet`.

## Step 3: Suggested Dashboard Pages

### Page 1: Executive Sales Overview
- **Visuals**:
  - **KPI Cards**: Total Actual Sales, Total Predicted Sales, Variance (%).
  - **Line Chart**: `Actual_Sales` and `Predicted_Sales` plotted over `Date` (from `forecast.csv`).
  - **Slicers**: Year, Month.

### Page 2: Feature & Driver Analysis
- **Visuals**:
  - **Bar Chart**: Feature importance (using `feature_importance_lightgbm.csv`).
  - **Scatter Plot**: Oil Price (`dcoilwtico`) vs Total Sales.
  - **Matrix**: Average sales grouped by `promotion_level` and `is_holiday`.

### Page 3: Model Performance
- **Visuals**:
  - **Table/Matrix**: Displaying the contents of `model_comparison.csv` (Model, MAE, RMSE, MAPE).
  - **Donut Chart**: Proportion of error distributed across different product families.
  - **Line Chart**: Residuals (calculated as `Actual_Sales - Predicted_Sales`) over time to identify if the model systematically over- or under-predicts during certain seasons.

## Note on Memory
The `feature_engineered_dataset.parquet` can be quite large. If Power BI struggles with performance, use the Power Query Editor to:
1. Filter out older years (e.g., keep only the last 2 years).
2. Group by `Date` and `Store` if item-level granularity is not required for high-level reporting.
