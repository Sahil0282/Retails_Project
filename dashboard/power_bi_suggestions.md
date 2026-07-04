# Power BI Integration Guide

This project explicitly exports all required datasets in CSV format into the `outputs/` directory to enable seamless ingestion into Microsoft Power BI (or Tableau).

## Step 1: Load the Datasets
Open Power BI Desktop and select **Get Data > Text/CSV**. Load the following exported files from the `outputs/` folder:

1. **`master_dataset.csv`**: Contains the complete historical dataset before feature engineering. Useful for basic historical EDA.
2. **`feature_engineered_dataset.csv`**: Contains all engineered features (rolling means, holiday strength, promo flags). Essential for deep dive analysis into *why* sales happen.
3. **`forecast.csv`** (or `predictions.csv`): Contains `Date`, `Actual_Sales`, and `Predicted_Sales`. This is the core dataset for visualizing model performance.
4. **`model_comparison.csv`**: Contains the metrics (MAE, RMSE, MAPE, R2) for all models trained.
5. **`feature_importance_lightgbm.csv`** (and XGBoost): Contains the ranking of variables that drive sales.

## Step 2: Establish Relationships (Data Modeling)
In the Power BI Model View:
- Create a primary `DateTable` if you wish to slice by custom financial calendars.
- Link the `Date` column in `forecast.csv` to the `date` column in `feature_engineered_dataset.csv`.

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
The `feature_engineered_dataset.csv` can be quite large. If Power BI struggles with performance, use the Power Query Editor to:
1. Filter out older years (e.g., keep only the last 2 years).
2. Group by `Date` and `Store` if item-level granularity is not required for high-level reporting.
