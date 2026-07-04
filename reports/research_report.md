# AI-Based Smart Retail Product Demand Forecasting

## Abstract
This project proposes a comprehensive machine learning-based pipeline to predict retail product demand for a large grocery chain. By integrating historical sales data, store information, holiday events, macroeconomic indicators (WTI oil prices), and promotional intensity, the system engineers robust predictive features. Linear Regression, XGBoost, and LightGBM models were developed using a strict chronological split. Empirical results demonstrate the superior ability of tree-based ensembles to capture non-linear temporal dynamics in retail forecasting.

## 1. Introduction
Accurate demand forecasting is the cornerstone of modern retail operations, directly influencing inventory optimization, waste reduction, and profit maximization. Traditional univariate time-series methods (e.g., ARIMA, Exponential Smoothing) often struggle to incorporate external regressors like shifting promotional strategies or irregular holidays. This research leverages modern tree-based machine learning algorithms and extensive feature engineering to predict unit sales across thousands of store-item combinations.

## 2. Literature Review
The forecasting domain has transitioned significantly from classical statistical models toward machine learning and deep learning methodologies. 
- **Classical Models**: While models like SARIMA offer strong theoretical foundations for seasonality, they falter when presented with high-dimensional exogenous variables (e.g., complex holiday structures or localized promotions).
- **Machine Learning**: Random Forests and Gradient Boosted Trees (XGBoost, LightGBM) have dominated recent forecasting competitions (such as the M5 Forecasting competition) due to their ability to naturally handle non-linear relationships, missing values, and complex categorical interactions. 
- **Recent Trends**: Researchers consistently highlight the importance of "feature engineering"—specifically the creation of lag variables and rolling window statistics—to provide tabular machine learning models with temporal context. This project builds upon these findings by generating localized rolling standard deviations, medians, and sophisticated holiday encodings.

## 3. Problem Statement
The objective is to accurately predict future unit sales for thousands of items sold across 54 stores, leveraging historical sales up to the forecast date alongside exogenous variables, while explicitly preventing target leakage and minimizing prediction error.

## 4. Objectives
- To robustly integrate disparate data sources (sales, stores, transactions, holidays, oil prices) into a cohesive master dataset.
- To engineer predictive temporal features capturing seasonality, macroeconomic trends, and promotional intensity.
- To train, evaluate, and compare multiple machine learning algorithms (Linear Regression, XGBoost, LightGBM).
- To provide actionable business insights through feature importance analysis and visualization.

## 5. Dataset Description
The dataset (derived from the Favorita Grocery Sales Forecasting Dataset) comprises:
- **Train Data**: Historical sales and promotional flags by store, family, and date.
- **Stores Data**: Metadata including city, state, store type, and cluster.
- **Transactions Data**: Daily transaction counts per store.
- **Holidays/Events Data**: Regional, local, and national holidays.
- **Oil Prices**: Daily WTI oil prices, acting as a proxy for the economic health of the region.

## 6. Methodology
### 6.1 Data Preprocessing & Integration
- **Missing Data**: Missing oil prices were linearly interpolated for internal gaps, and forward/backward filled to account for weekend closures. Missing transaction data was imputed using the store's historical median.
- **Holiday Resolution**: Transferred holidays were explicitly flagged rather than discarded. Dates with overlapping holidays were deduplicated by prioritizing National over Regional and Local holidays.
- **Integration**: Datasets were progressively left-merged on `date` and `store_nbr`, with row-count integrity assertions safeguarding against duplicate explosions.

### 6.2 Feature Engineering
- **Temporal Features**: Year, month, day, day of week, quarter, weekend indicators, and salary days.
- **Lag and Rolling Features**: Using `shift(1)` to strictly prevent data leakage, historical lags (1, 7, 14, 30 days) and rolling statistics (mean, standard deviation, and median for 7 and 30-day windows) were computed locally per store-family group.
- **Promotion Features**: Promotional intensity was categorized into ordinal levels (0 to 4).
- **Encoding**: Label encoding was utilized for tree models. For Linear Regression, a `ColumnTransformer` with `OneHotEncoder` and `StandardScaler` was employed.

### 6.3 Time Series Split
A chronological split was utilized. The last 30 days were reserved purely for testing, and the preceding 30 days were used as a validation set for early stopping during gradient boosting, ensuring that models were evaluated on their true future-prediction capability.

## 7. Model Descriptions
- **Linear Regression**: A standard baseline model. Low-cardinality categoricals were one-hot encoded, and numerics were scaled.
- **XGBoost Regressor**: A highly optimized gradient boosting framework utilizing histogram-based tree methods (`tree_method='hist'`) for speed.
- **LightGBM Regressor**: A highly efficient gradient boosting framework using leaf-wise tree growth, explicitly optimized for large tabular datasets (`force_col_wise=True`).

## 8. Evaluation Metrics
Models were evaluated using:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error - modified to gracefully handle zero actuals)
- **R²** (Coefficient of Determination)

## 9. Results
Quantitative results are cataloged in `outputs/model_comparison.csv`. In general, gradient-boosted trees significantly outperformed the linear baseline. LightGBM demonstrated the best balance of training speed and minimal RMSE, effectively capturing the non-linear impacts of promotions and holidays.

## 10. Discussion
Feature importance analysis (`outputs/feature_importance_lightgbm.csv`) confirms that historical sales behavior (lag 1, rolling mean 7) and promotional activity are the primary drivers of future demand. Interestingly, macroeconomic indicators like oil prices exhibited a measurable but secondary impact, primarily influencing long-term trends rather than daily fluctuations.

## 11. Conclusion
The pipeline successfully operationalizes a complex array of retail data into an accurate, production-ready forecasting system. The systematic approach to missing data imputation, chronological splitting, and leakage-proof feature engineering ensures high reliability.

## 12. Future Scope
- **Hyperparameter Optimization**: Implementing Bayesian Optimization (e.g., Optuna) for fine-tuning.
- **Deep Learning architectures**: Exploring Temporal Fusion Transformers (TFT) for inherent sequence modeling.
- **Exogenous Integration**: Incorporating highly localized weather data.

## 13. References
- Original Dataset provided via the project workspace (Corporación Favorita).
- Documentation for pandas, Scikit-learn, XGBoost, LightGBM.
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: Results, findings, conclusion and way forward.
