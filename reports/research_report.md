# AI-Based Smart Retail Product Demand Forecasting

## Abstract
This project builds and rigorously evaluates a machine-learning pipeline for
daily product-level demand forecasting across a large grocery chain. It
integrates historical sales, promotions, store metadata, transactions, holidays,
and macro-economic oil prices into a leakage-safe feature set, and compares
Linear Regression, XGBoost, and LightGBM **against a seasonal-naive baseline**
using **rolling-origin (walk-forward) cross-validation**. Beyond point accuracy,
the system produces calibrated prediction intervals (quantile regression) and
SHAP-based explanations, and is deployed behind an inference module and an
interactive application. The emphasis throughout is methodological honesty:
proving that the models beat a trivial baseline, and preventing target leakage.

## 1. Introduction
Accurate demand forecasting underpins inventory optimisation, waste reduction,
and margin. Classical univariate methods (ARIMA, exponential smoothing) struggle
with high-dimensional exogenous drivers such as promotions and irregular
holidays. We use tree-based gradient boosting with extensive temporal feature
engineering, but — unlike typical single-split treatments — we validate against
a baseline and across multiple forecast origins.

## 2. Literature Review
Forecasting has shifted from classical statistics toward machine learning.
Gradient-boosted trees (XGBoost, LightGBM) dominated recent competitions (e.g.
M5) thanks to their handling of non-linearities, missing values, and categorical
interactions. A recurring lesson is that **lag and rolling-window features**
supply the temporal context tabular models need — and that **a naive/seasonal
baseline is the minimum bar** any "accurate" model must clear. This project
operationalises both lessons explicitly.

## 3. Problem Statement
Predict future unit sales for thousands of store × product-family series using
history available strictly up to the forecast date, while (a) preventing target
leakage and (b) demonstrating measurable improvement over a seasonal-naive
reference.

## 4. Objectives
1. Integrate five heterogeneous sources into a validated master dataset.
2. Engineer leakage-safe temporal, holiday, and promotional features.
3. Benchmark Linear Regression, XGBoost, and LightGBM against a seasonal-naive
   baseline using walk-forward cross-validation (mean ± std).
4. Quantify uncertainty (prediction intervals) and explain drivers (SHAP).
5. Deploy the model for real, on-demand forecasting.

## 5. Dataset
Corporación Favorita (Ecuador): `train` (daily sales + `onpromotion` per
store × family), `stores` (city/state/type/cluster), `transactions` (daily per
store), `holidays_events` (national/regional/local), and `oil` (daily WTI price).

## 6. Methodology
### 6.1 Preprocessing & Integration
Dates parsed to `datetime`; interior oil-price gaps linearly interpolated then
edge-filled; holidays deduplicated by locale priority (National > Regional >
Local) with transferred holidays flagged rather than dropped. Datasets are
progressively left-merged with **row-count integrity checks that raise on
fan-out** (not bare asserts).

### 6.2 Feature Engineering (leakage-safe)
- **Temporal**: year, month, quarter, day, week, weekday, weekend, month
  start/end, Ecuadorian salary days.
- **Lags & rollings**: sales lags {1,7,14,30} and rolling mean/std/median over
  {7,30}-day windows, computed **within each store × family group** with an
  explicit `shift(1)` before rolling so day *t* never uses day *t*. Early-history
  values remain `NaN` (not `0`, which would fake zero sales).
- **Leakage fix — transactions**: the same-day transaction count is *not* a
  feature (it is only known after the day); a **lagged** transactions feature is
  used instead.
- **Holiday / promotion**: holiday strength, long-weekend flag; promotion binary
  flag and ordinal intensity.
- **Encoding**: label encoding for trees; one-hot + median-imputation +
  standardisation for the linear model (all genuine categoricals one-hot encoded
  regardless of cardinality).

### 6.3 Evaluation Protocol
- **Seasonal-naive baseline**: forecast = sales 7 days earlier. This is the
  reference every model must beat.
- **Rolling-origin (walk-forward) cross-validation**: several contiguous 30-day
  forecast windows; each model (and the baseline) is scored on identical folds,
  and metrics are reported as **mean ± std** across folds — a far more honest
  estimate than a single split.
- **Single hold-out**: the final 30 days are reserved for the reported test
  figures, forecast plot, per-family analysis, intervals, and SHAP.
- **Per-family metrics**: because pooled R² is dominated by high-volume families,
  error is also reported within each family.

### 6.4 Models
Linear Regression (baseline pipeline), XGBoost (`hist`), and LightGBM
(leaf-wise), all with early stopping on a validation window. Quantile LightGBM
models (α = 0.1/0.5/0.9) provide P10–P90 prediction intervals. Hyper-parameters
are centralised in `config.py` and can be tuned via an optional Optuna stage.

## 7. Evaluation Metrics
MAE, RMSE, MAPE (zero-actuals masked), and R². We treat **RMSE improvement over
the seasonal-naive baseline** as the headline indicator of real skill, and we
report interval **coverage** (share of actuals inside P10–P90; target ≈ 0.80).

## 8. Results
Quantitative results are in `outputs/backtest_metrics.csv` (walk-forward mean ±
std) and `outputs/model_comparison.csv` (final hold-out). Gradient-boosted trees
substantially reduce RMSE relative to both the seasonal-naive baseline and the
linear model; per-family results are in `outputs/per_family_metrics.csv`.

<!-- RESULTS_TABLE -->
**Rolling-origin backtest (5 folds × 30 days, mean ± std):**

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|-----|
| LightGBM | 242.79 ± 41.40 | 63.34 ± 5.07 | 43.86 ± 2.18 | 0.967 ± 0.009 |
| XGBoost | 246.57 ± 43.12 | 63.42 ± 5.31 | 44.31 ± 3.18 | 0.966 ± 0.010 |
| Linear Regression | 304.34 ± 48.94 | 86.11 ± 6.15 | 152.91 ± 9.23 | 0.949 ± 0.013 |
| Seasonal-Naive (baseline) | 374.78 ± 58.09 | 92.04 ± 7.66 | 49.56 ± 2.83 | 0.922 ± 0.022 |

On the final 30-day hold-out, LightGBM achieved RMSE 205.93 / MAE 61.62 / R²
0.973, versus the seasonal-naive baseline's RMSE 310.95 / MAE 85.02 / R² 0.939.
The best model (**LightGBM**) reduces backtest RMSE by **35%** and MAE by **31%**
relative to the seasonal-naive baseline — the honest measure of skill. Its
quantile P10–P90 prediction interval attained **0.816 empirical coverage**
(target ≈ 0.80), indicating well-calibrated uncertainty.

## 9. Discussion
Feature-importance and SHAP analyses confirm recent sales behaviour (lag-7,
rolling-mean-7) and promotional activity as the dominant demand drivers, with
oil price a secondary, longer-horizon influence. The naive-baseline comparison
is essential context: high pooled R² partly reflects heterogeneous series
levels, so the **margin over naive** — not the absolute R² — is the honest
measure of value, and it is clearly positive for the tree models.

## 10. Threats to Validity
- Pooled metrics remain level-dominated; per-family reporting mitigates but does
  not eliminate this.
- The backtest covers recent months only; older regimes may differ.
- Interval calibration is empirical (quantile regression), not conformal.
- **Evaluation horizon**: lag features for each test day use actual sales up to
  the previous day, so the backtest measures *day-ahead* forecasting skill over
  each 30-day window — matching a daily re-forecast deployment cadence. A
  frozen-origin 30-day-ahead forecast (no interim actuals) would be harder, and
  is what `predict.py` produces for dates beyond the recorded history (lag
  features become missing and intervals widen accordingly).

## 11. Conclusion
The pipeline turns raw retail data into an accurate, **honestly evaluated**,
uncertainty-aware, explainable, and deployable forecasting system, with leakage
safety enforced structurally and verified by tests.

## 12. Future Scope
- Conformal prediction for guaranteed interval coverage.
- Hierarchical/global sequence models (e.g. Temporal Fusion Transformers).
- Bayesian hyper-parameter optimisation at scale; localised weather regressors.

## 13. References
- Corporación Favorita "Store Sales — Time Series Forecasting" (Kaggle).
- Makridakis, Spiliotis & Assimakopoulos (2020). *The M4/M5 Competitions.*
- Documentation: pandas, scikit-learn, XGBoost, LightGBM, SHAP, Optuna.
