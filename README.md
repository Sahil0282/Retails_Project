# AI-Based Smart Retail Product Demand Forecasting

Forecasts daily unit sales for a large grocery chain (Corporación Favorita,
Ecuador — 54 stores × 33 product families) using leakage-safe feature
engineering and gradient-boosted trees, **validated with walk-forward
cross-validation against a seasonal-naive baseline**, shipped with prediction
intervals, SHAP explanations, and an interactive Streamlit forecasting tool.

> This is not a single-split Kaggle notebook. Every model is judged on
> rolling-origin backtests versus an honest baseline, and the trained model is
> served through a real inference API and UI.

---

## Highlights

- **Leakage-safe by construction** — lag/rolling features are group-aware and
  strictly `shift`ed before rolling; a test suite pins the guarantee.
- **Honest evaluation** — a seasonal-naive baseline ("same day last week") is
  scored on the same walk-forward folds, so the ML value-add is provable, and
  results are reported as **mean ± std across folds**, not one lucky split.
- **Uncertainty** — quantile LightGBM produces P10 / P50 / P90 bands.
- **Explainability** — SHAP global + per-prediction ("why this number?").
- **Deployable** — `predict.py` rebuilds the feature pipeline from history;
  `app.py` is a Streamlit tool to forecast any store/family/date interactively.
- **Reproducible** — pinned `requirements.txt`, scripted data download, no data
  or model binaries committed to git.

## Project structure

```
retail-demand-forecasting/
├── data/                 # raw CSVs (git-ignored) + download_data.py
├── src/                  # pipeline modules (see ARCHITECTURE.md)
│   ├── config.py  data_loader.py  preprocessing.py  feature_engineering.py
│   ├── visualization.py  backtest.py  model_training.py  evaluation.py
│   ├── intervals.py  explain.py  forecasting.py  tuning.py  utils.py
├── tests/                # pytest: leakage, merge, baseline, inference schema
├── outputs/              # metrics CSVs + figures/ (large artefacts git-ignored)
├── models/               # best_model.pkl etc. (git-ignored) + model_metadata.json
├── reports/              # research_report.md
├── dashboard/            # Power BI integration guide
├── main.py               # run the full training pipeline
├── predict.py            # inference: Forecaster + CLI
├── app.py                # Streamlit forecasting UI
├── ARCHITECTURE.md       # diagram + module map
├── requirements.txt      # pinned dependencies
└── README.md
```

## Setup (fresh clone)

```bash
# 1. Python 3.11 recommended. macOS needs OpenMP for XGBoost/LightGBM:
brew install libomp                     # macOS only

# 2. Virtual environment + dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Get the data (needs a Kaggle account + API token; see data/README.md)
python data/download_data.py            # -> data/train.csv, ...
```

## Run

```bash
# Train everything: EDA, backtest, models, intervals, SHAP, artefacts
python main.py

# Forecast from the command line
python predict.py --store 1 --family "GROCERY I" --start 2017-08-01 --end 2017-08-15

# Launch the interactive forecasting tool
streamlit run app.py

# (optional) hyper-parameter search
python -m src.tuning --model lightgbm --trials 30

# tests
pytest -q
```

## Results

Rolling-origin backtest (walk-forward, mean ± std across folds). The seasonal-naive
baseline is the reference every model must beat.

<!-- RESULTS_TABLE -->
**Rolling-origin backtest — 5 folds × 30 days (mean ± std)**

| Model | RMSE ↓ | MAE ↓ | MAPE ↓ | R² ↑ |
|-------|--------|-------|--------|------|
| **LightGBM** ⭐ | **242.79 ± 41.40** | **63.34 ± 5.07** | 43.86 ± 2.18 | **0.967 ± 0.009** |
| XGBoost | 246.57 ± 43.12 | 63.42 ± 5.31 | 44.31 ± 3.18 | 0.966 ± 0.010 |
| Linear Regression | 304.34 ± 48.94 | 86.11 ± 6.15 | 152.91 ± 9.23 | 0.949 ± 0.013 |
| Seasonal-Naive *(baseline)* | 374.78 ± 58.09 | 92.04 ± 7.66 | 49.56 ± 2.83 | 0.922 ± 0.022 |

**LightGBM beats the seasonal-naive baseline by 35% RMSE / 31% MAE** — that margin,
not the absolute R², is the honest measure of value added. Final 30-day hold-out
figures are in `outputs/model_comparison.csv`; the deployed model's P10–P90
interval **coverage is 0.816** (target ≈ 0.80).

Because sales magnitude varies enormously across families, pooled R² is
optimistic on its own; per-family error is reported in
`outputs/per_family_metrics.csv` (e.g. GROCERY I R²=0.93, CLEANING R²=0.65).

### Key figures

| | |
|---|---|
| Actual vs predicted (with P10–P90 band) | `outputs/figures/forecast_actual_vs_predicted_*.png` |
| SHAP global drivers | `outputs/figures/shap_summary_bar.png` |
| Feature importance | `outputs/figures/feature_importance_*.png` |
| Correlation heatmap | `outputs/figures/correlation_heatmap.png` |

## Methodology notes

- **Data leakage** — the raw same-day `transactions` count (only known *after*
  the day) is never a feature; a **lagged** transactions feature is used instead.
- **Split** — the last 30 days are a pure hold-out; the preceding 30 days drive
  early stopping. The backtest additionally re-runs this over several origins.
- **Missing history** — early-series lags stay `NaN` (not `0`); trees handle
  `NaN` natively, and the linear model imputes in-pipeline.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full flow and
[reports/research_report.md](reports/research_report.md) for the write-up.
