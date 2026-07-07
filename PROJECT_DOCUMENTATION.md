# Retail Demand Forecasting — Complete Project Documentation

> A viva / interview-ready guide to the entire codebase. Read this once and you
> can explain the project end-to-end without opening a single source file.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Folder Structure](#2-folder-structure)
3. [File-by-File Explanation](#3-file-by-file-explanation)
4. [Execution Flow](#4-execution-flow)
5. [Data Flow](#5-data-flow)
6. [Dependency Graph](#6-dependency-graph)
7. [Important Functions](#7-important-functions)
8. [Interview / Viva Notes](#8-interview--viva-notes)
9. [Overall Summary](#9-overall-summary)

---

## 1. Project Overview

### What the project is

This is a **retail demand-forecasting system**. Given a store, a product family
(e.g. `GROCERY I`, `BEVERAGES`), and a date range, it predicts the **number of
units that will be sold each day**, and it attaches an **uncertainty band**
(a P10–P90 confidence interval) plus an **explanation** of *why* it predicted
that number.

It is built on the public Kaggle competition **"Store Sales — Time Series
Forecasting"** by **Corporación Favorita**, a large Ecuadorian grocery retailer.

The project is delivered in three usable pieces:

- A **training pipeline** (`main.py`) that builds, evaluates, and saves the models.
- A **command-line forecaster** (`python -m src.predict …`) for scripted predictions.
- A **web app** (`app.py`, Streamlit) that lets a non-technical user pick a store
  and family and see the forecast, its confidence band, and a SHAP explanation.

### Problem statement

> Retailers must decide how much stock to order for each product in each store.
> Order too much → waste and tied-up cash. Order too little → empty shelves and
> lost sales. The goal is to **forecast daily unit sales per store × product
> family** as accurately as possible, using historical sales plus external
> signals (promotions, holidays, oil price, store metadata, past transactions),
> **without cheating** by looking at information that would not be available at
> prediction time (this is called *data leakage*).

### Overall architecture

The system is a **modular, layered pipeline**. Each stage has one job and passes
its result to the next:

```
Raw CSVs ─▶ Load ─▶ Clean & Merge ─▶ Feature Engineering ─▶ EDA
                                                    │
                                                    ▼
                              Rolling-origin Backtest (honest evaluation)
                                                    │
                                                    ▼
                       Final chronological split ─▶ Train 4 models
                                                    │
                                                    ▼
        Evaluate ─▶ Feature importance ─▶ Prediction intervals ─▶ SHAP
                                                    │
                                                    ▼
                    Persist artifacts (models, encoders, metadata)
                                                    │
                        ┌───────────────────────────┴───────────────────────────┐
                        ▼                                                         ▼
             CLI forecaster (predict.py)                          Streamlit web app (app.py)
```

The code that implements each box lives in its own module under `src/`, and a
central **config file** (`src/config.py`) holds every path, hyper-parameter, and
"magic number" so there is a single source of truth.

### Technology stack

| Area | Technology | Why it is used |
|---|---|---|
| Language | **Python 3.13** | Standard for data science / ML. |
| Data handling | **pandas**, **numpy** | Tables (DataFrames) and fast numeric arrays. |
| Storage format | **Parquet** (pyarrow) | Fast, compact columnar storage for intermediate datasets. |
| Classical ML | **scikit-learn** | Linear Regression, preprocessing pipelines, metrics. |
| Gradient boosting | **XGBoost**, **LightGBM** | The main forecasting models; handle NaNs and non-linear patterns. |
| Uncertainty | **LightGBM quantile regression** | Produces P10 / P50 / P90 prediction intervals. |
| Explainability | **SHAP** | Explains which features drove each prediction. |
| Tuning (optional) | **Optuna** | Automated hyper-parameter search. |
| Plots | **matplotlib**, **seaborn**, **Plotly** | EDA figures (static) and interactive app charts. |
| Web UI | **Streamlit** | Turns the model into an interactive tool with no front-end code. |
| Persistence | **joblib**, **json** | Save/load trained models and run metadata. |
| Data download | **kagglehub** | Pulls the raw competition data from Kaggle. |
| Testing | **pytest** | Automated correctness tests on synthetic data. |

### Project workflow (plain English)

1. **Get the data** from Kaggle into `data/`.
2. **Run `python main.py`** — this loads the data, cleans and joins it, builds
   features, evaluates models honestly, trains the final models, and saves them
   to `models/` plus reports/figures to `outputs/`.
3. **Serve forecasts** — either run the CLI (`python -m src.predict …`) or launch
   the web app (`streamlit run app.py`), both of which load the saved model and
   produce forecasts with confidence bands and explanations.

---

## 2. Folder Structure

```
Retails_Project/
├── main.py                     # Training pipeline entry point
├── app.py                      # Streamlit web-app entry point
├── requirements.txt            # Python dependencies
├── .gitignore                  # What git should NOT track
├── PROJECT_DOCUMENTATION.md    # This document
│
├── data/                       # Raw input data + downloader
│   ├── download_data.py
│   └── *.csv                   # (git-ignored) Kaggle CSVs
│
├── models/                     # Trained model artifacts
│   ├── model_metadata.json     # (tracked) record of the last run
│   ├── .gitkeep
│   └── *.pkl                   # (git-ignored) trained models & encoders
│
├── outputs/                    # Everything the pipeline generates
│   ├── figures/                # (git-ignored) EDA & result PNGs
│   ├── *.csv                   # (git-ignored) metrics, predictions
│   ├── *.parquet               # (git-ignored) cached datasets
│   └── retail_forecast.log     # (git-ignored) run log
│
├── src/                        # All reusable source code (the "library")
│   ├── config.py               # Central configuration
│   ├── utils.py                # Logging + memory helpers
│   ├── predict.py              # Inference: the Forecaster class + CLI
│   │
│   ├── data/                   # Data layer
│   │   ├── data_loader.py
│   │   └── preprocessing.py
│   │
│   ├── features/               # Feature layer
│   │   └── feature_engineering.py
│   │
│   ├── modeling/               # Model layer
│   │   ├── model_training.py
│   │   ├── backtest.py
│   │   ├── evaluation.py
│   │   ├── intervals.py
│   │   ├── explain.py
│   │   └── tuning.py
│   │
│   └── visualization/          # Plot layer
│       ├── eda.py
│       └── forecasting.py
│
└── tests/                      # Automated tests (pytest)
    ├── conftest.py
    ├── test_preprocessing.py
    ├── test_leakage.py
    ├── test_baseline.py
    └── test_predict.py
```

### Why each folder exists, what it holds, how it interacts

| Folder | Why it exists | What it contains | How it interacts |
|---|---|---|---|
| **(root)** | Home of the *entry points* you actually run. | `main.py`, `app.py`, config/docs. | `main.py` imports the whole `src/` library; `app.py` imports `src.predict` + `src.modeling.explain`. |
| **data/** | Keeps raw inputs separate from code. | Kaggle CSVs (git-ignored) + `download_data.py`. | Read by `src/data/data_loader.py`; the pipeline reads from here via `config.DATA_DIR`. |
| **models/** | Stores trained artifacts so you don't retrain every time. | `.pkl` models/encoders (ignored), `model_metadata.json` (tracked). | Written by `save_artifacts`; read by `Forecaster` (predict/app). |
| **outputs/** | Central drop-zone for everything generated. | Figures, metric CSVs, cached parquet, log file. | Written by many modules via `config.OUTPUT_DIR`/`FIG_DIR`; `predict.py` reads `master_dataset.parquet` from here. |
| **src/** | The reusable "library" — separation of concerns. | Config, utils, and the data/features/modeling/visualization subpackages. | Imported by the entry points and the tests. Internally, higher layers import lower layers. |
| **src/data/** | The *data layer* (load + clean + merge). | `data_loader.py`, `preprocessing.py`. | Feeds cleaned data to the features layer. |
| **src/features/** | The *feature layer* (turn raw columns into model inputs). | `feature_engineering.py`. | Consumes merged data; produces the model-ready matrix. |
| **src/modeling/** | The *model layer* (train, evaluate, backtest, intervals, explain, tune). | 6 modules. | Consumes features; produces trained models + metrics. |
| **src/visualization/** | The *presentation layer* (EDA + result plots + saving models). | `eda.py`, `forecasting.py`. | Consumes features/results; writes PNGs and saves model artifacts. |
| **tests/** | Proves the code is correct, especially "no leakage". | pytest files + shared fixtures. | Import `src` modules and run them on a small synthetic dataset. |

> **Note on naming:** the code package `src/modeling/` is deliberately *not*
> named `models/` so it never gets confused with the top-level `models/` folder
> that stores the trained `.pkl` files. Similarly `src/data/` (code) is a Python
> package, whereas top-level `data/` (raw CSVs) is just a data directory.

---

## 3. File-by-File Explanation

### Entry points (root)

#### `main.py` — the training orchestrator
- **Purpose:** Run the entire training pipeline in the correct order.
- **Responsibilities:** create output dirs, set up logging, guard that data
  exists, then call each stage (load → merge → features → EDA → backtest → final
  split → train → evaluate → importance → intervals → SHAP → save → write
  predictions).
- **Main function:** `main()`.
- **Inputs:** the CSVs in `data/`.
- **Outputs:** trained models in `models/`, figures + metric CSVs + parquet
  caches + `predictions.csv`/`forecast.csv` in `outputs/`, and a run log.
- **Dependencies:** almost every `src` module.
- **Used by:** you (`python main.py`); it is the top of the call tree.
- **Why needed:** it is the single command that produces a deployable model.

#### `app.py` — the Streamlit web app
- **Purpose:** an interactive UI to explore forecasts.
- **Responsibilities:** load the trained `Forecaster` once (cached), let the user
  pick store / family / date range / promotion level, draw the forecast with its
  P10–P90 band and actuals overlay, and show a SHAP bar chart explaining one day.
- **Main function:** `main()`, plus cached helpers `load_forecaster`, `load_actuals`.
- **Inputs:** user selections in the sidebar; the saved model + history.
- **Outputs:** interactive Plotly charts and tables in the browser.
- **Dependencies:** `src.predict.Forecaster`, `src.modeling.explain.explain_row`,
  Streamlit, Plotly, pandas.
- **Used by:** end users via `streamlit run app.py`.
- **Why needed:** makes the model usable by non-programmers.

### Configuration & utilities

#### `src/config.py`
- **Purpose:** single source of truth for paths, feature definitions, split
  sizes, and model hyper-parameters.
- **Key contents:** `DATA_DIR`, `OUTPUT_DIR`, `FIG_DIR`, `MODEL_DIR`, `LOG_FILE`;
  `RANDOM_STATE=42`; `TARGET="sales"`; `GROUP_KEYS=["store_nbr","family"]`;
  `SALES_LAGS=[1,7,14,30]`; `SALES_ROLL_WINDOWS=[7,30]`; `TXN_LAG=7`;
  `SEASONAL_LAG=7`; `NON_FEATURE_COLS`; `CATEGORICAL_COLS`; split sizes
  (`TEST_DAYS`, `VAL_DAYS`, `N_SPLITS`, `FOLD_HORIZON_DAYS`); `QUANTILES=[0.1,0.5,0.9]`;
  `XGB_PARAMS`, `LGB_PARAMS`, `EARLY_STOPPING_ROUNDS`.
- **Used by:** virtually every module.
- **Why needed:** removes scattered magic numbers; change one value here and the
  whole pipeline follows.

#### `src/utils.py`
- **Purpose:** shared helpers used everywhere.
- **Main functions:**
  - `log(logger, msg)` — log to a logger or fall back to `print`.
  - `setup_logger(name, log_file)` — file + console logging without duplicate handlers.
  - `reduce_mem_usage(df)` — downcast numeric columns to smaller dtypes to save
    memory, **preserving NaNs** (important so leakage-safe missing markers survive).
- **Used by:** every module that logs; `main.py` for memory reduction.
- **Why needed:** avoids copy-pasting the same helpers into every file.

### Data layer — `src/data/`

#### `src/data/data_loader.py`
- **Purpose:** read the five CSVs and print basic EDA info.
- **Main functions:** `load_data(data_dir, logger)` → returns
  `(train, stores, transactions, holidays_events, oil)` DataFrames;
  `display_basic_info(df, name, logger)` → prints shape, dtypes, missing, dupes.
- **Inputs:** path to `data/`. **Outputs:** five DataFrames.
- **Dependencies:** pandas, `utils.log`.
- **Used by:** `main.py`.

#### `src/data/preprocessing.py`
- **Purpose:** clean and merge the raw frames into one **master** table.
- **Main functions:**
  - `convert_dates(df_list, ...)` — cast date columns to real datetimes.
  - `handle_missing_oil(oil)` — interpolate → ffill → bfill oil-price gaps.
  - `preprocess_holidays(holidays)` — keep all holidays, add a transferred flag,
    and pick one row per date by locale priority (National > Regional > Local);
    renames columns to avoid clashing with the stores `type` column.
  - `merge_datasets(...)` — join train → stores → transactions → oil → holidays,
    filling gaps sensibly, with a **row-count guard** (`_check_rows`) that raises
    if any join accidentally duplicates rows ("fan-out").
- **Inputs:** raw frames. **Output:** one merged `master` DataFrame.
- **Used by:** `main.py`, `tests/conftest.py`, `tests/test_preprocessing.py`.

### Feature layer — `src/features/`

#### `src/features/feature_engineering.py`
- **Purpose:** turn the merged table into model-ready features **without leakage**.
- **Main functions:**
  - `create_temporal_features` — year, month, quarter, day, week, weekday,
    weekend/month-start/month-end/salary-day flags.
  - `create_holiday_features` — `is_holiday`, `holiday_strength`, `is_long_weekend`.
  - `create_promotion_features` — `promo_flag`, binned `promotion_level`.
  - `create_lag_features` — past sales/transactions via **grouped `shift`** and
    **shift-then-roll** rolling stats, computed *within each store × family group*
    so a day never sees its own or another series' data.
  - `encode_categorical` — label-encode categorical columns; can fit fresh
    (training) or transform with existing encoders (inference), mapping unseen
    categories to 0 safely.
  - `generate_features(df)` — training path: runs all steps, fits encoders,
    returns `(features, encoders)`.
  - `transform_features(df, encoders)` — inference path: same steps but reuses
    fitted encoders (no refitting).
- **Inputs:** `master` DataFrame (+ encoders at inference).
- **Outputs:** feature DataFrame (+ encoders).
- **Used by:** `main.py` (training) and `src/predict.py` (inference).
- **Why needed:** this is where the "intelligence" of the features — and the
  leakage safety — lives.

### Model layer — `src/modeling/`

#### `src/modeling/model_training.py`
- **Purpose:** define features/target, the chronological split, the baseline, and
  the three learners.
- **Main functions:** `feature_columns`, `split_xy`, `time_series_split`,
  `seasonal_naive_predict`, `build_linear_regression`, `train_linear_regression`,
  `train_xgboost`, `train_lightgbm`.
- **Inputs:** feature DataFrame. **Outputs:** train/val/test splits and fitted models.
- **Used by:** `main.py`, `backtest.py`, `tuning.py`, `tests`.

#### `src/modeling/evaluation.py`
- **Purpose:** metrics and reporting.
- **Main functions:** `mean_absolute_percentage_error`, `compute_metrics`
  (MAE/RMSE/MAPE/R²), `evaluate_model`, `create_comparison_table`,
  `per_family_metrics`, `plot_feature_importance`.
- **Outputs:** metric dicts, comparison/per-family CSVs, importance PNG+CSV.
- **Used by:** `main.py`, `backtest.py`, `tuning.py`.

#### `src/modeling/backtest.py`
- **Purpose:** honest evaluation via **rolling-origin (walk-forward) cross-validation**.
- **Main function:** `rolling_origin_backtest(df)` — trains all models on several
  consecutive time windows and reports mean ± std of each metric, so the "best
  model" is chosen on stable evidence, not one lucky month. The seasonal-naive
  baseline is scored on the same folds for a fair comparison.
- **Outputs:** `backtest_folds.csv`, `backtest_metrics.csv`, and a summary table.
- **Used by:** `main.py`.

#### `src/modeling/intervals.py`
- **Purpose:** prediction intervals (uncertainty).
- **Main functions:** `train_quantile_models` (one LightGBM per quantile),
  `predict_intervals` (returns non-negative, monotonically sorted P10/P50/P90).
- **Used by:** `main.py`, `src/predict.py`.

#### `src/modeling/explain.py`
- **Purpose:** SHAP explainability.
- **Main functions:** `global_summary` (bar + beeswarm plots of overall feature
  impact), `explain_row` (per-prediction contributions for one day).
- **Used by:** `main.py` (global), `app.py` (local, per day).

#### `src/modeling/tuning.py`
- **Purpose:** optional Optuna hyper-parameter search, kept out of `main.py` so
  the core run stays fast and deterministic.
- **Main function:** `run(model_name, trials)` → writes best params to
  `outputs/optuna_best_params.json`.
- **Run:** `python -m src.tuning --model lightgbm --trials 30`.
- **Used by:** run manually; results are pasted into `config.py`.

### Presentation layer — `src/visualization/`

#### `src/visualization/eda.py`
- **Purpose:** publication-quality exploratory plots.
- **Main function:** `run_all_eda(df)` calls the individual plotters (sales
  distribution, daily/monthly/weekly trends, promotion/holiday impact, top stores/
  families, oil, transactions, correlation heatmap, missing values).
- **Outputs:** PNGs in `outputs/figures/`.
- **Used by:** `main.py`.

#### `src/visualization/forecasting.py`
- **Purpose:** result plots + **model persistence**.
- **Main functions:** `plot_forecast_results` (actual vs predicted + band),
  `plot_residuals` (residual scatter + error histogram), `save_artifacts`
  (dump all models/encoders/quantile models/best model + `model_metadata.json`).
- **Used by:** `main.py`.

### Inference — `src/predict.py`
- **Purpose:** turn saved artifacts into a live forecaster.
- **Main class:** `Forecaster` with `prepare(rows)`, `predict(rows)`, and private
  helpers `_normalise`, `_assemble`, `_decode_family`. It loads the best model,
  encoders, quantile models, metadata, and the `master_dataset` history, then
  rebuilds the exact same leakage-safe features for the requested rows.
- **CLI:** `_cli()` (run via `python -m src.predict --store 1 --family "GROCERY I"
  --start 2017-08-01 --end 2017-08-15`).
- **Used by:** `app.py` and `tests/test_predict.py`.
- **Why needed:** guarantees training and inference build features identically —
  the single most common source of production bugs.

### Data downloader — `data/download_data.py`
- **Purpose:** fetch the raw Kaggle CSVs into `data/` via `kagglehub`.
- **Run:** `python data/download_data.py` (after accepting the competition rules).

### Tests — `tests/`
- **`conftest.py`** — shared pytest fixtures building a small **synthetic** panel
  (3 stores × 2 families × 90 days) so tests never need the real download.
- **`test_preprocessing.py`** — merge preserves row count; the fan-out guard fires;
  holidays deduplicate to one row per date.
- **`test_leakage.py`** — the core correctness suite: lag/rolling features use only
  strictly prior, in-group data (no leakage).
- **`test_baseline.py`** — the seasonal-naive baseline returns sales from
  `SEASONAL_LAG` days ago, clips negatives, and falls back gracefully.
- **`test_predict.py`** — the `Forecaster` output schema/shape is correct, unknown
  keys raise, and the feature matrix never contains the target.

---

## 4. Execution Flow

### A. Training (`python main.py`)

1. **Setup** — create `outputs/`, start the logger, and **guard** that
   `data/train.csv` exists (else exit with a helpful message).
2. **[1] Load** — `load_data` reads the five CSVs; `display_basic_info` prints a
   summary of each.
3. **[2] Clean & merge** — convert dates, fix oil gaps, preprocess holidays, then
   `merge_datasets` builds the `master` table (row-count-guarded). It is saved as
   `outputs/master_dataset.parquet` (this is what inference later reads).
4. **[3] Feature engineering** — `generate_features` adds temporal/holiday/promo/
   lag features and label-encodes categoricals, returning the feature matrix and
   the fitted `encoders`. Saved as `outputs/feature_engineered_dataset.parquet`.
5. **[4] EDA** — `run_all_eda` writes exploratory figures.
6. **[5] Backtest** — `rolling_origin_backtest` walk-forward evaluates all models;
   the **best ML model by mean RMSE** is remembered. A warning is logged if the
   naive baseline beats every ML model.
7. **[6] Final split & training** — `time_series_split` makes one train/val/test
   split; then the **seasonal-naive**, **Linear Regression**, **XGBoost**, and
   **LightGBM** models are trained (boosters use early stopping on the validation
   set). Predictions are clipped at 0 (sales can't be negative).
8. **[7] Per-family metrics** — error is broken down per product family (pooled
   metrics alone are misleading).
9. **[8] Feature importance** — importance plots/CSVs for XGBoost and LightGBM.
10. **[9] Prediction intervals** — quantile LightGBMs produce P10/P50/P90; the
    empirical P10–P90 coverage on the test set is logged (target ≈ 0.80).
11. **[10] SHAP** — global explanations (wrapped in try/except so it can never
    break the pipeline).
12. **[11] Plots** — forecast (with band) and residual plots.
13. **[12] Persist** — `save_artifacts` writes all models, encoders, quantile
    models, the chosen best model, and `model_metadata.json`. Finally
    `predictions.csv` / `forecast.csv` are written.

### B. Command-line inference (`python -m src.predict …`)

1. `Forecaster.__init__` loads the best model, encoders, quantile models,
   metadata, and the `master_dataset` history.
2. `_cli` builds a rows DataFrame for the requested store/family/date range.
3. `predict` → `prepare` → `_normalise` (validate keys) → `_assemble` (append
   future rows to history so lags come only from the past) → `transform_features`
   (rebuild the identical features) → model predict + quantile intervals.
4. The result (Predicted_Sales + P10/P50/P90) is printed.

### C. Web app (`streamlit run app.py`)

1. `load_forecaster()` builds the `Forecaster` once (cached across reruns).
2. The user picks store, family, date range, and promotion level in the sidebar.
3. `fc.predict(rows)` produces the forecast; known actuals are overlaid.
4. A Plotly chart shows the forecast + P10–P90 band + actuals; a table shows the
   numbers; a **SHAP bar chart** explains a chosen day via `explain_row`.

### How the UI interacts with the backend

The app has **no separate server/API** — Streamlit runs Python directly. The UI
calls the exact same `Forecaster` class the CLI uses, so the browser and the
command line always produce identical forecasts. The model is loaded once and
cached; each interaction just re-runs `predict` on new inputs.

---

## 5. Data Flow

**1. Where data comes from.** Five Kaggle CSVs in `data/`:

| File | Key columns | Meaning |
|---|---|---|
| `train.csv` | id, date, store_nbr, family, sales, onpromotion | Daily unit sales per store × family (the target). |
| `stores.csv` | store_nbr, city, state, type, cluster | Store metadata. |
| `transactions.csv` | date, store_nbr, transactions | Daily transaction counts per store. |
| `holidays_events.csv` | date, type, locale, locale_name, description, transferred | National/regional/local holidays. |
| `oil.csv` | date, dcoilwtico | Daily WTI oil price (Ecuador's economy is oil-linked). |

**2. Cleaning & merging.** Dates are parsed; oil gaps are interpolated; holidays
are deduplicated to one row per date. Everything is joined onto `train` (which
defines the row set) in the order train → stores → transactions → oil → holidays.
A **row-count guard** ensures no join fans out. Result: the `master` table.

**3. Feature engineering.** From `master`:
- **Calendar** features (month, weekday, weekend, salary day, …).
- **Holiday** features (is_holiday, strength, long weekend).
- **Promotion** features (flag + binned level).
- **Lag & rolling** features — past sales/transactions computed **within each
  store × family series** using `shift` and shift-then-roll, so **day *t* only
  ever uses data strictly before *t***. Early rows are left as NaN (not 0).
- **Encoding** — categoricals label-encoded (tree-friendly).
Columns in `NON_FEATURE_COLS` (`date`, `id`, `sales`, `transactions`) are never
fed to a model — `transactions` is same-day and would leak, so only its *lagged*
version is used.

**4. Model training.** A chronological split (train in the past, then validation,
then test at the very end) trains four models. Boosters early-stop on validation.

**5. Evaluation.** Rolling-origin backtest reports mean ± std metrics across folds;
per-family metrics show where the model is strong/weak; the best ML model by mean
backtest RMSE becomes the deployed model.

**6. Prediction pipeline.** For new (store, family, date) requests, `Forecaster`
appends the request to the historical `master`, rebuilds the identical features,
and predicts point sales + P10/P50/P90 intervals.

**7. Output generation.** Metrics CSVs, figures, `predictions.csv`/`forecast.csv`,
saved models, and `model_metadata.json` all land in `models/` and `outputs/`.

---

## 6. Dependency Graph

Arrows mean "imports / depends on". Lower items are more fundamental.

```
config.py        (leaf — depends on nothing)
utils.py         (leaf — depends on nothing)

data/data_loader.py            → utils
data/preprocessing.py          → utils
features/feature_engineering.py→ utils, config
modeling/model_training.py     → utils, config
modeling/evaluation.py         → utils, config
modeling/intervals.py          → utils, config
modeling/explain.py            → utils, config
visualization/eda.py           → utils, config
visualization/forecasting.py   → utils, config

modeling/backtest.py           → utils, config, modeling.model_training, modeling.evaluation
modeling/tuning.py             → config, modeling.model_training, modeling.evaluation

predict.py                     → config, features.feature_engineering, modeling.intervals

main.py  → config, utils, data.*, features.*, modeling.*, visualization.*   (imports everything)
app.py   → predict.Forecaster, modeling.explain
tests/*  → src modules + predict
```

**Key point for the viva:** `config.py` and `utils.py` are the foundation that
everything rests on. `main.py` sits at the very top and wires all the layers
together. Inference (`predict.py`) reuses the *feature* and *interval* layers so
that training and serving are guaranteed to build features the same way.

---

## 7. Important Functions (in simple language)

- **`load_data`** — opens the five CSV files and hands back five tables.
- **`merge_datasets`** — glues those tables into one big table, checking it didn't
  accidentally create extra rows.
- **`handle_missing_oil`** — fills in missing oil prices by drawing a smooth line
  through the gaps.
- **`preprocess_holidays`** — makes sure each date has exactly one holiday label,
  keeping the most important one (national beats local).
- **`create_lag_features`** — the heart of the project: for each store+product, it
  looks back 1/7/14/30 days and computes rolling averages **using only the past**.
- **`encode_categorical` / `_safe_transform`** — turn text categories into numbers;
  at prediction time, unseen categories map to 0 instead of crashing.
- **`generate_features` vs `transform_features`** — same feature steps; the first
  *learns* the encoders (training), the second *reuses* them (inference).
- **`time_series_split`** — cuts the timeline into past (train), recent (validation),
  and newest (test) so we never test on the past.
- **`seasonal_naive_predict`** — the "dumb but strong" baseline: predict what
  happened 7 days ago; if unknown, use yesterday; else 0.
- **`train_xgboost` / `train_lightgbm`** — fit the gradient-boosting models with
  early stopping so they stop when the validation error stops improving.
- **`build_linear_regression`** — a fair linear baseline that one-hot encodes real
  categories and scales numeric features.
- **`rolling_origin_backtest`** — tests every model on several time windows and
  averages the scores, so the winner is chosen on solid evidence.
- **`compute_metrics`** — computes MAE, RMSE, MAPE, R² (how wrong we are, in four
  different ways).
- **`per_family_metrics`** — shows accuracy per product family, not just overall.
- **`train_quantile_models` / `predict_intervals`** — produce a low/middle/high
  forecast band so you know how confident to be.
- **`global_summary` / `explain_row`** — SHAP: which features matter overall, and
  why one specific prediction came out the way it did.
- **`save_artifacts`** — writes the trained models and a metadata record to disk.
- **`Forecaster.predict`** — the one call the app/CLI use to get a forecast with
  its confidence band for any store/family/date.
- **`reduce_mem_usage`** — shrinks the table's memory footprint while keeping NaNs.

---

## 8. Interview / Viva Notes

### `main.py` (the pipeline)
- **Likely question:** "Walk me through what happens when you run the project."
- **Confident answer:** "`main.py` runs a 12-step pipeline: load → clean/merge →
  feature-engineer → EDA → walk-forward backtest → final split → train four models
  → evaluate → feature importance → prediction intervals → SHAP → save. It picks the
  best model by average backtest RMSE and saves everything to `models/` and `outputs/`."
- **Follow-ups:** Why this order? Why save intermediate parquet files? What runs first?

### `feature_engineering.py` (leakage safety — the star of the viva)
- **Likely question:** "How do you prevent data leakage?"
- **Confident answer:** "All lag and rolling features are computed **per store ×
  family** using `groupby().shift()`, and rolling stats shift by 1 *before*
  rolling, so a row for day *t* only uses data strictly before *t*. Early rows stay
  NaN instead of being filled with 0, and the boosters handle NaN natively. The
  same-day `transactions` column is never used directly — only its lagged version."
- **Follow-ups:** What is leakage and why is it dangerous? Why NaN and not 0? How do
  you *test* that there's no leakage? (Answer: `tests/test_leakage.py`.)

### `model_training.py` / `backtest.py` (evaluation)
- **Likely question:** "Why not just use a normal train/test split?"
- **Confident answer:** "It's time-series data, so we must split **chronologically**
  — never train on the future. And a single 30-day test can be lucky, so I use a
  **rolling-origin backtest**: several consecutive windows, reported as mean ± std.
  The seasonal-naive baseline is scored on the same folds so I can prove the ML
  models actually add value."
- **Follow-ups:** What is a seasonal-naive baseline? What is early stopping? Why RMSE?

### `evaluation.py` (metrics)
- **Likely question:** "Which metrics did you use and why?"
- **Confident answer:** "MAE (average error in units), RMSE (punishes big misses),
  MAPE (percentage error, ignoring zero-sales days), and R². I also report
  **per-family** metrics because a few high-volume families dominate the pooled
  numbers."
- **Follow-ups:** Why ignore zeros in MAPE? What does a negative R² mean?

### `intervals.py` (uncertainty)
- **Likely question:** "How do you express uncertainty?"
- **Confident answer:** "I train one LightGBM per quantile (0.1/0.5/0.9) using the
  quantile loss, giving a P10–P90 band. I sort the three outputs per row so the band
  never crosses, and I check empirical coverage is near 80% on the test set."
- **Follow-ups:** What is quantile regression? Why does a retailer care about a band?

### `explain.py` (SHAP)
- **Likely question:** "Can you explain a prediction?"
- **Confident answer:** "Yes — SHAP. Globally, a summary plot shows which features
  drive sales; locally, `explain_row` shows how each feature pushed one specific
  day's forecast up or down. The app renders this as a bar chart."
- **Follow-ups:** What are SHAP values? Global vs local explanation?

### `predict.py` (inference)
- **Likely question:** "How do you make sure training and serving match?"
- **Confident answer:** "`Forecaster` reuses the *same* `transform_features` code
  as training, with the *same* saved encoders. It appends the request to the
  historical data before building lags, so future dates only see the past. Unknown
  stores/families raise an error rather than silently predicting the wrong series."
- **Follow-ups:** What is train/serve skew? What happens for a brand-new future date?

### `app.py` (UI)
- **Likely question:** "How does the front end talk to the model?"
- **Confident answer:** "Streamlit runs Python directly — no separate API. The app
  calls the same `Forecaster.predict`, caches the loaded model, and draws the
  forecast, band, actuals, and a SHAP explanation with Plotly."
- **Follow-ups:** Why Streamlit? How is caching used?

### `config.py` (design)
- **Likely question:** "Why a central config?"
- **Confident answer:** "So every path and hyper-parameter lives in one place —
  no magic numbers scattered around. Tuning or tests can override a single source
  of truth, and the whole pipeline stays consistent."

### `tests/` (quality)
- **Likely question:** "How do you know the code is correct?"
- **Confident answer:** "pytest suite on a small synthetic dataset: it checks merge
  integrity, the fan-out guard, holiday dedup, the baseline, the forecaster's output
  schema, and — most importantly — that features never leak future data."

---

## 9. Overall Summary (the end-to-end story)

Imagine you manage hundreds of grocery stores, each selling dozens of product
families. Every day you must decide how much of each product to stock. This
project answers that question with a data-driven forecast.

It starts with **history**: years of daily sales, plus context — which items were
on promotion, which days were holidays, the national oil price, and store
characteristics. All of this is **cleaned and merged** into one big table, with
careful checks so nothing is accidentally duplicated.

Next, the raw columns are turned into **smart features**. The most important ones
describe recent behaviour: "how much did this exact product sell in this exact
store over the last week / two weeks / month?" These are built with strict care so
that a forecast for a given day **never peeks at that day or the future** — this
"no leakage" rule is the project's core correctness claim, and it is pinned down by
automated tests.

The system then **doesn't trust a single test**. It replays history in several
consecutive windows (a walk-forward backtest), trains four models each time — a
simple seasonal baseline, a linear model, XGBoost, and LightGBM — and compares
their average error. The best machine-learning model, chosen on this stable
evidence, becomes the one that gets deployed.

Crucially, the forecast is **not just a single number**. Each prediction comes with
a **confidence band** (a low, middle, and high estimate), so a manager knows whether
to trust it tightly or loosely. And each prediction can be **explained** with SHAP:
"the forecast is high because it's a salary-day weekend and sales were strong last
week." All of this is saved to disk.

Finally, the trained model is made **usable** two ways: a command-line tool for
automation, and a **web app** where anyone can pick a store, a product, and a date
range and instantly see the forecast, its confidence band, the actual sales where
known, and a plain explanation of what drove the number.

In one sentence: **this project forecasts daily retail demand per store and product,
does so honestly (no leakage, walk-forward tested), reports how confident it is,
explains itself, and ships as both a script and an interactive app.**
