# Architecture

End-to-end flow of the retail demand forecasting system, from raw Kaggle CSVs
to a served, explainable forecast.

## Pipeline overview

```mermaid
flowchart TD
    subgraph ingest [1. Ingest]
        A[data/*.csv<br/>train, stores, transactions,<br/>holidays, oil] --> B[data_loader.py]
    end

    subgraph prep [2. Clean & integrate]
        B --> C[preprocessing.py<br/>dates · oil interpolate<br/>holiday priority dedup<br/>row-count-guarded merges]
        C --> M[(master_dataset.parquet<br/>merged, pre-features)]
    end

    subgraph feats [3. Feature engineering]
        M --> D[feature_engineering.py<br/>calendar · holiday · promo<br/>LEAKAGE-SAFE lags/rollings<br/>per store x family<br/>lagged transactions]
        D --> F[(feature_engineered_dataset.parquet)]
    end

    F --> E[visualization.py<br/>EDA figures]

    subgraph eval [4. Honest evaluation]
        F --> G[backtest.py<br/>rolling-origin CV, N folds<br/>Naive vs LR vs XGB vs LGBM<br/>mean +/- std]
        G --> H{best model<br/>by mean RMSE}
    end

    subgraph train [5. Final models]
        F --> I[model_training.py<br/>chronological split<br/>train 4 models]
        I --> J[evaluation.py<br/>pooled + per-family metrics<br/>feature importance]
        I --> K[intervals.py<br/>quantile LGBM P10/P50/P90]
        I --> L[explain.py<br/>SHAP global + local]
    end

    H --> N[forecasting.py<br/>save_artifacts]
    K --> N
    J --> N
    N --> O[(models/best_model.pkl<br/>quantile_models.pkl<br/>label_encoders.pkl<br/>model_metadata.json)]

    subgraph serve [6. Serve]
        O --> P[predict.py<br/>Forecaster: rebuild features<br/>from history -> point + interval]
        P --> Q[app.py<br/>Streamlit: pick store/family/date<br/>forecast + band + SHAP]
    end

    F -.optional.-> T[tuning.py<br/>Optuna search]
    T -.best params.-> I
```

## Modules

| Module | Responsibility |
|--------|----------------|
| `src/config.py` | Single source of truth: paths, feature lists, split sizes, hyper-params. |
| `src/data_loader.py` | Read the five raw CSVs; basic schema/EDA logging. |
| `src/preprocessing.py` | Date parsing, oil interpolation, holiday priority dedup, guarded merges → **master**. |
| `src/feature_engineering.py` | Calendar/holiday/promo features + **leakage-safe** lag/rolling (group-aware, `shift(1)` before rolling), lagged transactions, encoding. Also `transform_features()` for inference. |
| `src/visualization.py` | EDA figure suite. |
| `src/backtest.py` | Rolling-origin (walk-forward) CV; mean ± std per model. |
| `src/model_training.py` | Feature/target assembly, chronological split, seasonal-naive baseline, LR (one-hot + impute), XGBoost, LightGBM. |
| `src/evaluation.py` | Metrics, model comparison, **per-family** breakdown, feature importance. |
| `src/intervals.py` | Quantile LightGBM → P10/P50/P90 prediction bands. |
| `src/explain.py` | SHAP global summary + single-row explanation. |
| `src/forecasting.py` | Forecast/residual plots; persist models + `model_metadata.json`. |
| `src/tuning.py` | Optional Optuna hyper-parameter search. |
| `main.py` | Orchestrates stages 1–5. |
| `predict.py` | `Forecaster` — load artefacts, rebuild features, return point + interval. |
| `app.py` | Streamlit forecasting tool with SHAP. |
| `tests/` | Leakage guarantee, merge integrity, baseline, inference schema. |

## Key design decisions

- **Leakage safety is structural, not incidental.** Lags use group-aware
  `shift`; rolling stats `shift(1)` *within* each store×family group before
  rolling, so day *t* never sees day *t* or another series. Pinned by tests.
- **The naive baseline is first-class.** Every ML model is scored against
  "same day last week" on identical folds, so value-add is provable.
- **Uncertainty ships with the forecast.** Quantile models give a P10–P90 band.
- **Deployability.** `predict.py` rebuilds the exact feature pipeline from
  history using the *saved* encoders, so the model serves real (store, family,
  date) requests — not just a static backtest.
```
