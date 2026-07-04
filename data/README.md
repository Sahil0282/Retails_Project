# `data/` — raw input data

The raw Kaggle competition CSVs live here at runtime but are **git-ignored**
(they are large and belong to Kaggle). The repository only tracks this README
and the download helper.

## How to get the data

```bash
# From the project root, with dependencies installed:
python data/download_data.py
```

This pulls the [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
competition data into this folder. You must first:

1. Create a Kaggle API token (`~/.kaggle/kaggle.json`) at
   <https://www.kaggle.com/settings>.
2. Accept the competition rules on the competition page.

## Expected files

| File | Description |
|------|-------------|
| `train.csv` | Historical daily unit sales per store × product family, plus `onpromotion`. |
| `test.csv` | Future dates to forecast (no target). |
| `transactions.csv` | Daily transaction counts per store. |
| `stores.csv` | Store metadata (city, state, type, cluster). |
| `holidays_events.csv` | National/regional/local holidays and events. |
| `oil.csv` | Daily WTI oil price (macro-economic proxy for Ecuador). |
| `sample_submission.csv` | Kaggle submission template. |

The pipeline (`main.py`) reads these files from `data/`.
