"""
Central configuration — paths, feature definitions, split sizes and model
hyper-parameters. Keeping these in one place removes the magic numbers that
were previously scattered across the pipeline and lets the tuning stage or the
tests override a single source of truth.
"""
from __future__ import annotations

# ── Paths ────────────────────────────────────────────────────────────────
DATA_DIR = "data"
OUTPUT_DIR = "outputs"
FIG_DIR = "outputs/figures"
MODEL_DIR = "models"
LOG_FILE = "outputs/retail_forecast.log"

# ── Reproducibility ──────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Feature engineering ──────────────────────────────────────────────────
TARGET = "sales"
GROUP_KEYS = ["store_nbr", "family"]          # a series = one store × one family
SALES_LAGS = [1, 7, 14, 30]
SALES_ROLL_WINDOWS = [7, 30]
TXN_LAG = 7                                    # lagged transactions (no leakage)
TXN_ROLL_WINDOW = 7
SEASONAL_LAG = 7                               # naive baseline = sales 7 days ago

# Columns that must never enter a model (identifiers / leakage / raw target).
# `transactions` is contemporaneous (only known after the day) → dropped; a
# lagged version is engineered instead.
NON_FEATURE_COLS = ["date", "id", "sales", "transactions"]

# Genuine categorical columns (label-encoded for trees, one-hot for the
# linear model regardless of cardinality).
CATEGORICAL_COLS = [
    "family", "city", "state", "type", "cluster",
    "holiday_type", "holiday_locale", "promotion_level", "store_nbr",
]

# ── Chronological split / backtest ───────────────────────────────────────
TEST_DAYS = 30          # final hold-out horizon (single reported split)
VAL_DAYS = 30           # early-stopping validation window
N_SPLITS = 5            # rolling-origin (walk-forward) folds
FOLD_HORIZON_DAYS = 30  # each backtest fold forecasts this many days

# ── Quantiles for prediction intervals ───────────────────────────────────
QUANTILES = [0.1, 0.5, 0.9]

# ── Model hyper-parameters (overridable by the Optuna stage) ─────────────
XGB_PARAMS = dict(
    n_estimators=500, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    reg_alpha=0.1, reg_lambda=1.0, tree_method="hist",
    random_state=RANDOM_STATE,
)

LGB_PARAMS = dict(
    n_estimators=500, learning_rate=0.05, max_depth=7, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
    reg_alpha=0.1, reg_lambda=1.0, force_col_wise=True,
    random_state=RANDOM_STATE, verbosity=-1,
)

EARLY_STOPPING_ROUNDS = 20
