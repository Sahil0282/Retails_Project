"""
Central configuration — paths, feature definitions, split sizes and model
hyper-parameters. Keeping these in one place removes the magic numbers that
were previously scattered across the pipeline and lets the tuning stage or the
tests override a single source of truth.
"""
from __future__ import annotations

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
FIG_DIR = "outputs/figures"
MODEL_DIR = "models"
LOG_FILE = "outputs/retail_forecast.log"

RANDOM_STATE = 42

TARGET = "sales"
GROUP_KEYS = ["store_nbr", "family"]
SALES_LAGS = [1, 7, 14, 30]
SALES_ROLL_WINDOWS = [7, 30]
TXN_LAG = 7
TXN_ROLL_WINDOW = 7
SEASONAL_LAG = 7

NON_FEATURE_COLS = ["date", "id", "sales", "transactions"]

CATEGORICAL_COLS = [
    "family", "city", "state", "type", "cluster",
    "holiday_type", "holiday_locale", "promotion_level", "store_nbr",
]

TEST_DAYS = 30
VAL_DAYS = 30
N_SPLITS = 5
FOLD_HORIZON_DAYS = 30

QUANTILES = [0.1, 0.5, 0.9]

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
