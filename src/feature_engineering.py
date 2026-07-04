"""
Feature engineering – temporal, holiday, promotion, lag/rolling, and encoding.

Leakage safety (the project's core correctness claim):
  * Lag features use groupby.shift, which respects store×family boundaries.
  * Rolling features shift(1) *within each group* BEFORE rolling, so the value
    for day t never includes day t (or any other series' data).
  * Early-history lags/rollings are left as NaN (NOT filled with 0, which would
    fake "zero sales"). XGBoost/LightGBM handle NaN natively; the linear model
    imputes them in its own pipeline.
  * The contemporaneous `transactions` count is never used as-is; only lagged /
    rolling transactions enter the models.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.utils import log as _log
from src.config import (
    GROUP_KEYS, SALES_LAGS, SALES_ROLL_WINDOWS, TXN_LAG, TXN_ROLL_WINDOW,
)


# ── TEMPORAL ─────────────────────────────────────────────────────────────
def create_temporal_features(df, logger=None):
    """Extract calendar features from the date column."""
    _log(logger, "Creating temporal features...")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day"] = df["date"].dt.day
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["weekday"] = df["date"].dt.weekday                    # 0=Mon, 6=Sun
    df["is_weekend"] = (df["weekday"] >= 5).astype(np.int8)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(np.int8)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(np.int8)
    # Salary days in Ecuador: 15th and last day of month.
    df["is_salary_day"] = ((df["day"] == 15) | (df["is_month_end"] == 1)).astype(np.int8)
    return df


# ── HOLIDAY ──────────────────────────────────────────────────────────────
def create_holiday_features(df, logger=None):
    """Derive holiday-related features."""
    _log(logger, "Creating holiday features...")
    df["is_holiday"] = (df["holiday_type"] != "Work Day").astype(np.int8)
    strength_map = {"National": 3, "Regional": 2, "Local": 1, "None": 0}
    df["holiday_strength"] = df["holiday_locale"].map(strength_map).fillna(0).astype(np.int8)
    df["is_long_weekend"] = (
        (df["is_holiday"] == 1) & df["weekday"].isin([0, 4])
    ).astype(np.int8)
    return df


# ── PROMOTION ────────────────────────────────────────────────────────────
def create_promotion_features(df, logger=None):
    """Create promotion-related features."""
    _log(logger, "Creating promotion features...")
    df["promo_flag"] = (df["onpromotion"] > 0).astype(np.int8)
    df["promotion_level"] = pd.cut(
        df["onpromotion"],
        bins=[-1, 0, 5, 20, 50, 1000],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)
    return df


# ── LAG & ROLLING (leakage-safe, group-aware) ────────────────────────────
def _grouped_rolling(df, shifted_col, window, stat, min_periods):
    """Rolling stat computed WITHIN each store×family group on a pre-shifted
    column, returned aligned to ``df``'s index (never crosses group edges)."""
    r = df.groupby(GROUP_KEYS, sort=False)[shifted_col].rolling(
        window=window, min_periods=min_periods
    )
    out = getattr(r, stat)()
    # groupby().rolling() yields a MultiIndex (group keys..., original index);
    # drop the group levels so it realigns to df on the original index.
    return out.reset_index(level=list(range(len(GROUP_KEYS))), drop=True)


def create_lag_features(df, logger=None):
    """Historical lag and rolling features for sales and transactions."""
    _log(logger, "Creating lag & rolling features (grouped by store × family)...")
    df = df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    grp = df.groupby(GROUP_KEYS, sort=False)

    # Sales lags — groupby.shift respects group boundaries.
    for lag in SALES_LAGS:
        df[f"sales_lag_{lag}"] = grp["sales"].shift(lag)

    # Sales rolling stats — shift(1) within group, THEN roll within group.
    df["_s1"] = grp["sales"].shift(1)
    for window in SALES_ROLL_WINDOWS:
        df[f"sales_rolling_mean_{window}"] = _grouped_rolling(df, "_s1", window, "mean", 1)
    df["sales_rolling_std_7"] = _grouped_rolling(df, "_s1", 7, "std", 2)
    df["sales_rolling_median_7"] = _grouped_rolling(df, "_s1", 7, "median", 1)

    # Leakage-safe transactions features (contemporaneous value never used).
    df[f"transactions_lag_{TXN_LAG}"] = grp["transactions"].shift(TXN_LAG)
    df["_t1"] = grp["transactions"].shift(1)
    df[f"transactions_rolling_mean_{TXN_ROLL_WINDOW}"] = _grouped_rolling(
        df, "_t1", TXN_ROLL_WINDOW, "mean", 1
    )

    df = df.drop(columns=["_s1", "_t1"])
    # NOTE: NaNs are deliberately preserved (see module docstring).
    return df


# ── ENCODING ─────────────────────────────────────────────────────────────
LABEL_COLS = [
    "family", "city", "state", "type",
    "holiday_type", "holiday_locale",
    "holiday_locale_name", "holiday_description",
]


def _safe_transform(le, values):
    """LabelEncoder.transform that maps unseen categories to 0 instead of
    raising — needed at inference time for e.g. a new holiday description."""
    known = {c: i for i, c in enumerate(le.classes_)}
    return np.asarray([known.get(v, 0) for v in values], dtype=np.int64)


def encode_categorical(df, logger=None, encoders=None):
    """Label-encode object/categorical columns for the tree models.

    ``encoders=None`` → fit fresh encoders (training path).
    ``encoders`` given → transform with them (inference path), tolerating
    unseen categories. Returns (df, encoders).
    """
    _log(logger, "Encoding categorical variables (LabelEncoder)...")
    fitting = encoders is None
    if fitting:
        encoders = {}
    for col in LABEL_COLS:
        if col not in df.columns:
            continue
        vals = df[col].astype(str)
        if fitting:
            le = LabelEncoder()
            df[col] = le.fit_transform(vals)
            encoders[col] = le
        elif col in encoders:
            df[col] = _safe_transform(encoders[col], vals)

    if "transferred" in df.columns:
        df["transferred"] = df["transferred"].astype(int)
    return df, encoders


def transform_features(df, encoders, logger=None):
    """Inference-time feature builder: same steps as ``generate_features`` but
    encodes categoricals with pre-fitted ``encoders`` (no refitting)."""
    df = create_temporal_features(df, logger)
    df = create_holiday_features(df, logger)
    df = create_promotion_features(df, logger)
    df = create_lag_features(df, logger)
    df, _ = encode_categorical(df, logger, encoders=encoders)
    return df


# ── ORCHESTRATOR ─────────────────────────────────────────────────────────
def generate_features(df, logger=None):
    """Run all feature engineering steps in order."""
    df = create_temporal_features(df, logger)
    df = create_holiday_features(df, logger)
    df = create_promotion_features(df, logger)
    df = create_lag_features(df, logger)
    df, encoders = encode_categorical(df, logger)

    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if obj_cols:
        _log(logger, f"WARNING: Object columns still remain: {obj_cols}")
    else:
        _log(logger, "All non-date features are numeric. OK")
    return df, encoders
