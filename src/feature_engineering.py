"""
Feature engineering – temporal, holiday, promotion, lag/rolling, and encoding.
All lag/rolling features use shift(1) before rolling() to prevent data leakage.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


# ──────────────────────────────────────────────────────────────────────
# TEMPORAL FEATURES
# ──────────────────────────────────────────────────────────────────────
def create_temporal_features(df, logger=None):
    """Extract calendar features from the date column."""
    _log(logger, "Creating temporal features...")

    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['day'] = df['date'].dt.day
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['weekday'] = df['date'].dt.weekday  # 0=Mon, 6=Sun
    df['is_weekend'] = (df['weekday'] >= 5).astype(np.int8)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(np.int8)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(np.int8)

    # Salary days in Ecuador: 15th and last day of month
    df['is_salary_day'] = ((df['day'] == 15) | (df['is_month_end'] == 1)).astype(np.int8)

    return df


# ──────────────────────────────────────────────────────────────────────
# HOLIDAY FEATURES
# ──────────────────────────────────────────────────────────────────────
def create_holiday_features(df, logger=None):
    """Derive holiday-related features."""
    _log(logger, "Creating holiday features...")

    df['is_holiday'] = (df['holiday_type'] != 'Work Day').astype(np.int8)

    # Holiday strength: National(3) > Regional(2) > Local(1) > None(0)
    strength_map = {'National': 3, 'Regional': 2, 'Local': 1, 'None': 0}
    df['holiday_strength'] = df['holiday_locale'].map(strength_map).fillna(0).astype(np.int8)

    # Long weekend: holiday falls on Friday (4) or Monday (0)
    df['is_long_weekend'] = (
        (df['is_holiday'] == 1) & df['weekday'].isin([0, 4])
    ).astype(np.int8)

    return df


# ──────────────────────────────────────────────────────────────────────
# PROMOTION FEATURES
# ──────────────────────────────────────────────────────────────────────
def create_promotion_features(df, logger=None):
    """Create promotion-related features."""
    _log(logger, "Creating promotion features...")

    # Binary promotion flag
    df['promo_flag'] = (df['onpromotion'] > 0).astype(np.int8)

    # Promotion level (binned intensity)
    df['promotion_level'] = pd.cut(
        df['onpromotion'],
        bins=[-1, 0, 5, 20, 50, 1000],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    return df


# ──────────────────────────────────────────────────────────────────────
# LAG & ROLLING FEATURES
# ──────────────────────────────────────────────────────────────────────
def create_lag_features(df, logger=None):
    """
    Create historical lag and rolling features for sales.
    Grouped by (store_nbr, family) to avoid cross-contamination.
    All rolling features use shift(1) BEFORE rolling to prevent data leakage.
    """
    _log(logger, "Creating lag & rolling features (grouped by store × family)...")

    df = df.sort_values(['store_nbr', 'family', 'date']).reset_index(drop=True)
    g = df.groupby(['store_nbr', 'family'])['sales']

    # Lag features
    for lag in [1, 7, 14, 30]:
        df[f'sales_lag_{lag}'] = g.shift(lag)

    # Shifted sales (shift by 1 to avoid leakage, then compute rolling stats)
    shifted = g.shift(1)

    # Rolling mean
    for window in [7, 30]:
        df[f'sales_rolling_mean_{window}'] = (
            shifted.rolling(window=window, min_periods=1).mean()
        )

    # Rolling std (7-day)
    df['sales_rolling_std_7'] = (
        shifted.rolling(window=7, min_periods=2).std()
    )

    # Rolling median (7-day)
    df['sales_rolling_median_7'] = (
        shifted.rolling(window=7, min_periods=1).median()
    )

    # Fill NaNs from lag/rolling with 0 (safe default for sales)
    lag_roll_cols = [c for c in df.columns if 'lag_' in c or 'rolling_' in c]
    df[lag_roll_cols] = df[lag_roll_cols].fillna(0)

    return df


# ──────────────────────────────────────────────────────────────────────
# ENCODING
# ──────────────────────────────────────────────────────────────────────
def encode_categorical(df, logger=None):
    """
    Label-encode all categorical columns.
    Returns the modified DataFrame and a dict of fitted LabelEncoders.
    """
    _log(logger, "Encoding categorical variables (LabelEncoder)...")

    cat_cols = [
        'family', 'city', 'state', 'type',
        'holiday_type', 'holiday_locale',
        'holiday_locale_name', 'holiday_description',
    ]

    encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # Ensure transferred is int
    if 'transferred' in df.columns:
        df['transferred'] = df['transferred'].astype(int)

    return df, encoders


# ──────────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ──────────────────────────────────────────────────────────────────────
def generate_features(df, logger=None):
    """Run all feature engineering steps in order."""
    df = create_temporal_features(df, logger)
    df = create_holiday_features(df, logger)
    df = create_promotion_features(df, logger)
    df = create_lag_features(df, logger)
    df, encoders = encode_categorical(df, logger)

    # Final sanity check
    obj_cols = df.select_dtypes(include=['object']).columns.tolist()
    if obj_cols:
        _log(logger, f"WARNING: Object columns still remain: {obj_cols}")
    else:
        _log(logger, "All features are numeric. OK")

    return df, encoders


def _log(logger, msg):
    if logger:
        logger.info(msg)
    else:
        print(msg)
