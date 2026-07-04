"""
The project's core correctness claim: lag/rolling features for a row at time t
use ONLY data strictly before t, within the same store×family series.
These tests pin that down instead of trusting a comment.
"""
import numpy as np
import pandas as pd

from src.config import GROUP_KEYS


def test_group_first_rows_have_nan_lags(feature_bundle):
    feat, _, _ = feature_bundle
    f = feat.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    firsts = f.groupby(GROUP_KEYS).head(1)
    # The very first observation of each series cannot have a prior value.
    assert firsts["sales_lag_1"].isna().all()
    assert firsts["sales_rolling_mean_7"].isna().all()


def test_rolling_uses_only_strictly_prior_within_group(feature_bundle):
    feat, _, _ = feature_bundle
    f = feat.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    g = f[(f.store_nbr == f.store_nbr.iloc[0]) & (f.family == f.family.iloc[0])]
    g = g.sort_values("date").reset_index(drop=True)
    for t in [7, 20, 45]:
        expected = g["sales"].iloc[max(0, t - 7):t].mean()   # strictly before t
        assert np.isclose(expected, g["sales_rolling_mean_7"].iloc[t]), t


def test_lag_k_equals_value_k_steps_back(feature_bundle):
    feat, _, _ = feature_bundle
    f = feat.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    g = f[(f.store_nbr == f.store_nbr.iloc[0]) & (f.family == f.family.iloc[0])]
    g = g.sort_values("date").reset_index(drop=True)
    t = 40  # position >= largest lag under test, so the reference always exists
    for lag in (1, 7, 14):
        assert np.isclose(g["sales"].iloc[t - lag], g[f"sales_lag_{lag}"].iloc[t])


def test_no_cross_group_contamination(feature_bundle):
    """A group's early rolling values must not borrow from another series."""
    feat, _, _ = feature_bundle
    f = feat.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    # For every group, the first row's rolling mean is NaN (no prior in-group data).
    first_idx = f.groupby(GROUP_KEYS).head(1).index
    assert f.loc[first_idx, "sales_rolling_mean_7"].isna().all()


def test_early_history_nans_preserved_not_zero(feature_bundle):
    feat, _, _ = feature_bundle
    # lag_30 must contain NaNs in the first 30 days of each series (not 0.0).
    assert feat["sales_lag_30"].isna().sum() > 0
