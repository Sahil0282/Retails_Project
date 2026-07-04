"""
Data preprocessing – date conversion, missing-value handling,
holiday processing, and dataset merging.

Data-integrity checks use ``raise ValueError`` (not bare ``assert``, which is
stripped under ``python -O``).
"""
import pandas as pd
import numpy as np

from src.utils import log as _log


def convert_dates(df_list, date_column="date", logger=None):
    """Convert the date column to datetime for every DataFrame in the list."""
    _log(logger, f"Converting '{date_column}' to datetime...")
    for df in df_list:
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
    return df_list


def handle_missing_oil(oil, logger=None):
    """Interpolate interior oil-price gaps, then forward/backward fill edges."""
    _log(logger, "Handling missing oil prices (interpolate → ffill → bfill)...")
    oil = oil.sort_values("date").reset_index(drop=True)
    oil["dcoilwtico"] = (
        oil["dcoilwtico"].interpolate(method="linear").ffill().bfill()
    )
    _log(logger, f"  Oil missing after fix: {oil['dcoilwtico'].isnull().sum()}")
    return oil


def preprocess_holidays(holidays_events, logger=None):
    """
    Process holidays while preserving maximum information:
      1. Keep ALL holiday rows (including transferred ones).
      2. Engineer an 'is_transferred_holiday' flag.
      3. For dates with multiple events keep the highest-priority
         (National > Regional > Local) row.
    """
    _log(logger, "Preprocessing holidays (preserving transferred holidays)...")
    holidays_events = holidays_events.copy()
    holidays_events["is_transferred_holiday"] = holidays_events["transferred"].astype(int)

    locale_priority = {"National": 1, "Regional": 2, "Local": 3}
    holidays_events["_priority"] = holidays_events["locale"].map(locale_priority)

    holidays_events = holidays_events.sort_values(["date", "_priority"])
    holidays_events = holidays_events.drop_duplicates(subset=["date"], keep="first")
    holidays_events = holidays_events.drop(columns=["_priority"])

    holidays_events = holidays_events.rename(columns={
        "type": "holiday_type",
        "locale": "holiday_locale",
        "locale_name": "holiday_locale_name",
        "description": "holiday_description",
    })

    _log(logger, f"  Holidays after dedup: {holidays_events.shape[0]} unique dates")
    return holidays_events


def _check_rows(actual, expected, step):
    """Raise if a merge changed the row count (guards against fan-out)."""
    if actual != expected:
        raise ValueError(
            f"Row count changed after {step} merge: expected {expected:,}, got {actual:,}"
        )


def merge_datasets(train, stores, transactions, holidays_events, oil, logger=None):
    """
    Merge all datasets into a single MASTER (merged, pre-feature-engineering)
    DataFrame. Merge order: train → stores → transactions → oil → holidays.

    The same-day ``transactions`` column is retained here only so that a
    *lagged* transactions feature can be built later; it is dropped before any
    model sees it (see config.NON_FEATURE_COLS).
    """
    _log(logger, f"Merging datasets (train rows: {len(train):,})...")
    expected_rows = len(train)

    master = train.merge(stores, on="store_nbr", how="left")
    _check_rows(len(master), expected_rows, "stores")
    _log(logger, f"  + stores  → {master.shape}")

    master = master.merge(transactions, on=["date", "store_nbr"], how="left")
    _check_rows(len(master), expected_rows, "transactions")
    # Impute missing daily transactions with the store's historical median.
    store_median_txn = master.groupby("store_nbr")["transactions"].transform("median")
    master["transactions"] = master["transactions"].fillna(store_median_txn).fillna(0)
    _log(logger, f"  + transactions → {master.shape}")

    master = master.merge(oil, on="date", how="left")
    _check_rows(len(master), expected_rows, "oil")
    master = master.sort_values("date")
    master["dcoilwtico"] = master["dcoilwtico"].ffill().bfill()
    _log(logger, f"  + oil → {master.shape}")

    master = master.merge(holidays_events, on="date", how="left")
    _check_rows(len(master), expected_rows, "holidays")

    master["holiday_type"] = master["holiday_type"].fillna("Work Day")
    master["holiday_locale"] = master["holiday_locale"].fillna("None")
    master["holiday_locale_name"] = master["holiday_locale_name"].fillna("None")
    master["holiday_description"] = master["holiday_description"].fillna("None")
    master["transferred"] = master["transferred"].fillna(False).astype(int)
    master["is_transferred_holiday"] = master["is_transferred_holiday"].fillna(0).astype(int)
    _log(logger, f"  + holidays → {master.shape}")

    dupes = master.duplicated().sum()
    if dupes > 0:
        master = master.drop_duplicates()
        _log(logger, f"  Dropped {dupes} duplicate rows.")

    master = master.sort_values("date").reset_index(drop=True)
    _log(logger, f"Master dataset shape: {master.shape}")
    return master
