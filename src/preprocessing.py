"""
Data preprocessing – date conversion, missing-value handling,
holiday processing, and dataset merging.
"""
import pandas as pd
import numpy as np


def convert_dates(df_list, date_column='date', logger=None):
    """Convert the date column to datetime for every DataFrame in the list."""
    _log(logger, f"Converting '{date_column}' to datetime...")
    for df in df_list:
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
    return df_list


def handle_missing_oil(oil, logger=None):
    """
    Handle missing oil prices:
      1. Linear interpolation for interior gaps.
      2. Forward-fill + backward-fill for edges.
    """
    _log(logger, "Handling missing oil prices (interpolate → ffill → bfill)...")
    oil = oil.sort_values('date').reset_index(drop=True)
    oil['dcoilwtico'] = (
        oil['dcoilwtico']
        .interpolate(method='linear')
        .ffill()
        .bfill()
    )
    _log(logger, f"  Oil missing after fix: {oil['dcoilwtico'].isnull().sum()}")
    return oil


def preprocess_holidays(holidays_events, logger=None):
    """
    Process holidays while preserving maximum information.
    
    Instead of blindly dropping transferred holidays, we:
      1. Keep ALL holiday rows (including transferred ones).
      2. Engineer an 'is_transferred_holiday' flag.
      3. For dates with multiple events, keep the highest-priority
         (National > Regional > Local) and aggregate information.
    """
    _log(logger, "Preprocessing holidays (preserving transferred holidays)...")

    # Flag transferred holidays before any filtering
    holidays_events = holidays_events.copy()
    holidays_events['is_transferred_holiday'] = holidays_events['transferred'].astype(int)

    # Priority: National > Regional > Local
    locale_priority = {'National': 1, 'Regional': 2, 'Local': 3}
    holidays_events['_priority'] = holidays_events['locale'].map(locale_priority)

    # Sort so highest priority (lowest number) comes first per date
    holidays_events = holidays_events.sort_values(['date', '_priority'])

    # For each date, keep the highest priority row
    holidays_events = holidays_events.drop_duplicates(subset=['date'], keep='first')
    holidays_events = holidays_events.drop(columns=['_priority'])

    # Rename to avoid column collisions with stores' 'type' column
    holidays_events = holidays_events.rename(columns={
        'type': 'holiday_type',
        'locale': 'holiday_locale',
        'locale_name': 'holiday_locale_name',
        'description': 'holiday_description',
    })

    _log(logger, f"  Holidays after dedup: {holidays_events.shape[0]} unique dates")
    return holidays_events


def merge_datasets(train, stores, transactions, holidays_events, oil, logger=None):
    """
    Merge all datasets into a single master DataFrame.
    Merge order: train → stores → transactions → oil → holidays.
    Validates row counts after every merge.
    """
    _log(logger, f"Merging datasets (train rows: {len(train):,})...")
    expected_rows = len(train)

    # 1. Merge with stores (on store_nbr)
    master = train.merge(stores, on='store_nbr', how='left')
    assert len(master) == expected_rows, "Row count changed after stores merge!"
    _log(logger, f"  + stores  → {master.shape}")

    # 2. Merge with transactions (on date + store_nbr)
    master = master.merge(transactions, on=['date', 'store_nbr'], how='left')
    assert len(master) == expected_rows, "Row count changed after transactions merge!"
    # Fill missing transactions with median for the store (statistically appropriate)
    store_median_txn = master.groupby('store_nbr')['transactions'].transform('median')
    master['transactions'] = master['transactions'].fillna(store_median_txn).fillna(0)
    _log(logger, f"  + transactions → {master.shape}")

    # 3. Merge with oil (on date)
    master = master.merge(oil, on='date', how='left')
    assert len(master) == expected_rows, "Row count changed after oil merge!"
    # Forward-fill and backward-fill oil (weekends/holidays have no oil price)
    master = master.sort_values('date')
    master['dcoilwtico'] = master['dcoilwtico'].ffill().bfill()
    _log(logger, f"  + oil → {master.shape}")

    # 4. Merge with holidays (on date)
    master = master.merge(holidays_events, on='date', how='left')
    assert len(master) == expected_rows, "Row count changed after holidays merge!"

    # Fill non-holiday dates
    master['holiday_type'] = master['holiday_type'].fillna('Work Day')
    master['holiday_locale'] = master['holiday_locale'].fillna('None')
    master['holiday_locale_name'] = master['holiday_locale_name'].fillna('None')
    master['holiday_description'] = master['holiday_description'].fillna('None')
    master['transferred'] = master['transferred'].fillna(False).astype(int)
    master['is_transferred_holiday'] = master['is_transferred_holiday'].fillna(0).astype(int)
    _log(logger, f"  + holidays → {master.shape}")

    # Final duplicate check
    dupes = master.duplicated().sum()
    if dupes > 0:
        master = master.drop_duplicates()
        _log(logger, f"  Dropped {dupes} duplicate rows.")

    _log(logger, f"Master dataset shape: {master.shape}")
    return master


def _log(logger, msg):
    if logger:
        logger.info(msg)
    else:
        print(msg)
