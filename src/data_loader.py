"""
Data loading module – reads all CSV datasets and displays basic EDA statistics.
"""
import os
import sys
import pandas as pd

from src.utils import log as _log


def load_data(data_dir, logger=None):
    """
    Load all five CSV files from the given directory.
    Returns: train, stores, transactions, holidays_events, oil DataFrames.
    """
    _log(logger, "Loading datasets...")

    files = {
        "train": "train.csv",
        "stores": "stores.csv",
        "transactions": "transactions.csv",
        "holidays_events": "holidays_events.csv",
        "oil": "oil.csv",
    }

    try:
        dfs = {}
        for key, filename in files.items():
            path = os.path.join(data_dir, filename)
            dfs[key] = pd.read_csv(path)
            _log(logger, f"  Loaded {filename}: {dfs[key].shape}")

        _log(logger, "All datasets loaded successfully.")
        return (dfs["train"], dfs["stores"], dfs["transactions"],
                dfs["holidays_events"], dfs["oil"])

    except FileNotFoundError as e:
        _log(logger, f"ERROR: {e}")
        _log(logger, "Raw data missing — run:  python data/download_data.py")
        sys.exit(1)


def display_basic_info(df, name, logger=None):
    """Print shape, dtypes, missing values, and duplicates for a DataFrame."""
    _log(logger, f"\n{'='*60}")
    _log(logger, f"  Dataset: {name}")
    _log(logger, f"{'='*60}")
    _log(logger, f"Shape: {df.shape}")
    _log(logger, f"Columns: {list(df.columns)}")
    _log(logger, f"Missing values:\n{df.isnull().sum().to_string()}")
    _log(logger, f"Duplicate rows: {df.duplicated().sum()}")
    _log(logger, f"Dtypes:\n{df.dtypes.to_string()}")
