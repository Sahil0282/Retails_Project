"""
Utility functions: the single shared ``log`` helper (previously copy-pasted
into every module), logger setup, and memory optimisation.
"""
import logging
import os
import numpy as np
import pandas as pd


def log(logger, msg):
    """Log through the given logger, or fall back to ``print``.

    This is the one canonical implementation — every other module imports it
    (``from src.utils import log as _log``) instead of redefining it.
    """
    if logger:
        logger.info(msg)
    else:
        print(msg)


# Backwards-compatible alias so existing ``_log(logger, msg)`` call sites work.
_log = log


def setup_logger(name, log_file, level=logging.INFO):
    """
    Set up a named logger with both file and console handlers.
    Prevents duplicate handlers if called multiple times.
    """
    logger = logging.getLogger(name)
    if logger.handlers:                       # avoid duplicate handlers on re-run
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def reduce_mem_usage(df, logger=None):
    """
    Downcast numeric columns to the smallest safe dtype to cut memory use.

    NOTE: NaNs are preserved — integer columns that contain NaN stay float
    (pandas cannot hold NaN in a plain int column), so leakage-safe lag/rolling
    features keep their missing markers for the tree models.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    log(logger, f"Memory usage: {start_mem:.2f} MB")

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        c_min, c_max = df[col].min(), df[col].max()
        if pd.isna(c_min) or pd.isna(c_max):
            # Column has NaNs — keep it float32 so the missing markers survive.
            df[col] = df[col].astype(np.float32)
            continue

        if pd.api.types.is_integer_dtype(df[col]):
            for dtype in [np.int8, np.int16, np.int32, np.int64]:
                if c_min >= np.iinfo(dtype).min and c_max <= np.iinfo(dtype).max:
                    df[col] = df[col].astype(dtype)
                    break
        else:
            if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)
            else:
                df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    reduction = 100 * (start_mem - end_mem) / start_mem if start_mem > 0 else 0
    log(logger, f"Memory after optimization: {end_mem:.2f} MB (-{reduction:.1f}%)")
    return df
