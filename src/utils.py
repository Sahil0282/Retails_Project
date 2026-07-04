"""
Utility functions for logging, memory optimization, and path management.
"""
import logging
import os
import numpy as np
import pandas as pd


def setup_logger(name, log_file, level=logging.INFO):
    """
    Set up a named logger with both file and console handlers.
    Prevents duplicate handlers if called multiple times.
    """
    logger = logging.getLogger(name)

    # Prevent adding duplicate handlers on re-run
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')

    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def reduce_mem_usage(df, logger=None):
    """
    Iterate through all numeric columns and downcast to the smallest
    dtype that can hold the data, reducing memory footprint significantly.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    _log(logger, f'Memory usage: {start_mem:.2f} MB')

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        c_min, c_max = df[col].min(), df[col].max()

        if pd.api.types.is_integer_dtype(df[col]):
            for dtype in [np.int8, np.int16, np.int32, np.int64]:
                if c_min >= np.iinfo(dtype).min and c_max <= np.iinfo(dtype).max:
                    df[col] = df[col].astype(dtype)
                    break
        else:
            # Use float32 as minimum (float16 causes issues with sklearn)
            if c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)
            else:
                df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    reduction = 100 * (start_mem - end_mem) / start_mem if start_mem > 0 else 0
    _log(logger, f'Memory after optimization: {end_mem:.2f} MB (-{reduction:.1f}%)')

    return df


def _log(logger, msg):
    """Helper to log or print."""
    if logger:
        logger.info(msg)
    else:
        print(msg)
