"""
Time series feature engineering utilities.

Provides:
- Lag features of the target (e.g., Close_lag_1, Close_lag_5)
- Rolling statistics (mean, std, min, max)

All features are constructed using only past information to avoid
future data leakage in forecasting setups.
"""

import pandas as pd
import numpy as np
from typing import List, Sequence


def add_target_lag_features(
    df: pd.DataFrame,
    target_column: str = "Close",
    lags: Sequence[int] = (1, 5, 10, 20),
    prefix: str = None,
) -> pd.DataFrame:
    """
    Add lag features of the target column.

    Each lag k creates a column: f"{prefix or target_column}_lag_{k}".

    Args:
        df: Input DataFrame (must be time-ordered).
        target_column: Name of the target column to lag.
        lags: Iterable of lag integers (in time steps).
        prefix: Optional prefix for new columns. Defaults to target_column.

    Returns:
        DataFrame with lagged target features added.
    """
    df = df.copy()
    base = prefix or target_column

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")

    for k in lags:
        if k <= 0:
            continue
        col_name = f"{base}_lag_{k}"
        df[col_name] = df[target_column].shift(k)

    return df


def add_rolling_statistics(
    df: pd.DataFrame,
    target_column: str = "Close",
    windows: Sequence[int] = (5, 20, 60),
    stats: Sequence[str] = ("mean", "std"),
    min_periods: int = 1,
    center: bool = False,
) -> pd.DataFrame:
    """
    Add rolling window statistics for the target column.

    Uses past-only windows, i.e. rolling().<stat>() which by default
    uses data up to the current index (no future information).

    Args:
        df: Input DataFrame (must be time-ordered).
        target_column: Name of the column to compute rolling stats on.
        windows: Iterable of window sizes (in time steps).
        stats: Iterable of statistics to compute ('mean', 'std', 'min', 'max').
        min_periods: Minimum observations in window required to have a value.
        center: Whether to set the labels at the center of the window.

    Returns:
        DataFrame with rolling statistics features added.
    """
    df = df.copy()

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")

    valid_stats = {"mean", "std", "min", "max"}
    stats = [s for s in stats if s in valid_stats]

    for w in windows:
        if w <= 0:
            continue
        roll = df[target_column].rolling(window=w, min_periods=min_periods, center=center)
        for s in stats:
            col_name = f"{target_column}_roll_{s}_{w}"
            if s == "mean":
                df[col_name] = roll.mean()
            elif s == "std":
                df[col_name] = roll.std()
            elif s == "min":
                df[col_name] = roll.min()
            elif s == "max":
                df[col_name] = roll.max()

    return df



