"""
Signal construction for quantitative research.

This module creates trading signals (momentum, mean-reversion, trend)
for research and analysis purposes only - NOT for trading execution.
"""

import pandas as pd
import numpy as np


def compute_momentum_signal(
    df: pd.DataFrame,
    close_col: str = 'Close',
    window: int = 20
) -> pd.Series:
    """
    Compute momentum signal: rate of change over specified window.
    
    Signal = (Close_t - Close_{t-window}) / Close_{t-window}
    
    Args:
        df: DataFrame with price data
        close_col: Name of closing price column
        window: Lookback window in days
    
    Returns:
        Series with momentum signal values
    """
    return (df[close_col] - df[close_col].shift(window)) / df[close_col].shift(window)


def compute_mean_reversion_signal(
    df: pd.DataFrame,
    close_col: str = 'Close',
    sma_col: str = 'SMA_50',
    std_window: int = 20
) -> pd.Series:
    """
    Compute mean reversion signal: z-score of price relative to moving average.
    
    Signal = (Close - SMA) / Std(Close, window)
    
    Args:
        df: DataFrame with price and SMA data
        close_col: Name of closing price column
        sma_col: Name of SMA column
        std_window: Window for standard deviation calculation
    
    Returns:
        Series with mean reversion signal values
    """
    if sma_col not in df.columns:
        raise ValueError(f"SMA column '{sma_col}' not found in DataFrame")
    
    price_deviation = df[close_col] - df[sma_col]
    price_std = df[close_col].rolling(window=std_window).std()
    
    return price_deviation / price_std


def compute_trend_signal(
    df: pd.DataFrame,
    sma_short: str = 'SMA_50',
    sma_long: str = 'SMA_200'
) -> pd.Series:
    """
    Compute trend signal: difference between short and long moving averages.
    
    Signal = SMA_short - SMA_long
    
    Positive values indicate uptrend, negative values indicate downtrend.
    
    Args:
        df: DataFrame with SMA columns
        sma_short: Name of short-term SMA column
        sma_long: Name of long-term SMA column
    
    Returns:
        Series with trend signal values
    """
    if sma_short not in df.columns or sma_long not in df.columns:
        raise ValueError(f"Required SMA columns not found in DataFrame")
    
    return df[sma_short] - df[sma_long]


def compute_rsi_signal(
    df: pd.DataFrame,
    rsi_col: str = 'RSI_14',
    oversold: float = 30.0,
    overbought: float = 70.0
) -> pd.Series:
    """
    Compute RSI-based signal: normalized RSI with oversold/overbought thresholds.
    
    Signal ranges from -1 (oversold) to +1 (overbought).
    
    Args:
        df: DataFrame with RSI column
        rsi_col: Name of RSI column
        oversold: Oversold threshold (default: 30)
        overbought: Overbought threshold (default: 70)
    
    Returns:
        Series with normalized RSI signal values
    """
    if rsi_col not in df.columns:
        raise ValueError(f"RSI column '{rsi_col}' not found in DataFrame")
    
    rsi = df[rsi_col]
    
    # Normalize RSI to [-1, 1] range
    signal = (rsi - 50) / 50
    
    # Clip to oversold/overbought bounds
    signal = np.clip(signal, -1, 1)
    
    return signal


def compute_all_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all trading signals for research analysis.
    
    Args:
        df: DataFrame with price data and technical indicators
    
    Returns:
        DataFrame with signal columns added:
        - momentum_signal
        - mean_reversion_signal
        - trend_signal
        - rsi_signal
    """
    df = df.copy()
    
    # Momentum signal
    df['momentum_signal'] = compute_momentum_signal(df)
    
    # Mean reversion signal (requires SMA_50)
    if 'SMA_50' in df.columns:
        df['mean_reversion_signal'] = compute_mean_reversion_signal(df)
    
    # Trend signal (requires SMA_50 and SMA_200)
    if 'SMA_50' in df.columns and 'SMA_200' in df.columns:
        df['trend_signal'] = compute_trend_signal(df)
    
    # RSI signal (requires RSI_14)
    if 'RSI_14' in df.columns:
        df['rsi_signal'] = compute_rsi_signal(df)
    
    return df




