"""
Technical indicator calculation for stock price analysis.

This module computes technical indicators like SMA, EMA, and RSI.
"""

import pandas as pd
import ta
from config.settings import TECHNICAL_INDICATORS


def compute_sma(df: pd.DataFrame, close_col: str = 'Close', windows: list = None) -> pd.DataFrame:
    """
    Compute Simple Moving Averages (SMA) for specified windows.
    
    Args:
        df: DataFrame with Close price column
        close_col: Name of closing price column
        windows: List of window sizes. If None, uses default from config.
    
    Returns:
        DataFrame with SMA columns added
    """
    if windows is None:
        windows = [
            TECHNICAL_INDICATORS["SMA_50"],
            TECHNICAL_INDICATORS["SMA_100"],
            TECHNICAL_INDICATORS["SMA_200"],
        ]
    
    df = df.copy()
    
    for window in windows:
        col_name = f'SMA_{window}'
        df[col_name] = df[close_col].rolling(window=window).mean()
        # Fill NaN values with mean (as in original notebook)
        df[col_name] = df[col_name].fillna(df[col_name].mean())
    
    return df


def compute_ema(df: pd.DataFrame, close_col: str = 'Close', window: int = None) -> pd.DataFrame:
    """
    Compute Exponential Moving Average (EMA).
    
    Args:
        df: DataFrame with Close price column
        close_col: Name of closing price column
        window: Window size. If None, uses default from config.
    
    Returns:
        DataFrame with EMA column added
    """
    if window is None:
        window = TECHNICAL_INDICATORS["EMA_50"]
    
    df = df.copy()
    col_name = f'EMA_{window}'
    df[col_name] = df[close_col].ewm(span=window, adjust=False).mean()
    
    return df


def compute_rsi(df: pd.DataFrame, close_col: str = 'Close', window: int = None) -> pd.DataFrame:
    """
    Compute Relative Strength Index (RSI).
    
    Args:
        df: DataFrame with Close price column
        close_col: Name of closing price column
        window: Window size. If None, uses default from config.
    
    Returns:
        DataFrame with RSI column added
    """
    if window is None:
        window = TECHNICAL_INDICATORS["RSI_14"]
    
    df = df.copy()
    col_name = f'RSI_{window}'
    df[col_name] = ta.momentum.RSIIndicator(df[close_col], window=window).rsi()
    # Fill NaN values with mean (as in original notebook)
    df[col_name] = df[col_name].fillna(df[col_name].mean())
    
    return df


def compute_all_technical_indicators(df: pd.DataFrame, close_col: str = 'Close') -> pd.DataFrame:
    """
    Compute all technical indicators: SMA, EMA, and RSI.
    
    This function replicates the exact logic from the original notebook (Cell 58).
    
    Args:
        df: DataFrame with Close price column
        close_col: Name of closing price column
    
    Returns:
        DataFrame with all technical indicators added
    """
    df = compute_sma(df, close_col)
    df = compute_ema(df, close_col)
    df = compute_rsi(df, close_col)
    
    return df




