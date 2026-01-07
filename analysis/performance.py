"""
Performance metrics calculation for quantitative research.

This module computes return, volatility, drawdown, Sharpe ratio, and model evaluation metrics.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_returns(df: pd.DataFrame, price_col: str = 'Close', method: str = 'simple') -> pd.Series:
    """
    Compute returns from price series.
    
    Args:
        df: DataFrame with price column
        price_col: Name of price column
        method: 'simple' or 'log' returns
    
    Returns:
        Series with returns
    """
    if method == 'simple':
        return df[price_col].pct_change()
    elif method == 'log':
        return np.log(df[price_col] / df[price_col].shift(1))
    else:
        raise ValueError("method must be 'simple' or 'log'")


def compute_volatility(returns: pd.Series, window: int = None, annualized: bool = True) -> pd.Series:
    """
    Compute rolling volatility (standard deviation of returns).
    
    Args:
        returns: Series of returns
        window: Rolling window size. If None, computes overall volatility.
        annualized: If True, annualize volatility (multiply by sqrt(252))
    
    Returns:
        Series with volatility values
    """
    if window is None:
        vol = returns.std()
    else:
        vol = returns.rolling(window=window).std()
    
    if annualized and window is None:
        vol = vol * np.sqrt(252)
    elif annualized:
        vol = vol * np.sqrt(252)
    
    return vol


def compute_drawdown(price_series: pd.Series) -> pd.Series:
    """
    Compute drawdown: decline from peak.
    
    Args:
        price_series: Series of prices
    
    Returns:
        Series with drawdown values (negative values indicate drawdown)
    """
    cumulative_max = price_series.expanding().max()
    drawdown = (price_series - cumulative_max) / cumulative_max
    return drawdown


def compute_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, annualized: bool = True) -> float:
    """
    Compute Sharpe ratio: (mean return - risk_free_rate) / volatility.
    
    Args:
        returns: Series of returns
        risk_free_rate: Risk-free rate (default: 0.0)
        annualized: If True, annualize the ratio
    
    Returns:
        Sharpe ratio value
    """
    excess_returns = returns - risk_free_rate
    mean_return = excess_returns.mean()
    std_return = excess_returns.std()
    
    if std_return == 0:
        return np.nan
    
    sharpe = mean_return / std_return
    
    if annualized:
        sharpe = sharpe * np.sqrt(252)
    
    return sharpe


def compute_max_drawdown(price_series: pd.Series) -> float:
    """
    Compute maximum drawdown.
    
    Args:
        price_series: Series of prices
    
    Returns:
        Maximum drawdown value (negative)
    """
    drawdown = compute_drawdown(price_series)
    return drawdown.min()


def evaluate_model_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Evaluate model predictions using multiple metrics.
    
    This replicates the evaluation logic from the original notebook.
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Dictionary with evaluation metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }


def compute_performance_by_stage(
    df: pd.DataFrame,
    price_col: str = 'Close',
    stage_col: str = 'Stage'
) -> pd.DataFrame:
    """
    Compute performance metrics grouped by economic stage.
    
    Args:
        df: DataFrame with price and stage columns
        price_col: Name of price column
        stage_col: Name of stage column
    
    Returns:
        DataFrame with performance metrics by stage
    """
    results = []
    
    for stage in df[stage_col].unique():
        stage_data = df[df[stage_col] == stage]
        returns = compute_returns(stage_data, price_col)
        returns = returns.dropna()
        
        if len(returns) > 0:
            sharpe = compute_sharpe_ratio(returns)
            vol = compute_volatility(returns, annualized=True)
            max_dd = compute_max_drawdown(stage_data[price_col])
            mean_return = returns.mean() * 252  # Annualized
            
            results.append({
                'Stage': stage,
                'Mean_Return': mean_return,
                'Volatility': vol,
                'Sharpe_Ratio': sharpe,
                'Max_Drawdown': max_dd
            })
    
    return pd.DataFrame(results)




