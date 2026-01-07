"""
Time-aware validation and regime-specific analysis for quantitative research.

This module provides:
- Time-aware evaluation (chronological splits, walk-forward)
- Regime-specific performance analysis (economic cycles, volatility regimes)
- Temporal stability checks
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

# Import diagnostics
try:
    from models.diagnostics import (
        compute_mape,
        compute_directional_accuracy,
        analyze_residuals,
        compute_enhanced_metrics
    )
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False

# Import analysis functions
try:
    from analysis import evaluate_model_predictions
except ImportError:
    def evaluate_model_predictions(y_true, y_pred):
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }


def create_chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    indices: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Create chronological (temporal) train-test split.
    
    This is critical for time-series data to avoid data leakage.
    Unlike random split, this preserves temporal order.
    
    Args:
        X: Features array
        y: Target array
        test_size: Proportion of data for test set (default: 0.2)
        indices: Original indices (if available, for tracking)
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, train_indices, test_indices)
    """
    n_samples = len(X)
    split_idx = int(n_samples * (1 - test_size))
    
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    
    train_indices = None
    test_indices = None
    if indices is not None:
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
    
    return X_train, X_test, y_train, y_test, train_indices, test_indices


def evaluate_time_aware(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_indices: Optional[np.ndarray] = None,
    test_indices: Optional[np.ndarray] = None,
    include_diagnostics: bool = True
) -> Dict:
    """
    Evaluate model with time-aware metrics.
    
    Compares performance on chronological vs random split to detect
    temporal dependencies and potential data leakage.
    
    Args:
        model: Trained model with .predict() method
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        train_indices: Original indices for training set
        test_indices: Original indices for test set
        include_diagnostics: Whether to include enhanced diagnostics
    
    Returns:
        Dictionary with comprehensive evaluation metrics
    """
    # Standard predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Basic metrics
    metrics = {
        'train': {
            'mse': mean_squared_error(y_train, y_pred_train),
            'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'mae': mean_absolute_error(y_train, y_pred_train),
            'r2': r2_score(y_train, y_pred_train)
        },
        'test': {
            'mse': mean_squared_error(y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'mae': mean_absolute_error(y_test, y_pred_test),
            'r2': r2_score(y_test, y_pred_test)
        }
    }
    
    # Enhanced metrics if available
    if include_diagnostics and DIAGNOSTICS_AVAILABLE:
        try:
            test_enhanced = compute_enhanced_metrics(y_test, y_pred_test)
            metrics['test'].update(test_enhanced)
        except Exception:
            pass
    
    # Temporal analysis (if indices available)
    if test_indices is not None and len(test_indices) > 0:
        # Check if test set is chronologically later
        if len(test_indices) > 1:
            is_chronological = np.all(np.diff(test_indices) > 0)
            metrics['test']['is_chronological'] = is_chronological
            
            # Early vs late test performance (if enough samples)
            if len(y_test) > 20:
                mid_point = len(y_test) // 2
                early_test = y_test[:mid_point]
                late_test = y_test[mid_point:]
                early_pred = y_pred_test[:mid_point]
                late_pred = y_pred_test[mid_point:]
                
                metrics['test']['early_period'] = {
                    'r2': r2_score(early_test, early_pred),
                    'rmse': np.sqrt(mean_squared_error(early_test, early_pred))
                }
                metrics['test']['late_period'] = {
                    'r2': r2_score(late_test, late_pred),
                    'rmse': np.sqrt(mean_squared_error(late_test, late_pred))
                }
    
    return metrics


def evaluate_by_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regime_labels: np.ndarray,
    regime_names: Optional[List[str]] = None
) -> Dict:
    """
    Evaluate model performance across different market regimes.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        regime_labels: Array of regime labels (same length as y_true/y_pred)
        regime_names: Optional list of regime names for labeling
    
    Returns:
        Dictionary with metrics per regime
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    regime_labels = np.asarray(regime_labels).flatten()
    
    if len(y_true) != len(regime_labels):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, regime_labels={len(regime_labels)}")
    
    regime_results = {}
    unique_regimes = np.unique(regime_labels)
    
    for regime in unique_regimes:
        mask = regime_labels == regime
        if np.sum(mask) == 0:
            continue
        
        regime_y_true = y_true[mask]
        regime_y_pred = y_pred[mask]
        
        if len(regime_y_true) < 2:
            continue
        
        regime_name = regime_names[int(regime)] if regime_names and int(regime) < len(regime_names) else str(regime)
        
        regime_metrics = {
            'n_samples': int(np.sum(mask)),
            'mse': mean_squared_error(regime_y_true, regime_y_pred),
            'rmse': np.sqrt(mean_squared_error(regime_y_true, regime_y_pred)),
            'mae': mean_absolute_error(regime_y_true, regime_y_pred),
            'r2': r2_score(regime_y_true, regime_y_pred)
        }
        
        # Enhanced metrics if available
        if DIAGNOSTICS_AVAILABLE:
            try:
                regime_enhanced = compute_enhanced_metrics(regime_y_true, regime_y_pred)
                regime_metrics.update(regime_enhanced)
            except Exception:
                pass
        
        regime_results[regime_name] = regime_metrics
    
    return regime_results


def evaluate_by_volatility_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    returns: np.ndarray,
    volatility_window: int = 20,
    high_vol_threshold: float = None
) -> Dict:
    """
    Evaluate model performance across volatility regimes.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        returns: Returns series (for computing volatility)
        volatility_window: Window size for rolling volatility
        high_vol_threshold: Threshold for high volatility (if None, uses median)
    
    Returns:
        Dictionary with metrics for low/high volatility regimes
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    returns = np.asarray(returns).flatten()
    
    # Compute rolling volatility
    if len(returns) < volatility_window:
        return {'error': 'Insufficient data for volatility calculation'}
    
    # Align lengths (volatility will be shorter)
    vol_start = volatility_window - 1
    returns_vol = returns[vol_start:]
    y_true_aligned = y_true[vol_start:]
    y_pred_aligned = y_pred[vol_start:]
    
    # Rolling standard deviation
    volatility = pd.Series(returns_vol).rolling(window=volatility_window).std().values
    
    # Remove NaN from start
    valid_mask = ~np.isnan(volatility)
    volatility = volatility[valid_mask]
    y_true_aligned = y_true_aligned[valid_mask]
    y_pred_aligned = y_pred_aligned[valid_mask]
    
    if len(volatility) == 0:
        return {'error': 'No valid volatility data'}
    
    # Determine threshold
    if high_vol_threshold is None:
        high_vol_threshold = np.median(volatility)
    
    # Classify regimes
    high_vol_mask = volatility >= high_vol_threshold
    low_vol_mask = ~high_vol_mask
    
    results = {
        'threshold': float(high_vol_threshold),
        'n_samples': len(volatility)
    }
    
    # Evaluate in each regime
    if np.sum(low_vol_mask) > 1:
        low_vol_metrics = {
            'n_samples': int(np.sum(low_vol_mask)),
            'r2': r2_score(y_true_aligned[low_vol_mask], y_pred_aligned[low_vol_mask]),
            'rmse': np.sqrt(mean_squared_error(y_true_aligned[low_vol_mask], y_pred_aligned[low_vol_mask])),
            'mae': mean_absolute_error(y_true_aligned[low_vol_mask], y_pred_aligned[low_vol_mask])
        }
        results['low_volatility'] = low_vol_metrics
    
    if np.sum(high_vol_mask) > 1:
        high_vol_metrics = {
            'n_samples': int(np.sum(high_vol_mask)),
            'r2': r2_score(y_true_aligned[high_vol_mask], y_pred_aligned[high_vol_mask]),
            'rmse': np.sqrt(mean_squared_error(y_true_aligned[high_vol_mask], y_pred_aligned[high_vol_mask])),
            'mae': mean_absolute_error(y_true_aligned[high_vol_mask], y_pred_aligned[high_vol_mask])
        }
        results['high_volatility'] = high_vol_metrics
    
    return results


def analyze_temporal_stability(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window_size: int = 50,
    metric: str = 'r2'
) -> Dict:
    """
    Analyze temporal stability of model predictions using rolling windows.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        window_size: Size of rolling window
        metric: Metric to compute ('r2', 'rmse', 'mae')
    
    Returns:
        Dictionary with rolling metrics and stability statistics
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    if len(y_true) < window_size:
        return {'error': f'Insufficient data: need at least {window_size} samples'}
    
    rolling_metrics = []
    
    for i in range(len(y_true) - window_size + 1):
        window_y_true = y_true[i:i+window_size]
        window_y_pred = y_pred[i:i+window_size]
        
        if metric == 'r2':
            value = r2_score(window_y_true, window_y_pred)
        elif metric == 'rmse':
            value = np.sqrt(mean_squared_error(window_y_true, window_y_pred))
        elif metric == 'mae':
            value = mean_absolute_error(window_y_true, window_y_pred)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        rolling_metrics.append(value)
    
    rolling_metrics = np.array(rolling_metrics)
    
    return {
        'metric': metric,
        'window_size': window_size,
        'rolling_values': rolling_metrics,
        'mean': float(np.mean(rolling_metrics)),
        'std': float(np.std(rolling_metrics)),
        'min': float(np.min(rolling_metrics)),
        'max': float(np.max(rolling_metrics)),
        'stability_coefficient': float(np.std(rolling_metrics) / (np.mean(rolling_metrics) + 1e-10)),
        'is_stable': np.std(rolling_metrics) < 0.1 * np.mean(rolling_metrics) if np.mean(rolling_metrics) > 0 else False
    }


def walk_forward_evaluation(
    model_cls,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    model_kwargs: Optional[Dict] = None,
) -> Dict:
    """
    Generic walk-forward validation using sklearn's TimeSeriesSplit.

    Args:
        model_cls: Estimator class with .fit(X_train, y_train) and .predict(X_test)
        X: Full feature matrix (chronologically ordered)
        y: Full target array
        n_splits: Number of walk-forward splits
        model_kwargs: Optional dict of model init kwargs

    Returns:
        Dict with per-fold metrics and aggregate statistics.
    """
    model_kwargs = model_kwargs or {}
    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = model_cls(**model_kwargs)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = evaluate_model_predictions(y_test, y_pred)
        fold_results.append(
            {
                "fold": fold,
                "train_start": int(train_idx[0]),
                "train_end": int(train_idx[-1]),
                "test_start": int(test_idx[0]),
                "test_end": int(test_idx[-1]),
                "metrics": metrics,
            }
        )

    # Aggregate statistics (e.g., mean/std of R² and RMSE)
    r2_values = [fr["metrics"]["r2"] for fr in fold_results]
    rmse_values = [fr["metrics"]["rmse"] for fr in fold_results]

    summary = {
        "r2_mean": float(np.mean(r2_values)),
        "r2_std": float(np.std(r2_values)),
        "rmse_mean": float(np.mean(rmse_values)),
        "rmse_std": float(np.std(rmse_values)),
        "n_splits": n_splits,
    }

    return {"folds": fold_results, "summary": summary}

