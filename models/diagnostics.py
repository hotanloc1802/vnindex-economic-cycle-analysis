"""
Model diagnostics and analysis tools for quantitative research.

This module provides tools for:
- Feature importance analysis
- Residual diagnostics
- Error correlation analysis
- Model stability checks
"""

import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt
import seaborn as sns


def compute_feature_importance_rf(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list = None,
    n_repeats: int = 10,
    random_state: int = None
) -> pd.DataFrame:
    """
    Compute feature importance for Random Forest using permutation importance.
    
    This is more reliable than default feature_importances_ as it measures
    actual impact on model performance.
    
    Args:
        model: Trained RandomForestRegressor
        X_test: Test features
        y_test: Test target
        feature_names: Names of features (for polynomial features, can be None)
        n_repeats: Number of times to permute each feature
        random_state: Random state for reproducibility
    
    Returns:
        DataFrame with feature importance scores
    """
    # Compute permutation importance
    perm_importance = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring='r2',
        n_jobs=-1
    )
    
    # Create results DataFrame
    results = pd.DataFrame({
        'importance_mean': perm_importance.importances_mean,
        'importance_std': perm_importance.importances_std,
        'importance_rank': np.argsort(perm_importance.importances_mean)[::-1] + 1
    })
    
    if feature_names is not None:
        if len(feature_names) == len(results):
            results.index = feature_names
        else:
            results.index = [f'feature_{i}' for i in range(len(results))]
    else:
        results.index = [f'feature_{i}' for i in range(len(results))]
    
    # Sort by importance
    results = results.sort_values('importance_mean', ascending=False)
    
    return results


def compute_directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute directional accuracy: percentage of correct up/down predictions.
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred: Predicted values (1D or 2D array)
    
    Returns:
        Dictionary with directional accuracy metrics
    """
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure same length
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    # Need at least 2 points to compute direction
    if len(y_true) < 2:
        return {
            'overall_accuracy': np.nan,
            'up_accuracy': np.nan,
            'down_accuracy': np.nan,
            'correct_predictions': 0,
            'total_predictions': 0
        }
    
    # Compute actual and predicted directions
    actual_direction = np.diff(y_true) > 0  # True if price goes up
    pred_direction = np.diff(y_pred) > 0
    
    # Ensure both are 1D arrays (np.diff may return different shapes)
    actual_direction = np.asarray(actual_direction).flatten()
    pred_direction = np.asarray(pred_direction).flatten()
    
    # Final length check after diff (should be same, but safety check)
    min_len = min(len(actual_direction), len(pred_direction))
    if min_len == 0:
        return {
            'overall_accuracy': np.nan,
            'up_accuracy': np.nan,
            'down_accuracy': np.nan,
            'correct_predictions': 0,
            'total_predictions': 0
        }
    
    # Truncate to same length if needed (shouldn't happen, but safety check)
    actual_direction = actual_direction[:min_len]
    pred_direction = pred_direction[:min_len]
    
    # Calculate accuracy
    correct = (actual_direction == pred_direction).sum()
    total = len(actual_direction)
    accuracy = correct / total if total > 0 else 0.0
    
    # Up direction accuracy
    up_mask = actual_direction == True
    if up_mask.sum() > 0:
        up_accuracy = (pred_direction[up_mask] == True).sum() / up_mask.sum()
    else:
        up_accuracy = np.nan
    
    # Down direction accuracy
    down_mask = actual_direction == False
    if down_mask.sum() > 0:
        down_accuracy = (pred_direction[down_mask] == False).sum() / down_mask.sum()
    else:
        down_accuracy = np.nan
    
    return {
        'overall_accuracy': accuracy,
        'up_accuracy': up_accuracy,
        'down_accuracy': down_accuracy,
        'correct_predictions': correct,
        'total_predictions': total
    }


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Percentage Error (MAPE).
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred: Predicted values (1D or 2D array)
    
    Returns:
        MAPE value (as percentage)
    """
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure same length
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    # Avoid division by zero
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mape


def analyze_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> dict:
    """
    Analyze prediction residuals for systematic patterns.
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred: Predicted values (1D or 2D array)
        model_name: Name of model for reporting
    
    Returns:
        Dictionary with residual statistics
    """
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure same length
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    residuals = y_true - y_pred
    
    # Basic statistics
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)
    median_residual = np.median(residuals)
    
    # Skewness and kurtosis
    from scipy import stats
    skewness = stats.skew(residuals)
    kurtosis = stats.kurtosis(residuals)
    
    # Normality test (Shapiro-Wilk for small samples, otherwise use D'Agostino)
    if len(residuals) < 5000:
        _, p_value = stats.shapiro(residuals)
        normality_test = 'shapiro'
    else:
        _, p_value = stats.normaltest(residuals)
        normality_test = 'dagostino'
    
    # Autocorrelation (Ljung-Box test)
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lags = min(10, len(residuals) // 4)
        if lags <= 0:
            autocorr_p = np.nan
        else:
            try:
                # Newer statsmodels API: return_df=True returns a DataFrame
                lb_df = acorr_ljungbox(residuals, lags=lags, return_df=True)
                autocorr_p = lb_df["lb_pvalue"].iloc[-1]
            except TypeError:
                # Older API: returns arrays (lb_stat, lb_pvalue)
                lb_stat, lb_pvalue = acorr_ljungbox(residuals, lags=lags)
                autocorr_p = lb_pvalue[-1] if len(lb_pvalue) > 0 else np.nan
    except (ImportError, ValueError, IndexError, KeyError):
        autocorr_p = np.nan
    
    return {
        'mean': mean_residual,
        'std': std_residual,
        'median': median_residual,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'normality_pvalue': p_value,
        'normality_test': normality_test,
        'autocorr_pvalue': autocorr_p,
        'is_normal': p_value > 0.05,
        'has_autocorr': autocorr_p < 0.05 if not np.isnan(autocorr_p) else False
    }


def plot_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    figsize: tuple = (15, 10)
):
    """
    Create comprehensive residual diagnostic plots.
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred: Predicted values (1D or 2D array)
        model_name: Name of model
        figsize: Figure size
    """
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure same length
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(f'Residual Diagnostics: {model_name}', fontsize=16, fontweight='bold')
    
    # 1. Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.5)
    axes[0, 0].axhline(y=0, color='r', linestyle='--')
    axes[0, 0].set_xlabel('Predicted Values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('Residuals vs Predicted')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Residuals vs Actual
    axes[0, 1].scatter(y_true, residuals, alpha=0.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Actual Values')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residuals vs Actual')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Residual Histogram
    axes[0, 2].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 2].axvline(x=0, color='r', linestyle='--')
    axes[0, 2].set_xlabel('Residuals')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Residual Distribution')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Q-Q Plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Normality Check)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Residuals over Time (if index available)
    axes[1, 1].plot(residuals, alpha=0.7)
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    axes[1, 1].set_xlabel('Sample Index')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Residuals over Time')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Residual Autocorrelation
    try:
        from statsmodels.tsa.stattools import acf
        lags = min(40, len(residuals) // 4)
        if lags > 0:
            autocorr = acf(residuals, nlags=lags, fft=True)
            axes[1, 2].bar(range(len(autocorr)), autocorr, alpha=0.7)
            axes[1, 2].axhline(y=0, color='r', linestyle='--')
            axes[1, 2].set_xlabel('Lag')
            axes[1, 2].set_ylabel('Autocorrelation')
            axes[1, 2].set_title('Residual Autocorrelation')
            axes[1, 2].grid(True, alpha=0.3)
        else:
            axes[1, 2].text(0.5, 0.5, 'Insufficient data\nfor autocorrelation', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
    except (ImportError, ValueError):
        axes[1, 2].text(0.5, 0.5, 'Autocorrelation\ncalculation failed', 
                       ha='center', va='center', transform=axes[1, 2].transAxes)
    
    plt.tight_layout()
    return fig


def analyze_error_correlation(
    y_true: np.ndarray,
    y_pred_model1: np.ndarray,
    y_pred_model2: np.ndarray,
    model1_name: str = "Model 1",
    model2_name: str = "Model 2"
) -> dict:
    """
    Analyze correlation between errors from two models.
    
    This helps understand if ensemble will be beneficial.
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred_model1: Predictions from first model (1D or 2D array)
        y_pred_model2: Predictions from second model (1D or 2D array)
        model1_name: Name of first model
        model2_name: Name of second model
    
    Returns:
        Dictionary with correlation metrics
    """
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred_model1 = np.asarray(y_pred_model1).flatten()
    y_pred_model2 = np.asarray(y_pred_model2).flatten()
    
    # Ensure same length
    if not (len(y_true) == len(y_pred_model1) == len(y_pred_model2)):
        raise ValueError(
            f"All arrays must have same length. Got {len(y_true)}, {len(y_pred_model1)}, {len(y_pred_model2)}"
        )
    
    errors1 = y_true - y_pred_model1
    errors2 = y_true - y_pred_model2
    
    # Correlation coefficient
    correlation = np.corrcoef(errors1, errors2)[0, 1]
    
    # When both models are wrong in same direction
    same_direction = ((errors1 > 0) & (errors2 > 0)).sum() + ((errors1 < 0) & (errors2 < 0)).sum()
    total = len(errors1)
    same_direction_pct = same_direction / total if total > 0 else 0.0
    
    # When models disagree (one positive, one negative error)
    opposite_direction = total - same_direction
    opposite_direction_pct = opposite_direction / total if total > 0 else 0.0
    
    return {
        'error_correlation': correlation,
        'same_direction_errors': same_direction,
        'same_direction_pct': same_direction_pct,
        'opposite_direction_errors': opposite_direction,
        'opposite_direction_pct': opposite_direction_pct,
        'interpretation': 'High correlation means models make similar errors (ensemble may not help). '
                         'Low correlation means models are complementary (ensemble should help).'
    }


def compute_enhanced_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute enhanced evaluation metrics for model assessment.
    
    Args:
        y_true: True values (1D or 2D array)
        y_pred: Predicted values (1D or 2D array)
    
    Returns:
        Dictionary with comprehensive metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    # Flatten arrays to handle both 1D and 2D inputs
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure same length
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. Got {len(y_true)} and {len(y_pred)}")
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = compute_mape(y_true, y_pred)
    directional = compute_directional_accuracy(y_true, y_pred)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'directional_accuracy': directional['overall_accuracy'],
        'directional_up_accuracy': directional['up_accuracy'],
        'directional_down_accuracy': directional['down_accuracy']
    }

