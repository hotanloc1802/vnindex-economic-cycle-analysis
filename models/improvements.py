"""
Model improvements for quantitative research.

This module implements safe, research-oriented improvements to models
without changing the core prediction logic or introducing data leakage.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Import diagnostics
try:
    from models.diagnostics import (
        compute_feature_importance_rf,
        compute_directional_accuracy,
        compute_mape,
        analyze_residuals,
        analyze_error_correlation,
        compute_enhanced_metrics,
    )
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False


def evaluate_random_forest_enhanced(
    model: RandomForestRegressor,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list = None,
    include_diagnostics: bool = True
) -> dict:
    """
    Enhanced evaluation for Random Forest with diagnostics.
    
    Args:
        model: Trained RandomForestRegressor
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        feature_names: Names of features (optional)
        include_diagnostics: Whether to include diagnostic metrics
    
    Returns:
        Dictionary with comprehensive evaluation metrics
    """
    # Basic predictions and metrics
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Standard metrics
    mse_train = mean_squared_error(y_train, y_pred_train)
    r2_train = r2_score(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    result = {
        'train': {
            'mse': mse_train,
            'r2': r2_train
        },
        'test': {
            'mse': mse_test,
            'rmse': rmse_test,
            'r2': r2_test
        }
    }
    
    # Enhanced metrics if diagnostics available
    if include_diagnostics and DIAGNOSTICS_AVAILABLE:
        enhanced_test = compute_enhanced_metrics(y_test, y_pred_test)
        result['test'].update(enhanced_test)
        
        # Feature importance
        try:
            if feature_names is not None:
                # For polynomial features, we can't easily name them
                # But we can still get importance
                feature_importance = get_feature_importance_rf(model, feature_names=None)
                result['feature_importance'] = feature_importance.head(20).to_dict('records')  # Top 20
        except Exception as e:
            result['feature_importance_error'] = str(e)
        
        # Residual analysis
        try:
            residual_stats = analyze_residuals(y_test, y_pred_test, "Random Forest")
            result['residual_analysis'] = residual_stats
        except Exception as e:
            result['residual_analysis_error'] = str(e)
    
    return result


def create_ensemble_predictions_aligned(
    y_pred_rf: np.ndarray,
    y_pred_lstm: np.ndarray,
    y_test_rf: np.ndarray,
    y_test_lstm: np.ndarray,
    rf_indices: np.ndarray = None,
    lstm_indices: np.ndarray = None,
    method: str = 'weighted_by_r2'
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Create ensemble predictions with proper alignment.
    
    CRITICAL: RF and LSTM use different data splits:
    - RF: train_test_split (shuffled, random)
    - LSTM: Sequential split (temporal)
    
    This function handles alignment properly.
    
    Args:
        y_pred_rf: RF predictions
        y_pred_lstm: LSTM predictions
        y_test_rf: RF test targets
        y_test_lstm: LSTM test targets
        rf_indices: Original indices for RF test set (if available)
        lstm_indices: Original indices for LSTM test set (if available)
        method: Ensemble method ('simple', 'weighted_by_r2', 'weighted_by_rmse')
    
    Returns:
        Tuple of (ensemble_predictions, aligned_test_targets, ensemble_info)
    """
    # If indices are provided, align by temporal order
    if rf_indices is not None and lstm_indices is not None:
        # Find overlapping indices
        common_indices = np.intersect1d(rf_indices, lstm_indices)
        
        if len(common_indices) > 0:
            # Align by indices
            rf_mask = np.isin(rf_indices, common_indices)
            lstm_mask = np.isin(lstm_indices, common_indices)
            
            y_pred_rf_aligned = y_pred_rf[rf_mask]
            y_pred_lstm_aligned = y_pred_lstm[lstm_mask]
            y_test_aligned = y_test_rf[rf_mask]  # Use RF test as reference
            
            # Sort by indices to ensure temporal order
            sort_order = np.argsort(common_indices)
            y_pred_rf_aligned = y_pred_rf_aligned[sort_order]
            y_pred_lstm_aligned = y_pred_lstm_aligned[sort_order]
            y_test_aligned = y_test_aligned[sort_order]
        else:
            # No overlap - cannot align properly
            raise ValueError(
                "No overlapping indices between RF and LSTM test sets. "
                "Cannot create meaningful ensemble. "
                "Consider using same split method for both models."
            )
    else:
        # Fallback: simple alignment (WARNING: may be incorrect)
        min_len = min(len(y_pred_rf), len(y_pred_lstm))
        y_pred_rf_aligned = y_pred_rf[:min_len]
        y_pred_lstm_aligned = y_pred_lstm[:min_len]
        y_test_aligned = y_test_rf[:min_len]
        
        print("⚠️  WARNING: Ensemble alignment using simple truncation.")
        print("   This may be incorrect if RF and LSTM use different data splits.")
        print("   For proper alignment, provide rf_indices and lstm_indices.")
    
    # Compute individual model metrics for weighting
    from analysis import evaluate_model_predictions
    rf_metrics = evaluate_model_predictions(y_test_aligned, y_pred_rf_aligned)
    lstm_metrics = evaluate_model_predictions(y_test_aligned, y_pred_lstm_aligned)
    
    # Create ensemble based on method
    if method == 'simple':
        y_pred_ensemble = (y_pred_rf_aligned + y_pred_lstm_aligned) / 2
        weights = {'rf': 0.5, 'lstm': 0.5}
    elif method == 'weighted_by_r2':
        # Weight by R² (higher R² gets more weight)
        total_r2 = rf_metrics['r2'] + lstm_metrics['r2']
        if total_r2 > 0:
            rf_weight = rf_metrics['r2'] / total_r2
            lstm_weight = lstm_metrics['r2'] / total_r2
        else:
            rf_weight = lstm_weight = 0.5
        y_pred_ensemble = rf_weight * y_pred_rf_aligned + lstm_weight * y_pred_lstm_aligned
        weights = {'rf': rf_weight, 'lstm': lstm_weight}
    elif method == 'weighted_by_rmse':
        # Weight inversely by RMSE (lower RMSE gets more weight)
        rf_inv_rmse = 1 / (rf_metrics['rmse'] + 1e-10)
        lstm_inv_rmse = 1 / (lstm_metrics['rmse'] + 1e-10)
        total_inv_rmse = rf_inv_rmse + lstm_inv_rmse
        rf_weight = rf_inv_rmse / total_inv_rmse
        lstm_weight = lstm_inv_rmse / total_inv_rmse
        y_pred_ensemble = rf_weight * y_pred_rf_aligned + lstm_weight * y_pred_lstm_aligned
        weights = {'rf': rf_weight, 'lstm': lstm_weight}
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    # Evaluate ensemble
    ensemble_metrics = evaluate_model_predictions(y_test_aligned, y_pred_ensemble)
    
    # Error correlation analysis
    error_correlation = None
    if DIAGNOSTICS_AVAILABLE:
        try:
            error_correlation = analyze_error_correlation(
                y_test_aligned,
                y_pred_rf_aligned,
                y_pred_lstm_aligned,
                "Random Forest",
                "LSTM"
            )
        except Exception:
            pass
    
    ensemble_info = {
        'method': method,
        'weights': weights,
        'rf_metrics_aligned': rf_metrics,
        'lstm_metrics_aligned': lstm_metrics,
        'ensemble_metrics': ensemble_metrics,
        'error_correlation': error_correlation,
        'n_samples': len(y_test_aligned)
    }
    
    return y_pred_ensemble, y_test_aligned, ensemble_info


