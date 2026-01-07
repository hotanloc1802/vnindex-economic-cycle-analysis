"""
XGBoost regression model for time-series forecasting with lagged features.

This module is designed for leakage-safe, time-aware forecasting:
- Assumes features are constructed using only past information
- Intended to be used with chronological / walk-forward validation
"""

from typing import Dict, Any, Optional, Tuple

import numpy as np

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    XGBOOST_ERROR = None
except ImportError as e:
    XGBOOST_AVAILABLE = False
    XGBOOST_ERROR = str(e)
    XGBRegressor = None  # type: ignore

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

try:
    from analysis import evaluate_model_predictions
except ImportError:
    def evaluate_model_predictions(y_true, y_pred):
        return {
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }


def train_xgboost_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Train an XGBoost regressor for time-series forecasting.

    Args:
        X_train: Training features (lagged & rolling features recommended)
        y_train: Training target
        params: Optional dict of XGBRegressor hyperparameters

    Returns:
        Trained XGBRegressor model
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError(
            f"XGBoost is not available. Error: {XGBOOST_ERROR}\n"
            "Install with: pip install xgboost"
        )

    default_params: Dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": 42,
    }
    if params is not None:
        default_params.update(params)

    model = XGBRegressor(**default_params)
    model.fit(X_train, y_train)
    return model


def evaluate_xgboost_regressor(
    model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate XGBoost regressor on train and test sets.

    Returns:
        Dict with 'train' and 'test' metrics (mse, rmse, mae, r2, etc.)
    """
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = evaluate_model_predictions(y_train, y_pred_train)
    test_metrics = evaluate_model_predictions(y_test, y_pred_test)

    return {"train": train_metrics, "test": test_metrics}



