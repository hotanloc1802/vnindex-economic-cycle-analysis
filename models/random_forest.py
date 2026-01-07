"""
Random Forest model for stock price prediction.

This module preserves the exact model logic and parameters from the original notebook.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from config.settings import (
    RANDOM_STATE,
    TRAIN_TEST_SPLIT,
    POLYNOMIAL_DEGREE,
    RF_OPTIMIZED_PARAMS,
    GRID_SEARCH_PARAMS,
    GRID_SEARCH_CV,
    GRID_SEARCH_N_JOBS,
    GRID_SEARCH_SCORING,
    RF_FEATURES,
)


def prepare_features(
    df: pd.DataFrame,
    feature_columns: list = None,
    target_column: str = "Close",
    polynomial_degree: int = None,
    random_state: int = None,
    test_size: float = None,
) -> tuple:
    """
    Prepare features for Random Forest model: scaling and polynomial expansion.

    This function preserves the original behaviour from the notebook:
    - Standardizes features on the FULL dataset
    - Fits polynomial transformer on the FULL dataset
    - Uses a RANDOM train/test split (shuffle=True via train_test_split default)

    NOTE: For time-series forecasting this can introduce temporal leakage.
    For leakage-safe time-aware preparation, use
    ``prepare_features_chronological`` instead.
    """
    if feature_columns is None:
        feature_columns = RF_FEATURES

    # Filter to only include columns that exist in the DataFrame
    feature_columns = [col for col in feature_columns if col in df.columns]

    if len(feature_columns) == 0:
        raise ValueError(
            f"No feature columns found in DataFrame. "
            f"Available columns: {list(df.columns)}. "
            f"Expected: {RF_FEATURES}"
        )

    if polynomial_degree is None:
        polynomial_degree = POLYNOMIAL_DEGREE
    if random_state is None:
        random_state = RANDOM_STATE
    if test_size is None:
        test_size = 1 - TRAIN_TEST_SPLIT

    # Extract features and target
    X = df[feature_columns].copy()
    y = df[target_column].copy()

    # Standardize features (on full data – may leak future information)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create polynomial features (on full data – may leak future information)
    poly = PolynomialFeatures(degree=polynomial_degree)
    X_poly = poly.fit_transform(X_scaled)

    # Random train/test split (time-agnostic)
    X_train, X_test, y_train, y_test = train_test_split(
        X_poly, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, scaler, poly


def prepare_features_chronological(
    df: pd.DataFrame,
    feature_columns: list = None,
    target_column: str = "Close",
    polynomial_degree: int = None,
    test_size: float = None,
) -> tuple:
    """
    Leakage-safe feature preparation for time-series forecasting.

    Differences from ``prepare_features``:
    - Uses a CHRONOLOGICAL split (no shuffling)
    - Fits scaler and polynomial transformer on TRAINING data only
    - Applies learned transformations to test data

    Args:
        df: Time-ordered DataFrame with features and target
        feature_columns: List of feature column names. If None, uses default from config.
        target_column: Name of target column
        polynomial_degree: Degree for polynomial features. If None, uses default from config.
        test_size: Test set proportion. If None, uses default from config.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler, poly_transformer, train_indices, test_indices)
    """
    if feature_columns is None:
        feature_columns = RF_FEATURES

    # Ensure chronological ordering
    df = df.copy()
    df = df.sort_index()

    feature_columns = [col for col in feature_columns if col in df.columns]
    if len(feature_columns) == 0:
        raise ValueError(
            f"No feature columns found in DataFrame. "
            f"Available columns: {list(df.columns)}. "
            f"Expected: {RF_FEATURES}"
        )

    if polynomial_degree is None:
        polynomial_degree = POLYNOMIAL_DEGREE
    if test_size is None:
        test_size = 1 - TRAIN_TEST_SPLIT

    # Extract features and target
    X = df[feature_columns].copy().values
    y = df[target_column].copy().values
    indices = np.arange(len(df))

    # Chronological split index
    n_samples = len(X)
    split_idx = int(n_samples * (1 - test_size))

    X_train_raw = X[:split_idx]
    X_test_raw = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Fit polynomial transformer on training data only
    poly = PolynomialFeatures(degree=polynomial_degree)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)

    return X_train_poly, X_test_poly, y_train, y_test, scaler, poly, train_idx, test_idx


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict = None,
    random_state: int = None
) -> RandomForestRegressor:
    """
    Train Random Forest model with specified parameters.
    
    Args:
        X_train: Training features (polynomial features)
        y_train: Training target
        params: Model parameters. If None, uses optimized params from config.
        random_state: Random state. If None, uses default from config.
    
    Returns:
        Trained RandomForestRegressor model
    """
    if params is None:
        params = RF_OPTIMIZED_PARAMS.copy()
    if random_state is None:
        random_state = RANDOM_STATE
        params['random_state'] = random_state
    
    model = RandomForestRegressor(**params)
    model.fit(X_train, y_train)
    
    return model


def optimize_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: dict = None,
    cv: int = None,
    n_jobs: int = None,
    scoring: str = None,
    random_state: int = None
) -> GridSearchCV:
    """
    Optimize Random Forest hyperparameters using GridSearchCV.
    
    This replicates the exact grid search from the original notebook (Cell 69).
    
    Args:
        X_train: Training features
        y_train: Training target
        param_grid: Parameter grid. If None, uses default from config.
        cv: Cross-validation folds. If None, uses default from config.
        n_jobs: Number of parallel jobs. If None, uses default from config.
        scoring: Scoring metric. If None, uses default from config.
        random_state: Random state. If None, uses default from config.
    
    Returns:
        Fitted GridSearchCV object
    """
    if param_grid is None:
        param_grid = GRID_SEARCH_PARAMS.copy()
    if cv is None:
        cv = GRID_SEARCH_CV
    if n_jobs is None:
        n_jobs = GRID_SEARCH_N_JOBS
    if scoring is None:
        scoring = GRID_SEARCH_SCORING
    if random_state is None:
        random_state = RANDOM_STATE
    
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=random_state),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=2
    )
    
    grid_search.fit(X_train, y_train)
    
    return grid_search


def predict_random_forest(model: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """
    Make predictions using trained Random Forest model.
    
    Args:
        model: Trained RandomForestRegressor
        X: Feature array (polynomial features)
    
    Returns:
        Array of predictions
    """
    return model.predict(X)


def evaluate_random_forest(
    model: RandomForestRegressor,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> dict:
    """
    Evaluate Random Forest model on training and test sets.
    
    This replicates the evaluation logic from the original notebook (Cells 63, 66, 72).
    
    Args:
        model: Trained RandomForestRegressor
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
    
    Returns:
        Dictionary with evaluation metrics for both train and test sets
    """
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Training metrics
    mse_train = mean_squared_error(y_train, y_pred_train)
    r2_train = r2_score(y_train, y_pred_train)
    
    # Test metrics
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    return {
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


def get_feature_importance_rf(
    model: RandomForestRegressor,
    feature_names: list = None
) -> pd.DataFrame:
    """
    Get feature importance from Random Forest model.
    
    Args:
        model: Trained RandomForestRegressor
        feature_names: Names of features (optional)
    
    Returns:
        DataFrame with feature importance scores
    """
    importances = model.feature_importances_
    
    if feature_names is None:
        feature_names = [f'feature_{i}' for i in range(len(importances))]
    elif len(feature_names) != len(importances):
        feature_names = [f'feature_{i}' for i in range(len(importances))]
    
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    df['importance_pct'] = df['importance'] * 100
    df['cumulative_pct'] = df['importance_pct'].cumsum()
    
    return df



