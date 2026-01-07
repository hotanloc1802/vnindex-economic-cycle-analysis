"""
Macroeconomic feature engineering: lag variables and imputation.

This module creates lagged macroeconomic features and handles missing values.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from config.settings import LAG_DAYS


def create_lag_features(
    df: pd.DataFrame, 
    columns: list, 
    lag_days: int = LAG_DAYS,
    exclude_cols: list = None
) -> pd.DataFrame:
    """
    Create lagged features for specified columns.
    
    Args:
        df: DataFrame with columns to lag
        columns: List of column names to create lag features for
        lag_days: Number of days to lag
        exclude_cols: Columns to exclude from lagging (e.g., ['Close'])
    
    Returns:
        DataFrame with lag features added (column_name_lag_{lag_days})
    """
    if exclude_cols is None:
        exclude_cols = []
    
    df = df.copy()
    
    # Start with Close column (or other base columns)
    result_df = df[exclude_cols].copy() if exclude_cols else pd.DataFrame(index=df.index)
    
    # Create lag features for specified columns
    for column in columns:
        if column not in exclude_cols:
            lag_col_name = f'{column}_lag_{lag_days}'
            result_df[lag_col_name] = df[column].shift(lag_days)
    
    return result_df


def impute_missing_lag_values(
    df: pd.DataFrame,
    lag_column: str,
    feature_column: str = 'Close'
) -> pd.DataFrame:
    """
    Impute missing lag values using Linear Regression.
    
    This replicates the exact imputation logic from the original notebook.
    Uses Close price to predict missing lagged macroeconomic values.
    
    Args:
        df: DataFrame with lag column and feature column
        lag_column: Name of lagged column with missing values
        feature_column: Name of feature column to use for prediction (default: 'Close')
    
    Returns:
        DataFrame with imputed values
    """
    df = df.copy()
    
    # Step 1: Drop rows with NaN in lag column and feature column
    train_data = df.dropna(subset=[lag_column, feature_column])
    
    if len(train_data) == 0:
        return df
    
    # Step 2: Prepare training data
    X_train = train_data[[feature_column]]
    y_train = train_data[lag_column]
    
    # Step 3: Train Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Step 4: Predict missing values
    missing_data = df[df[lag_column].isna()]
    if len(missing_data) > 0:
        X_missing = missing_data[[feature_column]]
        predictions = model.predict(X_missing)
        
        # Step 5: Fill missing values with predictions
        df.loc[df[lag_column].isna(), lag_column] = predictions
    
    return df


def create_and_impute_lag_features(
    df: pd.DataFrame,
    macro_columns: list,
    lag_days: int = LAG_DAYS,
    base_column: str = 'Close'
) -> pd.DataFrame:
    """
    Create lag features and impute missing values for all macro columns.
    
    This function replicates the complete lag feature engineering pipeline
    from the original notebook (Cells 48-54).
    
    Args:
        df: DataFrame with Close and macroeconomic columns
        macro_columns: List of macroeconomic column names to lag
        lag_days: Number of days to lag
        base_column: Base column to keep (default: 'Close')
    
    Returns:
        DataFrame with lagged and imputed features
    """
    # Create lag features
    df_lagged = create_lag_features(
        df, 
        columns=macro_columns,
        lag_days=lag_days,
        exclude_cols=[base_column]
    )
    
    # Impute missing values for each lag column
    for col in macro_columns:
        lag_col = f'{col}_lag_{lag_days}'
        if lag_col in df_lagged.columns:
            df_lagged = impute_missing_lag_values(df_lagged, lag_col, base_column)
    
    return df_lagged




