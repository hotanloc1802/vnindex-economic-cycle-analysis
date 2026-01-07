"""
Data merging functions for combining stock, macroeconomic, and interest rate data.
"""

import pandas as pd
from config.settings import YEAR_CUTOFF


def merge_stock_with_macroeconomic(
    stock_df: pd.DataFrame, 
    macro_df: pd.DataFrame,
    year_cutoff: int = YEAR_CUTOFF
) -> pd.DataFrame:
    """
    Merge stock data with macroeconomic indicators by year.
    
    Args:
        stock_df: Stock DataFrame with Date index
        macro_df: Macroeconomic DataFrame with Year index
        year_cutoff: Exclude data from this year onwards
    
    Returns:
        Merged DataFrame with macroeconomic indicators
    """
    # Extract year from Date index
    stock_df = stock_df.copy()
    stock_df['Year'] = stock_df.index.year
    
    # Select only columns that exist in macro_df
    expected_cols = ['GDP', 'Inflation', 'Unemployment_rate']
    available_cols = [col for col in expected_cols if col in macro_df.columns]
    
    if not available_cols:
        raise ValueError(
            f"No expected macroeconomic columns found. "
            f"Available columns: {list(macro_df.columns)}. "
            f"Expected: {expected_cols}"
        )
    
    # Merge with macroeconomic data (only available columns)
    merged_df = stock_df.merge(
        macro_df[available_cols], 
        left_on='Year', 
        right_index=True, 
        how='left'
    )
    
    # Sort by date
    merged_df = merged_df.sort_index(ascending=True)
    
    return merged_df


def merge_interest_rate(
    stock_df: pd.DataFrame,
    interest_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge stock data with interest rate data by monthly period.
    
    Args:
        stock_df: Stock DataFrame with Date index
        interest_df: Interest rate DataFrame with Date index
    
    Returns:
        DataFrame with Rate column added
    """
    stock_df = stock_df.copy()
    
    # Map interest rate by monthly period
    stock_df['Rate'] = stock_df.index.to_period('M').map(
        lambda date: interest_df['Rate'].get(date.to_timestamp(), None)
    )
    
    return stock_df


def aggregate_vnindex_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate VN-Index data to yearly values (last close price of each year).
    
    Args:
        df: VN-Index DataFrame with Date column
    
    Returns:
        DataFrame with Year as index and Close column
    """
    # Add Year column
    df = df.copy()
    df['Year'] = df['Date'].dt.year
    
    # Sort by Year and Date
    df = df.sort_values(['Year', 'Date'])
    
    # Get last value of Close for each year
    df_yearly = df.groupby('Year').last()['Close'].reset_index()
    
    # Set Year as index
    df_yearly.set_index('Year', inplace=True)
    
    return df_yearly



