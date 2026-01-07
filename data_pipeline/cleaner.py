"""
Data cleaning functions for VN-Index analysis project.

This module handles data type conversions, numeric parsing, and missing value handling.
"""

import pandas as pd
import numpy as np
from config.settings import DATE_FORMAT


def convert_volume_to_number(value):
    """
    Convert volume string values to numeric.
    
    Handles formats like:
    - "1,234.5M" -> 1234500000
    - "500K" -> 500000
    - "2.5B" -> 2500000000
    
    Args:
        value: String or numeric value to convert
    
    Returns:
        Numeric value
    """
    if isinstance(value, str):
        value = value.replace(',', '')  # Remove commas
        if 'M' in value:
            return float(value.replace('M', '')) * 1_000_000
        elif 'K' in value:
            return float(value.replace('K', '')) * 1_000
        elif 'B' in value:
            return float(value.replace('B', '')) * 1_000_000_000
    return pd.to_numeric(value, errors='coerce')  # Convert remaining values to numeric


def clean_stock_data(df: pd.DataFrame, date_format: str = DATE_FORMAT) -> pd.DataFrame:
    """
    Clean stock data: parse dates, convert numeric columns, handle volume.
    
    This function replicates the exact cleaning logic from the original notebook.
    
    Args:
        df: DataFrame with stock data (after column renaming)
        date_format: Date format string for parsing
    
    Returns:
        Cleaned DataFrame with proper data types
    """
    # Parse date column
    df['Date'] = pd.to_datetime(df['Date'], format=date_format)
    
    # Convert numerical columns from strings to numbers, handling commas
    df['Close'] = pd.to_numeric(df['Close'].str.replace(',', '', regex=True), errors='coerce')
    df['Open'] = pd.to_numeric(df['Open'].str.replace(',', '', regex=True), errors='coerce')
    df['High'] = pd.to_numeric(df['High'].str.replace(',', '', regex=True), errors='coerce')
    df['Low'] = pd.to_numeric(df['Low'].str.replace(',', '', regex=True), errors='coerce')
    
    # Converting 'Change %' column by removing '%' symbol
    df['Change %'] = pd.to_numeric(
        df['Change %'].str.replace('%', '', regex=False).str.replace(',', '', regex=True),
        errors='coerce'
    )
    
    # Apply volume conversion function
    df['Volumne'] = df['Volumne'].apply(convert_volume_to_number)
    
    return df


def inspect_macroeconomic_structure(df: pd.DataFrame) -> dict:
    """
    Inspect the structure of macroeconomic data to help with debugging.
    
    Args:
        df: Raw DataFrame from Excel file
    
    Returns:
        Dictionary with structure information
    """
    info = {
        'columns': list(df.columns),
        'shape': df.shape,
        'first_few_rows': df.head(3).to_dict() if len(df) > 0 else {},
        'index_name': df.index.name,
    }
    return info


def clean_macroeconomic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and transform macroeconomic data from Excel format.
    
    This function replicates the exact transformation logic from the original notebook.
    
    Args:
        df: Raw DataFrame from Excel file
    
    Returns:
        Cleaned DataFrame with Year as index and GDP, Inflation, Unemployment_rate columns
    """
    from config.settings import MACRO_DROP_COLUMNS, MACRO_DROP_ROWS_FROM_INDEX
    
    # Drop unnecessary columns (only if they exist)
    cols_to_drop = [col for col in MACRO_DROP_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(cols_to_drop, axis=1)
    
    # Clean the column names by removing any parts after '[' (if present)
    df.columns = [df.columns[0]] + [col.split('[')[0] for col in df.columns[1:]]
    
    # Drop rows from index 3 onwards (likely to remove header or irrelevant rows)
    if len(df) > MACRO_DROP_ROWS_FROM_INDEX:
        df = df.drop(df.index[MACRO_DROP_ROWS_FROM_INDEX:])
    
    # Filter out rows where Series Name is NaN or empty
    df = df[df['Series Name'].notna()]
    
    # Set the 'Series Name' as the index of the DataFrame
    df.set_index('Series Name', inplace=True)
    
    # Reshape the data using melt, which transforms the data to a long format
    df_melted = df.reset_index().melt(id_vars='Series Name', var_name='Year', value_name='Value')
    
    # Pivot the table so that 'Year' becomes the index, 'Series Name' becomes columns, and 'Value' is the data
    df_pivoted = df_melted.pivot_table(index='Year', columns='Series Name', values='Value').reset_index()
    
    # Remove the name of the columns
    df_pivoted.columns.name = None
    
    # Debug: Print actual columns if there's a mismatch
    actual_columns = list(df_pivoted.columns)
    print(f"Columns after pivot: {actual_columns}")
    if len(actual_columns) != 4:  # Expected: Year + 3 macro indicators
        print(f"Note: Found {len(actual_columns)} columns (expected 4: Year + 3 indicators)")
        print("This is normal if your Excel file has a different structure.")
    
    # Create a mapping for expected column names
    # Map common variations of series names to standard names
    column_mapping = {}
    for col in df_pivoted.columns:
        col_lower = str(col).lower()
        if col == 'Year':
            column_mapping[col] = 'Year'
        elif 'gdp' in col_lower or 'gross domestic product' in col_lower:
            column_mapping[col] = 'GDP'
        elif 'inflation' in col_lower or 'consumer price' in col_lower:
            column_mapping[col] = 'Inflation'
        elif 'unemployment' in col_lower or 'unemployed' in col_lower:
            column_mapping[col] = 'Unemployment_rate'
        else:
            # Keep original name if no match found
            column_mapping[col] = col
    
    # Rename columns based on mapping
    df_pivoted = df_pivoted.rename(columns=column_mapping)
    
    # Ensure we have Year column
    if 'Year' not in df_pivoted.columns:
        raise ValueError("Could not find 'Year' column after pivot. Check Excel file structure.")
    
    # Convert 'Year' to datetime format and extract only the year
    df_pivoted['Year'] = pd.to_datetime(df_pivoted['Year']).dt.year
    
    # Set 'Year' as the index of the DataFrame
    df_pivoted.set_index('Year', inplace=True)
    
    # Select only the expected columns if they exist
    expected_cols = ['GDP', 'Inflation', 'Unemployment_rate']
    available_cols = [col for col in expected_cols if col in df_pivoted.columns]
    
    if not available_cols:
        raise ValueError(
            f"Could not find expected macroeconomic columns. "
            f"Found columns: {list(df_pivoted.columns)}. "
            f"Expected: {expected_cols}"
        )
    
    # Return only the columns we have
    return df_pivoted[available_cols]


def clean_interest_rate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean interest rate data and set Date as index.
    
    Args:
        df: DataFrame with Year and Month columns
    
    Returns:
        DataFrame with Date as index and Rate column
    """
    # Create Date column from Year and Month
    df['Date'] = pd.to_datetime(
        df['Year'].astype(str) + df['Month'].astype(str).str.zfill(2), 
        format='%Y%m'
    )
    
    # Set Date as index
    df.set_index('Date', inplace=True)
    
    # Drop Year and Month columns
    df.drop(columns=['Year', 'Month'], inplace=True)
    
    return df


def prepare_vcb_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare VCB data: forward fill missing values, set Date as index, sort.
    
    Args:
        df: Cleaned VCB DataFrame
    
    Returns:
        Prepared DataFrame ready for analysis
    """
    # Forward fill missing values
    df = df.ffill()
    
    # Set Date as index
    df.set_index('Date', inplace=True)
    
    # Sort by date
    df = df.sort_index(ascending=True)
    
    return df



