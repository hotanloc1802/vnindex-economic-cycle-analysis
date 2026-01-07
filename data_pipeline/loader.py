"""
Data loading functions for VN-Index analysis project.

This module handles loading raw data from CSV and Excel files.
"""

import pandas as pd
from pathlib import Path
from config.settings import DATA_PATHS, COLUMN_MAPPINGS, DATE_FORMAT


def _check_file_exists(file_path: Path, file_type: str = "file") -> None:
    """
    Check if file exists and raise helpful error if not.
    
    Args:
        file_path: Path to check
        file_type: Type of file for error message
    
    Raises:
        FileNotFoundError: If file doesn't exist, with helpful message
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_type.capitalize()} not found: {file_path}\n\n"
            f"Please update the file path in config/settings.py:\n"
            f"1. Locate your data file\n"
            f"2. Update DATA_PATHS dictionary in config/settings.py\n"
            f"3. Or pass the file_path parameter directly to the load function\n\n"
            f"Example:\n"
            f"  from pathlib import Path\n"
            f"  df = load_macroeconomic_data(Path('path/to/your/file.xlsx'))"
        )


def load_vnindex_data(file_path: Path = None) -> pd.DataFrame:
    """
    Load VN-Index CSV data and perform initial column renaming.
    
    Args:
        file_path: Path to VN-Index CSV file. If None, uses default from config.
    
    Returns:
        DataFrame with renamed columns (not yet cleaned)
    
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if file_path is None:
        file_path = DATA_PATHS["vnindex_2003_2023"]
    
    _check_file_exists(file_path, "VN-Index CSV file")
    
    df = pd.read_csv(file_path)
    
    # Rename columns (Vietnamese to English)
    df = df.rename(columns=COLUMN_MAPPINGS["vnindex"])
    
    return df


def load_stock_data(file_path: Path) -> pd.DataFrame:
    """
    Load stock CSV data (VCB, VNINDEX, Dow Jones) and perform initial column renaming.
    
    Args:
        file_path: Path to stock CSV file
    
    Returns:
        DataFrame with renamed columns (not yet cleaned)
    
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    _check_file_exists(file_path, "Stock CSV file")
    
    df = pd.read_csv(file_path)
    
    # Rename columns (Vietnamese to English)
    df = df.rename(columns=COLUMN_MAPPINGS["vnindex"])
    
    return df


def load_macroeconomic_data(file_path: Path = None) -> pd.DataFrame:
    """
    Load macroeconomic indicators from Excel file.
    
    Args:
        file_path: Path to Excel file. If None, uses default from config.
    
    Returns:
        Raw DataFrame before transformation
    
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if file_path is None:
        file_path = DATA_PATHS["macroeconomics"]
    
    _check_file_exists(file_path, "Macroeconomic Excel file")
    
    df = pd.read_excel(file_path)
    
    return df


def load_interest_rate_data(file_path: Path = None) -> pd.DataFrame:
    """
    Load interest rate data from Excel file.
    
    Args:
        file_path: Path to Excel file. If None, uses default from config.
    
    Returns:
        DataFrame with Year and Month columns
    
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if file_path is None:
        file_path = DATA_PATHS["interest_rate"]
    
    _check_file_exists(file_path, "Interest rate Excel file")
    
    df = pd.read_excel(file_path)
    
    return df

