"""
Configuration settings for VN-Index Economic Cycle Analysis and Stock Price Prediction

All hard-coded values from the original notebook are centralized here.
"""

import os
from pathlib import Path

# ==================== FILE PATHS ====================
# Base data directory - update these paths for your environment
BASE_DATA_DIR = Path("D:/Down")
ONEDRIVE_DATA_DIR = Path(
    r"C:\Users\ADMIN\OneDrive - Trường ĐH CNTT - University of Information Technology\effort\ki1_nam3\Phân tích thống kê\Đồ án"
)

# Data file paths
DATA_PATHS = {
    "vnindex_2003_2023": BASE_DATA_DIR / "VNINDEX-2003-2023.csv",
    "vnindex_2022_2024": ONEDRIVE_DATA_DIR / "VNINDEX-20222024.csv",
    "dowjones_2022_2024": ONEDRIVE_DATA_DIR / "DowJone20222024.csv",
    "vcb": ONEDRIVE_DATA_DIR / "VCB.csv",
    "macroeconomics": ONEDRIVE_DATA_DIR / "P_Data_Extract_From_World_Development_Indicators (2).xlsx",
    "interest_rate": ONEDRIVE_DATA_DIR / "Rate.xlsx",
}

# ==================== DATA PREPROCESSING ====================
# Column name mappings (Vietnamese to English)
COLUMN_MAPPINGS = {
    "vnindex": {
        "Ngày": "Date",
        "Lần cuối": "Close",
        "Mở": "Open",
        "Cao": "High",
        "Thấp": "Low",
        "KL": "Volumne",
        "% Thay đổi": "Change %"
    }
}

# Date format for parsing
DATE_FORMAT = "%d/%m/%Y"

# ==================== FEATURE ENGINEERING ====================
# Lag parameters
LAG_DAYS = 360  # Primary lag used for macroeconomic indicators
LAG_TEST_VALUES = [90, 180, 270, 360, 480, 600]  # Lags tested for correlation analysis

# Technical indicator windows
TECHNICAL_INDICATORS = {
    "SMA_50": 50,
    "SMA_100": 100,
    "SMA_200": 200,
    "EMA_50": 50,
    "RSI_14": 14,
}

# ==================== ECONOMIC CYCLE ANALYSIS ====================
# Clustering parameters
KMEANS_N_CLUSTERS = 4
KMEANS_RANDOM_STATE = 42
KMEANS_ELBOW_MAX_K = 10

# Economic stage labels
ECONOMIC_STAGES = {
    0: "Trough",
    1: "Recovery",
    2: "Peak",
    3: "Recession"
}

# ANOVA significance level
ANOVA_ALPHA = 0.05

# ==================== RANDOM FOREST MODEL ====================
# Random seed for reproducibility
RANDOM_STATE = 42

# Train-test split
TRAIN_TEST_SPLIT = 0.8  # 80% training, 20% testing

# Polynomial features
POLYNOMIAL_DEGREE = 2

# Random Forest hyperparameters (initial)
RF_INITIAL_PARAMS = {
    "n_estimators": 150,
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_leaf": 4,
    "min_samples_split": 2,
    "random_state": RANDOM_STATE,
}

# Random Forest hyperparameters (optimized via GridSearchCV)
RF_OPTIMIZED_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "random_state": RANDOM_STATE,
}

# GridSearchCV parameters
GRID_SEARCH_PARAMS = {
    "n_estimators": [100, 150, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt"],
}

GRID_SEARCH_CV = 5  # 5-fold cross-validation
GRID_SEARCH_N_JOBS = -1  # Use all CPU cores
GRID_SEARCH_SCORING = "neg_mean_squared_error"

# Feature columns for Random Forest
RF_FEATURES = [
    "Rate_lag_360",
    "GDP_lag_360",
    "Inflation_lag_360",
    "Unemployment_rate_lag_360",
    "SMA_200",
    "SMA_100",
    "SMA_50",
    "EMA_50",
    "RSI_14",
]

# ==================== LSTM MODEL ====================
# Time series parameters
LSTM_TIME_STEP = 60  # Lookback window (days)
LSTM_BATCH_SIZE = 32
LSTM_EPOCHS = 20
LSTM_UNITS = 50

# LSTM prediction horizon
LSTM_PREDICTION_DAYS = 10

# Scaling range for MinMaxScaler
SCALER_RANGE = (0, 1)

# ==================== DATA FILTERING ====================
# Year cutoff for analysis
YEAR_CUTOFF = 2024  # Exclude data from this year onwards in some analyses

# Abnormal value filtering
FILTER_YEAR_2006 = True  # Filter out year 2006 as abnormal value

# ==================== VISUALIZATION ====================
# Plot settings
PLOT_FIGSIZE_STANDARD = (10, 6)
PLOT_FIGSIZE_WIDE = (12, 6)
PLOT_FIGSIZE_LARGE = (14, 7)
PLOT_FIGSIZE_MATRIX = (10, 8)
PLOT_FIGSIZE_MULTI = (18, 12)

# Histogram bins
HISTOGRAM_BINS = 30

# ==================== MACROECONOMIC DATA PROCESSING ====================
# Columns to drop from raw macroeconomic data
MACRO_DROP_COLUMNS = ["Series Code", "Country Name", "Country Code"]

# Rows to drop from raw macroeconomic data (header rows)
MACRO_DROP_ROWS_FROM_INDEX = 3

# Final macroeconomic column names
MACRO_COLUMNS = ["Year", "GDP", "Inflation", "Unemployment_rate"]

