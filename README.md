# VN-Index Economic Cycle Analysis & Stock Price Prediction

## Quantitative Research Pipeline

This project has been refactored from a monolithic Jupyter notebook into a clean, modular quantitative research pipeline suitable for buy-side research and quantitative trading analysis.

---

## Project Structure

```
CV_Project/
├── config/                 # Configuration settings
│   ├── __init__.py
│   └── settings.py        # All hard-coded parameters centralized
│
├── data_pipeline/         # Data loading, cleaning, merging
│   ├── __init__.py
│   ├── loader.py          # CSV/Excel loading functions
│   ├── cleaner.py         # Data cleaning and type conversion
│   └── merger.py          # Data merging operations
│
├── features/              # Feature engineering
│   ├── __init__.py
│   ├── technical.py       # Technical indicators (SMA, EMA, RSI)
│   ├── macro.py           # Macroeconomic lag features
│   └── signals.py         # Trading signals (momentum, mean-reversion, trend)
│
├── analysis/              # Analysis and evaluation
│   ├── __init__.py
│   ├── economic_cycle.py  # Economic stage clustering and ANOVA
│   ├── performance.py      # Performance metrics (returns, Sharpe, drawdown)
│   └── visualization.py   # Plotting functions
│
├── models/                # Predictive models
│   ├── __init__.py
│   ├── random_forest.py   # Random Forest model
│   └── lstm.py            # LSTM deep learning model
│
├── notebooks/             # Clean orchestration notebooks
│   └── main_analysis.ipynb  # Main research pipeline
│
├── reports/               # Research outputs
│   └── research_summary.md  # Research findings summary
│
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

---

## Key Features

### 1. **Modular Architecture**
- Separated concerns: data pipeline, features, analysis, models
- Reusable functions across different analyses
- Easy to test and maintain

### 2. **Configuration Management**
- All parameters centralized in `config/settings.py`
- Easy to adjust without code changes
- File paths, model parameters, hyperparameters all configurable

### 3. **Preserved Model Logic**
- **No changes** to model algorithms, parameters, or results
- Exact replication of original notebook logic
- Same random seeds for reproducibility

### 4. **Research Focus**
- Signal construction for analysis (NOT trading execution)
- Performance metrics for evaluation
- Market regime analysis
- Model comparison and evaluation

---

## Installation

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure data file paths**:
   - **Option A**: Update `config/settings.py` (see `SETUP_GUIDE.md` for details)
   - **Option B**: Run interactive setup: `python config/setup_paths.py`
   - **Option C**: Pass paths directly in your notebook (see example below)

   **Quick Example** (if files are in different locations):
   ```python
   from pathlib import Path
   df_macro = load_macroeconomic_data(Path("path/to/your/file.xlsx"))
   ```

---

## Usage

### Running the Main Analysis

Open `notebooks/main_analysis.ipynb` and execute cells sequentially:

1. **Data Loading**: Load and clean VN-Index, macroeconomic, and stock data
2. **Economic Cycle Analysis**: Identify market regimes using clustering
3. **Feature Engineering**: Create lag features and technical indicators
4. **Model Training**: Train Random Forest and LSTM models
5. **Performance Analysis**: Evaluate models and analyze by economic stage
6. **Visualization**: Generate plots and charts

### Using Individual Modules

```python
from data_pipeline import load_vnindex_data, clean_stock_data
from features import compute_all_technical_indicators
from models import train_random_forest

# Load and clean data
df = load_vnindex_data()
df_clean = clean_stock_data(df)

# Add technical indicators
df_with_features = compute_all_technical_indicators(df_clean)

# Train model
X_train, X_test, y_train, y_test, scaler, poly = prepare_features(df_with_features)
model = train_random_forest(X_train, y_train)
```

---

## Research Findings

See `reports/research_summary.md` for detailed findings:

- **4 Economic Regimes Identified**: Peak, Recession, Recovery, Trough
- **Significant Stage Differences**: ANOVA p-value = 0.0168
- **Random Forest Performance**: R² = 0.9969, RMSE = 634.63
- **LSTM Performance**: R² = 0.7956, RMSE = 404.89
- **Optimal Lag Period**: 360 days for macroeconomic indicators

---

## Key Parameters

All parameters are configurable in `config/settings.py`:

- **LAG_DAYS**: 360 (optimal lag for macro indicators)
- **TRAIN_TEST_SPLIT**: 0.8 (80% training, 20% testing)
- **RANDOM_STATE**: 42 (for reproducibility)
- **LSTM_TIME_STEP**: 60 (lookback window)
- **KMEANS_N_CLUSTERS**: 4 (economic stages)

---

## Validation

The refactored code:
- ✅ Preserves exact model logic and parameters
- ✅ Maintains same random seeds for reproducibility
- ✅ Produces identical DataFrame structures
- ✅ No changes to scientific conclusions
- ✅ Focus on research, not trading execution

---

## Module Documentation

### Data Pipeline
- **loader.py**: Load CSV/Excel files with proper column mapping
- **cleaner.py**: Convert data types, handle missing values, parse dates
- **merger.py**: Merge stock, macroeconomic, and interest rate data

### Features
- **technical.py**: Compute SMA, EMA, RSI indicators
- **macro.py**: Create lagged macroeconomic features with imputation
- **signals.py**: Construct momentum, mean-reversion, and trend signals

### Analysis
- **economic_cycle.py**: K-Means clustering for regime identification, ANOVA testing
- **performance.py**: Calculate returns, volatility, Sharpe ratio, drawdown
- **visualization.py**: Plot distributions, correlations, time series, comparisons

### Models
- **random_forest.py**: Feature preparation, training, hyperparameter optimization
- **lstm.py**: Sequence preparation, model building, training, prediction

---

## Notes

- **Research Only**: Signals and models are for research analysis, NOT trading execution
- **No Backtesting**: No backtesting engine implemented (as per requirements)
- **Reproducibility**: All random seeds preserved for exact reproducibility
- **Extensibility**: Easy to add new features, models, or analysis methods

---

## Future Enhancements

Potential extensions (not implemented):
- Additional technical indicators
- More sophisticated signal combinations
- Ensemble models
- Extended time period analysis
- Additional stocks/indices

---

## Contact & Support

For questions about the refactored pipeline or research findings, refer to:
- `reports/research_summary.md` for research insights
- `config/settings.py` for parameter documentation
- Individual module docstrings for function details

# vnindex-economic-cycle-analysis
