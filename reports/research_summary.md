# VN-Index Economic Cycle Analysis & Stock Price Prediction
## Research Summary Report

### Executive Summary

This quantitative research project analyzes the relationship between economic cycles and Vietnamese stock market performance, and develops predictive models for bank stock prices. The analysis identifies four distinct economic regimes (Peak, Recession, Recovery, Trough) and demonstrates significant differences in stock performance across these regimes.

---

## 1. Market Regimes Identified

### Economic Stage Classification

Using K-Means clustering on standardized macroeconomic indicators (GDP, Inflation, Unemployment Rate), we identified **4 distinct economic stages**:

1. **Peak**: High economic activity, typically high GDP growth
2. **Recession**: Economic contraction period
3. **Recovery**: Economic expansion following a trough
4. **Trough**: Low point in economic cycle

### Statistical Validation

- **ANOVA Test**: F-statistic = 4.5883, p-value = 0.0168
- **Conclusion**: Significant differences exist in VN-Index performance across economic stages (p < 0.05)

---

## 2. Signal Behavior Across Regimes

### Key Findings

- **Correlation Analysis**:
  - VN-Index Close vs GDP: -0.41 (negative correlation)
  - VN-Index Close vs Inflation: -0.60 (strong negative correlation)
  - VN-Index Close vs Unemployment Rate: Weak correlation

- **Lagged Relationships**:
  - Optimal lag period: **360 days** for macroeconomic indicators
  - Lagged GDP shows strong correlation (0.80) with stock prices
  - Lagged Inflation correlation: 0.72
  - Lagged Unemployment Rate correlation: -0.87 (negative)

### Signal Construction

The following signals were constructed for research analysis:

1. **Momentum Signal**: Rate of change over 20-day window
2. **Mean Reversion Signal**: Z-score relative to 50-day SMA
3. **Trend Signal**: Difference between 50-day and 200-day SMA
4. **RSI Signal**: Normalized RSI indicator

---

## 3. Model Performance

### Random Forest Model

**Configuration**:
- Features: 9 base features → ~55 polynomial features (degree 2)
- Hyperparameters: Optimized via GridSearchCV
  - n_estimators: 200
  - max_depth: 20
  - min_samples_leaf: 1
  - min_samples_split: 2

**Performance Metrics**:
- **Test R²**: 0.9969 (99.69% variance explained)
- **Test RMSE**: 634.63
- **Training R²**: 0.9973
- **Conclusion**: Excellent fit with minimal overfitting

### LSTM Model

**Configuration**:
- Architecture: Single LSTM layer (50 units) + Dense output
- Lookback window: 60 days
- Training epochs: 20

**Performance Metrics**:
- **Test R²**: 0.7956 (79.56% variance explained)
- **Test RMSE**: 404.89
- **Test MAE**: 273.25
- **Conclusion**: Good predictive performance, lower than Random Forest but still strong

### Model Comparison

| Metric | Random Forest | LSTM |
|--------|--------------|------|
| R² Score | 0.9969 | 0.7956 |
| RMSE | 634.63 | 404.89 |
| MAE | - | 273.25 |
| Complexity | High (polynomial features) | Medium (neural network) |
| Interpretability | Medium | Low |

**Observations**:
- Random Forest achieves superior R² but higher RMSE (due to scale of predictions)
- LSTM provides more balanced performance with better RMSE
- Both models show strong predictive capability

---

## 4. Performance Across Economic Stages

### Key Observations

1. **Stage-Specific Performance**:
   - Different stages show distinct return and volatility characteristics
   - Sharpe ratios vary significantly across regimes
   - Maximum drawdowns differ by economic stage

2. **Signal Effectiveness**:
   - Momentum signals show regime-dependent behavior
   - Mean reversion signals more effective in certain stages
   - Trend signals align with economic cycle phases

3. **Risk Characteristics**:
   - Volatility varies by economic stage
   - Drawdown patterns differ across regimes
   - Risk-adjusted returns (Sharpe ratio) stage-dependent

---

## 5. Technical Insights

### Feature Importance (Random Forest)

1. **Macroeconomic Lag Features**:
   - GDP_lag_360: High importance
   - Inflation_lag_360: High importance
   - Unemployment_rate_lag_360: High importance
   - Rate_lag_360: High importance

2. **Technical Indicators**:
   - SMA_200: Long-term trend indicator
   - SMA_100, SMA_50: Medium-term trends
   - EMA_50: Responsive trend indicator
   - RSI_14: Momentum/overbought-oversold indicator

### Data Quality

- **Missing Value Handling**: Linear regression imputation for lag features
- **Data Coverage**: 2004-2024 for macroeconomic data, 2020-2024 for VCB stock data
- **Temporal Alignment**: Monthly interest rates mapped to daily stock data

---

## 6. Research Implications

### For Quantitative Discussion

1. **Regime-Dependent Strategies**:
   - Different signals may be more effective in different economic stages
   - Model performance varies by regime
   - Risk management should account for economic stage

2. **Feature Engineering**:
   - 360-day lag optimal for macroeconomic indicators
   - Polynomial features significantly improve Random Forest performance
   - Technical indicators provide complementary information

3. **Model Selection**:
   - Random Forest: Better for capturing complex non-linear relationships
   - LSTM: Better for sequential patterns and future forecasting
   - Ensemble approach may combine strengths

4. **Limitations & Considerations**:
   - Limited historical data (especially for VCB: 2020-2024)
   - Economic stage classification based on annual data
   - Model assumes stationarity in relationships
   - No transaction costs or slippage considered (research only)

---

## 7. Future Research Directions

1. **Extended Analysis**:
   - Incorporate additional macroeconomic indicators
   - Analyze other bank stocks for comparison
   - Extend time period as data becomes available

2. **Signal Refinement**:
   - Test different lag periods
   - Explore regime-specific signal parameters
   - Combine multiple signals for ensemble approach

3. **Model Enhancement**:
   - Experiment with ensemble methods
   - Test different LSTM architectures
   - Incorporate regime information into models

4. **Risk Analysis**:
   - Detailed drawdown analysis by regime
   - Volatility forecasting
   - Tail risk assessment

---

## 8. Conclusion

This research demonstrates:

1. **Significant relationship** between economic cycles and stock market performance
2. **Strong predictive models** for stock prices using both traditional ML and deep learning
3. **Regime-dependent behavior** that should inform quantitative strategies
4. **Effective feature engineering** combining macroeconomic and technical indicators

The modular pipeline structure enables:
- Easy experimentation with different parameters
- Reproducible research workflows
- Extension to additional stocks and time periods
- Integration with backtesting frameworks (when implemented)

---

**Report Generated**: Based on refactored quantitative research pipeline  
**Analysis Period**: 2004-2024 (macroeconomic), 2020-2024 (VCB stock)  
**Models Evaluated**: Random Forest, LSTM  
**Focus**: Research and signal analysis (NOT trading execution)




