"""Feature engineering package for technical indicators, macro features, and signals."""

from features.technical import (
    compute_sma,
    compute_ema,
    compute_rsi,
    compute_all_technical_indicators,
)
from features.macro import (
    create_lag_features,
    impute_missing_lag_values,
    create_and_impute_lag_features,
)
from features.signals import (
    compute_momentum_signal,
    compute_mean_reversion_signal,
    compute_trend_signal,
    compute_rsi_signal,
    compute_all_signals,
)
from features.time_series import (
    add_target_lag_features,
    add_rolling_statistics,
)

__all__ = [
    "compute_sma",
    "compute_ema",
    "compute_rsi",
    "compute_all_technical_indicators",
    "create_lag_features",
    "impute_missing_lag_values",
    "create_and_impute_lag_features",
    "compute_momentum_signal",
    "compute_mean_reversion_signal",
    "compute_trend_signal",
    "compute_rsi_signal",
    "compute_all_signals",
    "add_target_lag_features",
    "add_rolling_statistics",
]




