"""Model package for Random Forest and LSTM stock price prediction."""

from models.random_forest import (
    prepare_features,
    train_random_forest,
    optimize_hyperparameters,
    predict_random_forest,
    evaluate_random_forest,
    get_feature_importance_rf,
)

# Import validation functions
try:
    from models.validation import (
        create_chronological_split,
        evaluate_time_aware,
        evaluate_by_regime,
        evaluate_by_volatility_regime,
        analyze_temporal_stability,
    )
    VALIDATION_AVAILABLE = True
except ImportError:
    VALIDATION_AVAILABLE = False

# Lazy import LSTM functions to avoid TensorFlow import errors if not available
try:
    from models.lstm import (
        prepare_lstm_data,
        build_lstm_model,
        train_lstm,
        predict_lstm,
        predict_future_lstm,
    )
    LSTM_AVAILABLE = True
except ImportError as e:
    LSTM_AVAILABLE = False
    LSTM_IMPORT_ERROR = str(e)
    # Create dummy functions that raise informative errors
    def _lstm_not_available(*args, **kwargs):
        raise ImportError(
            f"LSTM functions are not available. Error: {LSTM_IMPORT_ERROR}\n"
            "Please install TensorFlow: pip install tensorflow>=2.10.0"
        )
    prepare_lstm_data = _lstm_not_available
    build_lstm_model = _lstm_not_available
    train_lstm = _lstm_not_available
    predict_lstm = _lstm_not_available
    predict_future_lstm = _lstm_not_available

__all__ = [
    "prepare_features",
    "train_random_forest",
    "optimize_hyperparameters",
    "predict_random_forest",
    "evaluate_random_forest",
    "get_feature_importance_rf",
    "prepare_lstm_data",
    "build_lstm_model",
    "train_lstm",
    "predict_lstm",
    "predict_future_lstm",
]

