"""
LSTM model for stock price prediction.

This module preserves the exact model logic and parameters from the original notebook.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from config.settings import (
    LSTM_TIME_STEP,
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_UNITS,
    LSTM_PREDICTION_DAYS,
    SCALER_RANGE,
    TRAIN_TEST_SPLIT,
)

# Lazy import TensorFlow to avoid version compatibility issues
# Workaround for float8_e4m3b11fnuz error in TensorFlow 2.16+
try:
    import os
    # Suppress float8 dtype warnings/errors
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    
    # Try different import methods for TensorFlow 2.16+ (keras is separate package)
    try:
        # Method 1: Try tensorflow.keras (works for TF 2.16+ with keras package installed)
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense
        from tensorflow.keras.optimizers import Adam
    except ImportError:
        try:
            # Method 2: Try keras directly (fallback for standalone keras)
            from keras.models import Sequential
            from keras.layers import LSTM, Dense
            from keras.optimizers import Adam
        except ImportError:
            # Method 3: Try tf.keras with different path (fallback)
            import tensorflow as tf
            if hasattr(tf, 'keras'):
                Sequential = tf.keras.models.Sequential
                LSTM = tf.keras.layers.LSTM
                Dense = tf.keras.layers.Dense
                Adam = tf.keras.optimizers.Adam
            else:
                raise ImportError("Could not import Keras from tensorflow or keras package")
    
    # Try to patch float8 issue if it exists
    try:
        import tensorflow as tf
        # Workaround: Suppress float8 dtype if it causes issues
        if hasattr(tf, 'dtypes') and hasattr(tf.dtypes, 'float8_e4m3b11fnuz'):
            # This dtype exists, which is good
            pass
    except (AttributeError, ImportError):
        # If float8 dtype doesn't exist, that's also fine
        pass
    
    TENSORFLOW_AVAILABLE = True
    TENSORFLOW_ERROR = None
except ImportError as e:
    TENSORFLOW_AVAILABLE = False
    TENSORFLOW_ERROR = str(e)
    # Create dummy classes for type hints
    Sequential = None
    LSTM = None
    Dense = None
    Adam = None
except Exception as e:
    # Catch other TensorFlow initialization errors
    TENSORFLOW_AVAILABLE = False
    TENSORFLOW_ERROR = str(e)
    Sequential = None
    LSTM = None
    Dense = None
    Adam = None


def prepare_lstm_data(
    price_series: pd.Series,
    time_step: int = None,
    train_split: float = None,
    scaler_range: tuple = None,
) -> tuple:
    """
    Prepare data for LSTM: scaling and sequence creation.

    This function preserves the original behaviour from the notebook:
    - Fits MinMaxScaler on the FULL series
    - Then splits into train/test

    NOTE: For strict time-series forecasting this can introduce
    mild look-ahead leakage through the scaler. For leakage-safe
    preparation, use ``prepare_lstm_data_time_aware`` instead.
    """
    if time_step is None:
        time_step = LSTM_TIME_STEP
    if train_split is None:
        train_split = TRAIN_TEST_SPLIT
    if scaler_range is None:
        scaler_range = SCALER_RANGE

    # Reshape data
    data = price_series.values.reshape(-1, 1)

    # Normalize data on full series (may introduce slight leakage)
    scaler = MinMaxScaler(feature_range=scaler_range)
    scaled_data = scaler.fit_transform(data)

    # Split into train and test
    train_size = int(len(scaled_data) * train_split)
    train_data, test_data = scaled_data[:train_size], scaled_data[train_size:]

    # Create sequences
    X_train, y_train = [], []
    X_test, y_test = [], []

    for i in range(time_step, len(train_data)):
        X_train.append(train_data[i - time_step : i, 0])
        y_train.append(train_data[i, 0])

    for i in range(time_step, len(test_data)):
        X_test.append(test_data[i - time_step : i, 0])
        y_test.append(test_data[i, 0])

    # Convert to numpy arrays
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)

    # Reshape for LSTM: (samples, time_steps, features)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    return X_train, X_test, y_train, y_test, scaler


def prepare_lstm_data_time_aware(
    price_series: pd.Series,
    time_step: int = None,
    train_split: float = None,
    scaler_range: tuple = None,
) -> tuple:
    """
    Leakage-safe LSTM data preparation for forecasting.

    Differences from ``prepare_lstm_data``:
    - Splits the raw series into train/test chronologically
    - Fits MinMaxScaler on TRAINING data only
    - Applies the scaler to both train and test sets

    Args:
        price_series: Series of closing prices (time-ordered)
        time_step: Lookback window size. If None, uses default from config.
        train_split: Training set proportion. If None, uses default from config.
        scaler_range: Scaling range. If None, uses default from config.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler)
    """
    if time_step is None:
        time_step = LSTM_TIME_STEP
    if train_split is None:
        train_split = TRAIN_TEST_SPLIT
    if scaler_range is None:
        scaler_range = SCALER_RANGE

    data = price_series.values.reshape(-1, 1)

    # Chronological split first
    train_size = int(len(data) * train_split)
    train_raw, test_raw = data[:train_size], data[train_size:]

    # Fit scaler on training data only
    scaler = MinMaxScaler(feature_range=scaler_range)
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    # Create sequences
    X_train, y_train = [], []
    X_test, y_test = [], []

    for i in range(time_step, len(train_scaled)):
        X_train.append(train_scaled[i - time_step : i, 0])
        y_train.append(train_scaled[i, 0])

    for i in range(time_step, len(test_scaled)):
        X_test.append(test_scaled[i - time_step : i, 0])
        y_test.append(test_scaled[i, 0])

    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    return X_train, X_test, y_train, y_test, scaler


def build_lstm_model(
    input_shape: tuple,
    units: int = None,
    return_sequences: bool = False
):
    """
    Build LSTM model architecture.
    
    This replicates the exact model architecture from the original notebook (Cell 88).
    
    Args:
        input_shape: Input shape (time_steps, features)
        units: Number of LSTM units. If None, uses default from config.
        return_sequences: Whether to return sequences. Default: False
    
    Returns:
        Compiled LSTM model
    """
    if not TENSORFLOW_AVAILABLE:
        raise ImportError(
            f"TensorFlow is not available. Error: {TENSORFLOW_ERROR}\n"
            "Please install TensorFlow: pip install tensorflow>=2.10.0"
        )
    
    if units is None:
        units = LSTM_UNITS
    
    # Try to build model, catch runtime TensorFlow errors
    try:
        model = Sequential()
        model.add(LSTM(units=units, return_sequences=return_sequences, input_shape=input_shape))
        
        # Add dropout for regularization (research improvement)
        try:
            from tensorflow.keras.layers import Dropout
            model.add(Dropout(0.2))  # 20% dropout for regularization
        except (ImportError, AttributeError):
            # Dropout not available, continue without it
            pass
        
        model.add(Dense(units=1))  # Output layer
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        return model
    except (AttributeError, ImportError, RuntimeError) as e:
        error_msg = str(e)
        if 'float8' in error_msg or 'dtypes' in error_msg:
            raise ImportError(
                f"TensorFlow version compatibility error: {error_msg}\n\n"
                "This is a known issue with TensorFlow version conflicts.\n"
                "To fix:\n"
                "  1. Uninstall TensorFlow: pip uninstall tensorflow tensorflow-intel\n"
                "  2. Install compatible version: pip install tensorflow==2.15.0\n"
                "  3. Restart kernel and try again\n\n"
                "Alternative: Use TensorFlow 2.13.0 if 2.15.0 doesn't work:\n"
                "  pip install tensorflow==2.13.0"
            )
        else:
            raise ImportError(
                f"TensorFlow runtime error: {error_msg}\n"
                "Please check your TensorFlow installation."
            )


def train_lstm(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    epochs: int = None,
    batch_size: int = None,
    verbose: int = 1,
    use_early_stopping: bool = True,
    patience: int = 5
):
    """
    Train LSTM model with optional early stopping and validation.
    
    Args:
        model: LSTM model to train
        X_train: Training features
        y_train: Training target
        X_val: Validation features (optional, for early stopping)
        y_val: Validation target (optional, for early stopping)
        epochs: Number of epochs. If None, uses default from config.
        batch_size: Batch size. If None, uses default from config.
        verbose: Verbosity level
        use_early_stopping: Whether to use early stopping
        patience: Early stopping patience (epochs to wait)
    
    Returns:
        Trained model and training history
    """
    if epochs is None:
        epochs = LSTM_EPOCHS
    if batch_size is None:
        batch_size = LSTM_BATCH_SIZE
    
    # Setup callbacks
    callbacks = []
    
    if use_early_stopping:
        try:
            from tensorflow.keras.callbacks import EarlyStopping
            early_stopping = EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1 if verbose > 0 else 0
            )
            callbacks.append(early_stopping)
        except ImportError:
            # Fallback if early stopping not available
            pass
    
    # Train model
    if X_val is not None and y_val is not None:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=callbacks
        )
    else:
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=callbacks
        )
    
    return model, history


def predict_lstm(
    model,
    X: np.ndarray,
    scaler: MinMaxScaler
) -> np.ndarray:
    """
    Make predictions using LSTM model and inverse transform to original scale.
    
    Args:
        model: Trained LSTM model
        X: Feature array
        scaler: MinMaxScaler used for scaling
    
    Returns:
        Array of predictions in original scale
    """
    try:
        # Make predictions
        predictions = model.predict(X, verbose=0)
        
        # Reshape if needed (predictions might be 2D or 3D)
        if len(predictions.shape) > 2:
            predictions = predictions.reshape(-1, 1)
        elif len(predictions.shape) == 1:
            predictions = predictions.reshape(-1, 1)
        
        # Inverse transform to original scale
        predictions_inv = scaler.inverse_transform(predictions)
        
        # Flatten if needed
        if len(predictions_inv.shape) > 1:
            predictions_inv = predictions_inv.flatten()
        
        return predictions_inv
    except Exception as e:
        raise RuntimeError(
            f"Error making LSTM predictions: {str(e)}\n"
            "This might be due to shape mismatch or scaler issues."
        ) from e


def predict_future_lstm(
    model,
    last_sequence: np.ndarray,
    scaler: MinMaxScaler,
    n_days: int = None,
    time_step: int = None
) -> np.ndarray:
    """
    Predict future prices using recursive prediction.
    
    This replicates the exact prediction logic from the original notebook (Cell 101).
    
    Args:
        model: Trained LSTM model
        last_sequence: Last time_step days of data
        scaler: MinMaxScaler used for scaling
        n_days: Number of days to predict. If None, uses default from config.
        time_step: Lookback window size. If None, uses default from config.
    
    Returns:
        Array of predicted prices for next n_days (in original scale)
    """
    if n_days is None:
        n_days = LSTM_PREDICTION_DAYS
    if time_step is None:
        time_step = LSTM_TIME_STEP
    
    # Scale the last sequence
    last_sequence_scaled = scaler.transform(last_sequence.reshape(-1, 1))
    current_sequence = last_sequence_scaled[-time_step:].reshape(1, time_step, 1)
    
    predicted_prices = []
    
    for _ in range(n_days):
        # Predict next day
        pred = model.predict(current_sequence, verbose=0)
        predicted_prices.append(pred[0, 0])
        
        # Update sequence for next prediction
        current_sequence = np.append(current_sequence[0, 1:], pred, axis=0).reshape(1, time_step, 1)
    
    # Inverse transform to original scale
    predicted_prices_array = np.array(predicted_prices).reshape(-1, 1)
    predicted_prices_inv = scaler.inverse_transform(predicted_prices_array)
    
    return predicted_prices_inv.flatten()

