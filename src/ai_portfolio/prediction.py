"""AI prediction engine with simple model wrappers.

Provides:
- `AIPredictionEngine` base class
- `RandomForestPredictor` using scikit-learn
- `LSTMPredictor` using TensorFlow/Keras for sequence prediction
- `create_sequence_dataset` helper

These are minimal, well-documented wrappers intended for prototyping.
"""
from typing import Any, Optional, Tuple


class AIPredictionEngine:
    """Base interface for prediction engines."""

    def train(self, X, y, **kwargs):
        raise NotImplementedError()

    def predict(self, X):
        raise NotImplementedError()

    def save(self, path: str):
        raise NotImplementedError()

    def load(self, path: str):
        raise NotImplementedError()


class RandomForestPredictor(AIPredictionEngine):
    """Wrapper around scikit-learn RandomForest for regression/classification tasks."""

    def __init__(self, **rf_kwargs):
        self.model = None
        self.rf_kwargs = rf_kwargs

    def train(self, X, y, **kwargs):
        try:
            from sklearn.ensemble import RandomForestRegressor
        except Exception as e:
            raise ImportError("scikit-learn is required for RandomForestPredictor") from e
        self.model = RandomForestRegressor(**self.rf_kwargs)
        self.model.fit(X, y)
        return self.model

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model not trained")
        return self.model.predict(X)

    def save(self, path: str):
        import joblib
        joblib.dump(self.model, path)

    def load(self, path: str):
        import joblib
        self.model = joblib.load(path)
        return self.model


class LSTMPredictor(AIPredictionEngine):
    """Simple LSTM-based regressor using Keras.

    Note: This implementation keeps the model small for quick prototyping.
    """

    def __init__(self, input_shape: Optional[Tuple[int, int]] = None, units: int = 32):
        self.model = None
        self.input_shape = input_shape
        self.units = units

    def _build(self, input_shape):
        try:
            from tensorflow import keras
        except Exception as e:
            raise ImportError("TensorFlow is required for LSTMPredictor") from e
        model = keras.models.Sequential()
        model.add(keras.layers.LSTM(self.units, input_shape=input_shape))
        model.add(keras.layers.Dense(1))
        model.compile(optimizer="adam", loss="mse")
        return model

    def train(self, X, y, epochs: int = 5, batch_size: int = 16, **kwargs):
        import numpy as _np
        if X is None or y is None:
            raise ValueError("X and y must be provided")
        if self.input_shape is None:
            # expect X shape (n_samples, timesteps, features)
            self.input_shape = (X.shape[1], X.shape[2])
        if self.model is None:
            self.model = self._build(self.input_shape)
        self.model.fit(X, y, epochs=epochs, batch_size=batch_size, **kwargs)
        return self.model

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model not trained")
        return self.model.predict(X).flatten()

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str):
        try:
            from tensorflow import keras
        except Exception as e:
            raise ImportError("TensorFlow is required to load LSTM models") from e
        self.model = keras.models.load_model(path)
        return self.model


def create_sequence_dataset(series, window: int = 10):
    """Create (X, y) windows from a 1D array-like `series`.

    Returns X shaped (n_samples, window, 1) and y shaped (n_samples,).
    """
    try:
        import numpy as _np
    except Exception as e:
        raise ImportError("numpy is required to create datasets") from e
    arr = _np.asarray(series)
    if arr.ndim != 1:
        raise ValueError("series must be 1D")
    X, y = [], []
    for i in range(len(arr) - window):
        X.append(arr[i : i + window])
        y.append(arr[i + window])
    X = _np.array(X)
    y = _np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y
