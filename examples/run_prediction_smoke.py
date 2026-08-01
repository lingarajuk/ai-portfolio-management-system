"""Smoke test for prediction wrappers without pytest."""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from ai_portfolio.prediction import RandomForestPredictor, LSTMPredictor, create_sequence_dataset
import numpy as np

print('RF test...')
X = np.random.rand(100, 5)
y = X.sum(axis=1) + 0.01 * np.random.randn(100)
rf = RandomForestPredictor(n_estimators=10)
rf.train(X, y)
print('RF preds:', rf.predict(X[:3]))

print('LSTM test...')
series = np.sin(np.linspace(0, 6.28, 200))
X_seq, y_seq = create_sequence_dataset(series, window=10)
model = LSTMPredictor(units=8)
model.train(X_seq[:80], y_seq[:80], epochs=1, batch_size=8)
print('LSTM preds:', model.predict(X_seq[80:83]))
print('Smoke tests finished')
