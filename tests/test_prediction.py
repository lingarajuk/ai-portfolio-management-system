def test_random_forest_predictor():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    from ai_portfolio.prediction import RandomForestPredictor
    import numpy as np

    X = np.random.rand(100, 5)
    y = X.sum(axis=1) + 0.1 * np.random.randn(100)
    rf = RandomForestPredictor(n_estimators=10)
    rf.train(X, y)
    preds = rf.predict(X[:5])
    assert len(preds) == 5


def test_lstm_predictor_small():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    from ai_portfolio.prediction import LSTMPredictor, create_sequence_dataset
    import numpy as np

    series = np.sin(np.linspace(0, 6.28, 200))
    X, y = create_sequence_dataset(series, window=10)
    model = LSTMPredictor(units=8)
    # train briefly for a quick smoke test
    model.train(X[:100], y[:100], epochs=1, batch_size=8)
    preds = model.predict(X[100:105])
    assert len(preds) == 5
