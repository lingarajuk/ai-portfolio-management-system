def test_fetch_history():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    from ai_portfolio import market_data

    df = market_data.fetch_history("AAPL", period="1mo")
    # expect a non-empty DataFrame with Close column
    assert hasattr(df, "shape")
    assert df.shape[0] > 0
    assert "Close" in df.columns


def test_compute_returns_multiasset():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import pandas as pd
    from ai_portfolio.market_data import compute_returns

    prices = pd.DataFrame({
        "A": [100, 101, 102],
        "B": [50, 49, 51],
    })
    returns = compute_returns(prices)
    assert list(returns.columns) == ["A", "B"]
    assert len(returns) == 2


def test_compute_returns_from_string_data():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import pandas as pd
    from ai_portfolio.market_data import compute_returns

    prices = pd.DataFrame({
        "A": ["100", "101", "102"],
        "B": ["50", "49", "51"],
    })
    returns = compute_returns(prices)
    assert list(returns.columns) == ["A", "B"]
    assert returns.dtypes.tolist() == [float, float]
    assert len(returns) == 2
