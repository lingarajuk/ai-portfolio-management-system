def test_dashboard_helpers():
    import os
    import sys
    import pandas as pd

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    from ai_portfolio.dashboard_streamlit import parse_symbols, build_portfolio_returns, allocation_series

    assert parse_symbols("AAPL, msft, GOOGL") == ["AAPL", "MSFT", "GOOGL"]

    df = pd.DataFrame({"A": [0.01, 0.02], "B": [0.0, 0.01]})
    weights = {"A": 0.6, "B": 0.4}
    portfolio_returns = build_portfolio_returns(df, weights)
    allocation = allocation_series(weights)

    assert len(portfolio_returns) == 2
    assert abs(portfolio_returns.iloc[0] - 0.006) < 1e-8
    assert allocation.iloc[0] == 0.6
    assert allocation.index.tolist() == ["A", "B"]
