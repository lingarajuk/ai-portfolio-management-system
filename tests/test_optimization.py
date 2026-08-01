def test_optimize_portfolio_sharpe():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import pandas as pd
    from ai_portfolio.optimization import optimize_portfolio

    returns = pd.DataFrame({
        "A": [0.01, 0.02, -0.01, 0.03],
        "B": [0.005, 0.015, 0.0, 0.025],
    })
    weights = optimize_portfolio(returns, objective="sharpe")
    assert set(weights.keys()) == {"A", "B"}
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert all(w >= 0 for w in weights.values())


def test_optimize_portfolio_min_variance():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import pandas as pd
    from ai_portfolio.optimization import optimize_portfolio

    returns = pd.DataFrame({
        "A": [0.01, 0.02, -0.01, 0.03],
        "B": [0.8, -0.5, 0.4, -0.2],
    })
    weights = optimize_portfolio(returns, objective="min_variance")
    assert set(weights.keys()) == {"A", "B"}
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_monte_carlo_portfolios():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import pandas as pd
    from ai_portfolio.optimization import monte_carlo_portfolios

    returns = pd.DataFrame({
        "A": [0.01, 0.02, -0.01, 0.03],
        "B": [0.005, 0.015, 0.0, 0.025],
    })
    mc = monte_carlo_portfolios(returns, n_portfolios=100)
    assert set(mc.keys()) == {"weights", "returns", "volatility", "sharpe"}
    assert len(mc["weights"]) == 100
    assert len(mc["returns"]) == 100
    assert len(mc["volatility"]) == 100
    assert len(mc["sharpe"]) == 100
