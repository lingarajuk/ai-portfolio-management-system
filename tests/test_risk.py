def test_risk_metrics():
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    from ai_portfolio.risk import calculate_var, calculate_cvar, annualized_volatility, sharpe_ratio, max_drawdown

    returns = [0.01, -0.02, 0.03, -0.01, 0.02]
    var = calculate_var(returns, confidence=0.95)
    cvar = calculate_cvar(returns, confidence=0.95)
    vol = annualized_volatility(returns, periods_per_year=252)
    sr = sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    mdd = max_drawdown(returns)

    assert isinstance(var, float)
    assert isinstance(cvar, float)
    assert isinstance(vol, float)
    assert isinstance(sr, float)
    assert isinstance(mdd, float)
    assert mdd <= 0
