import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import pandas as pd
from ai_portfolio.market_data import fetch_history, compute_returns
from ai_portfolio.optimization import optimize_portfolio


def main():
    symbols = ["AAPL", "MSFT"]
    print("Fetching market data...")
    price_data = {sym: fetch_history(sym, period="1mo") for sym in symbols}

    close_series = {}
    for sym, df in price_data.items():
        if df is None or getattr(df, "empty", False):
            print(f"Warning: no data for {sym}")
            continue
        if "Close" not in df.columns:
            print(f"Warning: Close column missing for {sym}")
            continue
        series = df["Close"].copy()
        series.name = sym
        close_series[sym] = series

    if not close_series:
        print("No valid close price data available.")
        return

    close_df = pd.DataFrame(close_series)
    returns_df = compute_returns(close_df)

    print("Historical returns:")
    print(returns_df.tail())

    print("Optimizing portfolio for maximum Sharpe ratio...")
    weights = optimize_portfolio(returns_df, objective="sharpe")
    print(weights)

    portfolio_returns = returns_df.dot(pd.Series(weights))
    print("Portfolio risk metrics:")
    from ai_portfolio.risk import calculate_var, calculate_cvar, annualized_volatility, sharpe_ratio, max_drawdown
    print("VaR 95%:", calculate_var(portfolio_returns, confidence=0.95))
    print("CVaR 95%:", calculate_cvar(portfolio_returns, confidence=0.95))
    print("Annualized volatility:", annualized_volatility(portfolio_returns))
    print("Sharpe ratio:", sharpe_ratio(portfolio_returns))
    print("Max drawdown:", max_drawdown(portfolio_returns))


if __name__ == "__main__":
    main()
