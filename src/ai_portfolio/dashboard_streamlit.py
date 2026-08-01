"""Streamlit dashboard for AI Portfolio Management System."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai_portfolio.market_data import fetch_multiple, compute_returns
from ai_portfolio.optimization import optimize_portfolio, monte_carlo_portfolios
from ai_portfolio.risk import (
    calculate_var,
    calculate_cvar,
    annualized_volatility,
    sharpe_ratio,
    max_drawdown,
)

st.set_page_config(page_title="AI Portfolio Dashboard", layout="wide")

APP_DESCRIPTION = """
Interactive dashboard for portfolio analytics, optimization, and risk review.
Use the sidebar to choose tickers, historical data, optimization goals,
and forecast horizon.
"""


def parse_symbols(symbol_input: str):
    return [s.strip().upper() for s in symbol_input.split(",") if s.strip()]


def load_market_data(symbols, period, interval, cache, force_refresh):
    results = fetch_multiple(symbols, period=period, interval=interval, cache=cache, force_refresh=force_refresh)
    data = {}
    errors = {}
    for symbol, result in results.items():
        if isinstance(result, Exception):
            errors[symbol] = str(result)
            continue
        if result is None or getattr(result, "empty", False):
            errors[symbol] = f"No market data found for {symbol}."
            continue
        data[symbol] = result
    return data, errors


def forecast_prices(close_series, horizon=5, window=10):
    series = close_series.dropna()
    if len(series) < window + 10:
        raise ValueError("At least 20 closing prices are required for forecasting.")
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        return [float(series.iloc[-1])] * horizon

    X = []
    y = []
    for i in range(window, len(series)):
        X.append(series.iloc[i - window : i].values)
        y.append(series.iloc[i])
    X = np.asarray(X)
    y = np.asarray(y)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    predictions = []
    window_values = series.iloc[-window:].values.reshape(1, -1)
    for _ in range(horizon):
        next_value = float(model.predict(window_values)[0])
        predictions.append(next_value)
        window_values = np.roll(window_values, -1)
        window_values[0, -1] = next_value
    return predictions


def build_portfolio_returns(returns_df, weights):
    if returns_df.empty or not weights:
        return pd.Series(dtype=float)
    weights_series = pd.Series(weights).reindex(returns_df.columns).fillna(0.0)
    return returns_df.dot(weights_series)


def allocation_series(weights):
    if not weights:
        return pd.Series(dtype=float)
    return pd.Series(weights).sort_values(ascending=False)


def render_allocation_chart(weights):
    allocation = allocation_series(weights)
    if allocation.empty:
        st.warning("Allocation chart unavailable.")
        return
    st.write("### Portfolio allocation")
    st.bar_chart(allocation)
    st.table(allocation.to_frame("Weight"))


def render_allocation_pie(weights):
    allocation = allocation_series(weights)
    if allocation.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        allocation,
        labels=allocation.index,
        autopct="%.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.axis("equal")
    ax.set_title("Allocation pie chart")
    st.pyplot(fig)


def render_weight_summary(weights, top_n: int = 5):
    allocation = allocation_series(weights)
    if allocation.empty:
        return
    st.write("### Top portfolio weights")
    top = allocation.head(top_n)
    cols = st.columns(len(top))
    for col, (asset, weight) in zip(cols, top.items()):
        col.metric(asset, f"{weight:.2%}")


def render_performance_summary(portfolio_returns):
    metrics = summarize_risk(portfolio_returns)
    if not metrics:
        return
    st.write("### Risk vs return summary")
    cols = st.columns(3)
    cols[0].metric("Annualized Volatility", f"{metrics['Annualized Volatility']:.2%}")
    cols[1].metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.2f}")
    cols[2].metric("Max Drawdown", f"{metrics['Max Drawdown']:.2%}")


def plot_correlation_heatmap(returns_df):
    corr = returns_df.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(corr, cmap="coolwarm")
    fig.colorbar(cax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="left")
    ax.set_yticklabels(corr.columns)
    ax.set_title("Return correlation heatmap")
    st.pyplot(fig)


def render_monte_carlo_frontier(returns_df, n_portfolios=2000, risk_free_rate=0.0):
    mc = monte_carlo_portfolios(returns_df, n_portfolios=n_portfolios, risk_free_rate=risk_free_rate)
    if not mc["returns"]:
        st.warning("Monte Carlo frontier unavailable.")
        return

    frontier_df = pd.DataFrame({
        "Return": mc["returns"],
        "Volatility": mc["volatility"],
        "Sharpe": mc["sharpe"],
    })
    best_sharpe_idx = int(pd.Series(mc["sharpe"]).idxmax())
    best_return_idx = int(pd.Series(mc["returns"]).idxmax())
    min_vol_idx = int(pd.Series(mc["volatility"]).idxmin())

    best_sharpe_ret = frontier_df.loc[best_sharpe_idx, "Return"]
    best_sharpe_vol = frontier_df.loc[best_sharpe_idx, "Volatility"]
    best_sharpe = frontier_df.loc[best_sharpe_idx, "Sharpe"]

    best_return = frontier_df.loc[best_return_idx, "Return"]
    best_return_vol = frontier_df.loc[best_return_idx, "Volatility"]

    min_vol_return = frontier_df.loc[min_vol_idx, "Return"]
    min_vol = frontier_df.loc[min_vol_idx, "Volatility"]

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(frontier_df["Volatility"], frontier_df["Return"], c=frontier_df["Sharpe"], cmap="viridis", alpha=0.6)
    ax.scatter(best_sharpe_vol, best_sharpe_ret, color="red", marker="*", s=200, label="Best Sharpe")
    ax.scatter(best_return_vol, best_return, color="blue", marker="^", s=120, label="Best Return")
    ax.scatter(min_vol, min_vol_return, color="green", marker="o", s=120, label="Min Volatility")
    ax.set_xlabel("Volatility")
    ax.set_ylabel("Expected return")
    ax.set_title("Monte Carlo Efficient Frontier")
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="Sharpe ratio")
    st.pyplot(fig)
    st.caption("The scatter plot shows simulated portfolios. Red star = highest Sharpe, blue triangle = highest return, green circle = lowest volatility.")

    st.write("### Monte Carlo portfolio insights")
    cols = st.columns(3)
    cols[0].metric("Best Sharpe", f"{best_sharpe:.2f}")
    cols[0].metric("Return", f"{best_sharpe_ret:.2%}")
    cols[0].metric("Volatility", f"{best_sharpe_vol:.2%}")

    cols[1].metric("Best Return", f"{best_return:.2%}")
    cols[1].metric("Volatility", f"{best_return_vol:.2%}")
    cols[1].metric("Sharpe", f"{frontier_df.loc[best_return_idx, 'Sharpe']:.2f}")

    cols[2].metric("Min Volatility", f"{min_vol:.2%}")
    cols[2].metric("Return", f"{min_vol_return:.2%}")
    cols[2].metric("Sharpe", f"{frontier_df.loc[min_vol_idx, 'Sharpe']:.2f}")


def summarize_risk(returns):
    if returns.empty:
        return {}
    return {
        "VaR 95%": calculate_var(returns, confidence=0.95),
        "CVaR 95%": calculate_cvar(returns, confidence=0.95),
        "Annualized Volatility": annualized_volatility(returns),
        "Sharpe Ratio": sharpe_ratio(returns),
        "Max Drawdown": max_drawdown(returns),
    }


def render_forecast_chart(symbol, close_series, predictions):
    forecast_index = pd.date_range(start=close_series.index[-1] + pd.Timedelta(days=1), periods=len(predictions), freq="B")
    forecast_series = pd.Series(predictions, index=forecast_index)
    chart_df = pd.concat([close_series.tail(40), forecast_series])
    st.write(f"### {symbol} forecast")
    st.line_chart(chart_df)
    return forecast_series


def main():
    st.title("AI Portfolio Management — Dashboard")
    st.write(APP_DESCRIPTION)

    with st.sidebar:
        st.header("Portfolio controls")
        symbol_input = st.text_input("Ticker symbols (comma-separated)", value="AAPL, MSFT, GOOGL")
        period = st.selectbox("History period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
        interval = st.selectbox("Data interval", ["1d", "1wk", "1mo"], index=0)
        objective = st.selectbox("Optimization objective", ["sharpe", "min_variance", "equal"])
        forecast_horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=10, value=5)
        show_correlation = st.checkbox("Show correlation matrix", value=True)
        show_correlation_heatmap = st.checkbox("Show correlation heatmap", value=False)
        show_monte_carlo = st.checkbox("Show Monte Carlo frontier", value=True)
        monte_carlo_runs = st.slider("Monte Carlo runs", min_value=200, max_value=5000, value=1000, step=200)
        show_risk = st.checkbox("Show asset-level risk metrics", value=True)
        cache = st.checkbox("Cache market data locally", value=True)
        force_refresh = st.checkbox("Force refresh cached data", value=False)
        run_analysis = st.button("Analyze portfolio")

    if not run_analysis:
        st.info("Use the sidebar controls and click \"Analyze portfolio\" to begin.")
        return

    symbols = parse_symbols(symbol_input)
    if not symbols:
        st.error("Enter at least one ticker symbol.")
        return

    data_map, errors = load_market_data(symbols, period, interval, cache, force_refresh)
    if errors:
        st.error("One or more tickers failed to load:")
        for symbol, error in errors.items():
            st.warning(f"{symbol}: {error}")

    if not data_map:
        st.error("No valid market data was loaded.")
        return

    close_data = {}
    for symbol, df in data_map.items():
        if "Close" not in df.columns:
            continue
        close_series = df["Close"].copy()
        if not isinstance(close_series, pd.Series):
            close_series = close_series.iloc[:, 0].copy()
        close_series.name = symbol
        close_data[symbol] = close_series
    close_df = pd.DataFrame(close_data)
    if close_df.empty:
        st.error("No closing price series are available for the selected tickers.")
        return

    st.subheader("Historical close prices")
    st.line_chart(close_df)

    returns_df = compute_returns(close_df)
    if not returns_df.empty:
        with st.expander("Return statistics"):
            st.dataframe(returns_df.describe().transpose())

        if show_correlation and len(returns_df.columns) > 1:
            st.subheader("Return correlation matrix")
            st.dataframe(returns_df.corr())

        if show_correlation_heatmap and len(returns_df.columns) > 1:
            plot_correlation_heatmap(returns_df)

    st.subheader("Portfolio optimization")
    if returns_df.empty:
        st.warning("Returns are unavailable, so optimization cannot be performed.")
        weights = {}
    else:
        weights = optimize_portfolio(returns_df, objective=objective)
        if weights:
            st.write("### Optimization weights")
            st.table(pd.DataFrame.from_dict(weights, orient="index", columns=["Weight"]))
            st.write("### Allocation visuals")
            col1, col2 = st.columns(2)
            with col1:
                render_allocation_chart(weights)
            with col2:
                render_allocation_pie(weights)
            render_weight_summary(weights, top_n=min(5, len(weights)))
        else:
            st.warning("Optimization did not return weights for the selected dataset.")

    if show_risk and returns_df.empty is False:
        st.subheader("Risk metrics")
        risk_summary = {}
        for symbol, df in data_map.items():
            if "Close" not in df.columns:
                continue
            series = compute_returns(df["Close"])
            risk_summary[symbol] = summarize_risk(series)
        if risk_summary:
            st.dataframe(pd.DataFrame(risk_summary).transpose())

    if returns_df.empty:
        return

    if weights:
        portfolio_returns = build_portfolio_returns(returns_df, weights)
        st.subheader("Optimized portfolio performance")
        if not portfolio_returns.empty:
            st.line_chart(portfolio_returns.cumsum())
            render_performance_summary(portfolio_returns)
            perf_risk = summarize_risk(portfolio_returns)
            st.write("### Portfolio risk summary")
            st.table(pd.DataFrame(perf_risk, index=["Value"]).transpose())
            st.bar_chart(pd.Series(perf_risk))

    if show_monte_carlo and len(returns_df.columns) > 1:
        render_monte_carlo_frontier(returns_df, n_portfolios=monte_carlo_runs)

    st.subheader("Forecasting")
    forecast_errors = []
    for symbol, df in data_map.items():
        if "Close" not in df.columns or len(df["Close"].dropna()) < 30:
            forecast_errors.append(f"{symbol}: insufficient data for forecast")
            continue
        try:
            predictions = forecast_prices(df["Close"], horizon=forecast_horizon)
            render_forecast_chart(symbol, df["Close"], predictions)
        except Exception as exc:
            forecast_errors.append(f"{symbol}: {exc}")

    if forecast_errors:
        with st.expander("Forecast warnings"):
            for error in forecast_errors:
                st.warning(error)


if __name__ == "__main__":
    main()
