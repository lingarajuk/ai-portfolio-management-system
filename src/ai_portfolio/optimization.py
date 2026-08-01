"""Portfolio optimization helpers.

This module provides simple mean-variance and Monte Carlo portfolio allocation.
"""
from typing import Dict, Tuple, Optional
import numpy as np


def _to_numpy(returns_df):
    try:
        import pandas as pd
    except ImportError:
        return np.asarray(returns_df)
    if hasattr(returns_df, "values"):
        return returns_df.values
    return np.asarray(returns_df)


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(weights, 0.0)
    total = np.sum(weights)
    if total <= 0:
        n = len(weights)
        return np.ones(n) / n
    return weights / total


def _portfolio_stats(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float = 0.0) -> Tuple[float, float, float]:
    returns = float(np.dot(weights, mean_returns))
    variance = float(weights.T.dot(cov_matrix).dot(weights))
    volatility = float(np.sqrt(variance))
    if volatility > 0:
        sharpe = (returns - risk_free_rate) / volatility
    else:
        sharpe = 0.0
    return returns, volatility, sharpe


def min_variance_weights(returns_df, bounds: Tuple[float, float] = (0.0, 1.0)) -> Dict[str, float]:
    """Compute minimum variance portfolio weights with long-only constraints."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for min_variance_weights")

    if returns_df.empty:
        return {}

    mean_returns = returns_df.mean().values
    cov_matrix = returns_df.cov().values
    inv_cov = np.linalg.pinv(cov_matrix)
    ones = np.ones(len(mean_returns))
    weights = inv_cov.dot(ones)
    weights = weights / ones.dot(inv_cov).dot(ones)
    weights = _normalize_weights(weights)
    return dict(zip(returns_df.columns.tolist(), weights.tolist()))


def max_sharpe_weights(returns_df, risk_free_rate: float = 0.0) -> Dict[str, float]:
    """Find portfolio weights that maximize the Sharpe ratio under long-only weights."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for max_sharpe_weights")

    if returns_df.empty:
        return {}

    mean_returns = returns_df.mean().values
    cov_matrix = returns_df.cov().values
    inv_cov = np.linalg.pinv(cov_matrix)
    excess_returns = mean_returns - risk_free_rate
    raw_weights = inv_cov.dot(excess_returns)
    weights = _normalize_weights(raw_weights)
    return dict(zip(returns_df.columns.tolist(), weights.tolist()))


def monte_carlo_portfolios(returns_df, n_portfolios: int = 5000, risk_free_rate: float = 0.0) -> dict:
    """Generate random portfolios and track performance metrics."""
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for monte_carlo_portfolios")

    if returns_df.empty:
        return {"weights": [], "returns": [], "volatility": [], "sharpe": []}

    num_assets = len(returns_df.columns)
    mean_returns = returns_df.mean().values
    cov_matrix = returns_df.cov().values
    weights_list = []
    returns_list = []
    vol_list = []
    sharpe_list = []

    for _ in range(n_portfolios):
        random_weights = np.random.rand(num_assets)
        random_weights = _normalize_weights(random_weights)
        r, v, s = _portfolio_stats(random_weights, mean_returns, cov_matrix, risk_free_rate)
        weights_list.append(random_weights)
        returns_list.append(r)
        vol_list.append(v)
        sharpe_list.append(s)

    return {
        "weights": weights_list,
        "returns": returns_list,
        "volatility": vol_list,
        "sharpe": sharpe_list,
    }


def optimize_portfolio(returns_df, objective: str = "sharpe", risk_free_rate: float = 0.0) -> Dict[str, float]:
    """Optimize portfolio weights for a given objective.

    Supported objectives:
    - "sharpe": maximize Sharpe ratio
    - "min_variance": minimize portfolio variance
    - "equal": equal weights
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for optimize_portfolio")

    if returns_df.empty:
        return {}

    if objective == "sharpe":
        return max_sharpe_weights(returns_df, risk_free_rate=risk_free_rate)
    if objective == "min_variance":
        return min_variance_weights(returns_df)
    if objective == "equal":
        cols = returns_df.columns.tolist()
        return dict(zip(cols, np.ones(len(cols)) / len(cols)))
    raise ValueError(f"Unsupported objective: {objective}")
