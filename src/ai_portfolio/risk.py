"""Risk analysis helpers."""
from typing import Optional


def _to_series(returns):
    try:
        import pandas as pd
        if isinstance(returns, pd.Series):
            return returns
        return pd.Series(returns)
    except ImportError:
        import numpy as _np
        return _np.asarray(returns)


def calculate_var(returns, confidence: float = 0.95) -> float:
    """Calculate historical Value at Risk (VaR) at `confidence` level."""
    try:
        import numpy as _np
    except ImportError:
        raise ImportError("numpy is required for risk calculations")

    arr = _np.asarray(returns)
    if arr.size == 0:
        return 0.0
    var = _np.percentile(arr, (1 - confidence) * 100)
    return float(var)


def calculate_cvar(returns, confidence: float = 0.95) -> float:
    """Calculate Conditional VaR (Expected Shortfall)."""
    try:
        import numpy as _np
    except ImportError:
        raise ImportError("numpy is required for risk calculations")

    arr = _np.asarray(returns)
    if arr.size == 0:
        return 0.0
    cutoff = _np.percentile(arr, (1 - confidence) * 100)
    tail = arr[arr <= cutoff]
    if tail.size == 0:
        return float(cutoff)
    return float(tail.mean())


def annualized_volatility(returns, periods_per_year: int = 252) -> float:
    """Compute annualized volatility from periodic returns."""
    try:
        import numpy as _np
    except ImportError:
        raise ImportError("numpy is required for volatility calculation")

    arr = _np.asarray(returns)
    if arr.size == 0:
        return 0.0
    return float(_np.std(arr, ddof=1) * _np.sqrt(periods_per_year))


def sharpe_ratio(returns, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Compute annualized Sharpe ratio from periodic returns."""
    try:
        import numpy as _np
    except ImportError:
        raise ImportError("numpy is required for Sharpe ratio calculation")

    arr = _np.asarray(returns)
    if arr.size == 0:
        return 0.0
    excess = arr - risk_free_rate / periods_per_year
    mean_excess = _np.mean(excess)
    vol = _np.std(arr, ddof=1)
    if vol == 0:
        return 0.0
    return float((mean_excess / vol) * _np.sqrt(periods_per_year))


def max_drawdown(returns) -> float:
    """Compute maximum drawdown from return series."""
    try:
        import numpy as _np
    except ImportError:
        raise ImportError("numpy is required for drawdown calculation")

    arr = _np.asarray(returns)
    if arr.size == 0:
        return 0.0
    cumulative = _np.cumprod(1 + arr)
    peak = _np.maximum.accumulate(cumulative)
    drawdown = (cumulative - peak) / peak
    return float(_np.min(drawdown))
