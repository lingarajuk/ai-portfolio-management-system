"""Market data collection helpers.

Features:
- fetch_history: download and optionally cache historical OHLC data
- fetch_multiple: fetch multiple tickers and return a dict of DataFrames
- compute_returns: compute returns from price series

The implementation favors small, testable functions and uses `yfinance`.
"""
from typing import Optional, Iterable, Dict
import os
from pathlib import Path


def _ensure_deps():
    try:
        import yfinance as yf  # noqa: F401
        import pandas as pd  # noqa: F401
    except Exception as e:
        raise ImportError("yfinance and pandas are required to fetch market data") from e


def _cache_path(symbol: str, start: Optional[str], end: Optional[str], interval: str, cache_dir: str) -> Path:
    safe_symbol = symbol.replace("/", "_")
    parts = [safe_symbol, start or "", end or "", interval]
    name = "__".join([p for p in parts if p]) + ".csv"
    return Path(cache_dir) / name


def fetch_history(symbol: str,
                  period: Optional[str] = None,
                  start: Optional[str] = None,
                  end: Optional[str] = None,
                  interval: str = "1d",
                  cache: bool = True,
                  cache_dir: str = "data",
                  force_refresh: bool = False):
    """Fetch historical OHLCV data for `symbol`.

    Args:
        symbol: ticker symbol (e.g. 'AAPL')
        period: yfinance shorthand (e.g. '1y', mutually exclusive with start/end)
        start, end: date strings 'YYYY-MM-DD' for range queries
        interval: data interval ('1d', '1h', etc.)
        cache: whether to cache results to `cache_dir`
        cache_dir: directory to store cached CSVs
        force_refresh: ignore cache and re-download

    Returns:
        pandas.DataFrame with OHLCV data and datetime index.
    """
    _ensure_deps()
    import yfinance as yf
    import pandas as pd

    if cache:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cpath = _cache_path(symbol, start, end, interval, cache_dir)
        if cpath.exists() and not force_refresh:
            try:
                df = pd.read_csv(cpath, index_col=0, parse_dates=True)
                for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                return df
            except Exception:
                # fallthrough to re-download
                pass

    # use yfinance download API
    kwargs = dict(interval=interval, progress=False, threads=False)
    if period and (start or end):
        # prefer explicit start/end if provided
        period = None
    if period:
        df = yf.download(symbol, period=period, **kwargs)
    else:
        df = yf.download(symbol, start=start, end=end, **kwargs)

    # Normalize index and ensure numeric values
    if not df.empty:
        df.index = pd.to_datetime(df.index)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if cache and not df.empty:
        try:
            df.to_csv(cpath)
        except Exception:
            pass

    return df


def fetch_multiple(symbols: Iterable[str], **kwargs) -> Dict[str, object]:
    """Fetch historical data for multiple symbols.

    Returns a dict mapping symbol -> DataFrame.
    """
    results = {}
    for s in symbols:
        try:
            results[s] = fetch_history(s, **kwargs)
        except Exception as e:
            results[s] = e
    return results


def compute_returns(df, price_col: str = "Close", method: str = "pct_change"):
    """Compute returns from a price DataFrame or Series.

    Returns a pandas Series or DataFrame of returns aligned with input index.
    """
    try:
        import pandas as pd
    except Exception as e:
        raise ImportError("pandas is required to compute returns") from e

    if isinstance(df, pd.Series):
        price = pd.to_numeric(df, errors="coerce")
    elif isinstance(df, pd.DataFrame):
        if price_col is not None and price_col in df.columns:
            price = pd.to_numeric(df[price_col], errors="coerce")
        else:
            price = df.apply(pd.to_numeric, errors="coerce")
    else:
        raise ValueError("df must be a pandas Series or DataFrame")

    if method == "pct_change":
        return price.pct_change().dropna()
    elif method == "log":
        import numpy as _np

        return _np.log(price / price.shift(1)).dropna()
    else:
        raise ValueError("unsupported method")

