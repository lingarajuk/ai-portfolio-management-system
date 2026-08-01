"""AI Portfolio Management core package."""
__version__ = "0.1.0"

from .market_data import fetch_history
from .prediction import AIPredictionEngine
from .optimization import optimize_portfolio
from .risk import calculate_var, calculate_cvar, annualized_volatility, sharpe_ratio, max_drawdown

__all__ = [
    "__version__",
    "fetch_history",
    "AIPredictionEngine",
    "optimize_portfolio",
    "calculate_var",
    "calculate_cvar",
    "annualized_volatility",
    "sharpe_ratio",
    "max_drawdown",
]
