"""portfoliolab: portfolio construction and risk analytics in plain Python.

Modules
-------
returns      prices to returns, annualisation, covariance and shrinkage
optimize     min variance, max Sharpe, target return/vol, efficient frontier
risk_parity  equal risk contribution, inverse volatility, risk reports
kelly        discrete and continuous Kelly sizing, growth curves
metrics      CAGR, Sharpe, Sortino, drawdowns, Calmar, VaR and CVaR
montecarlo   GBM and block-bootstrap wealth paths, percentile fans
plotting     dark chart theme and the README charts (imported on demand)
"""

from . import kelly, metrics, montecarlo, optimize, returns, risk_parity
from .kelly import continuous_kelly, fractional_kelly, growth_curve, kelly_fraction
from .metrics import max_drawdown, sharpe_ratio, sortino_ratio, summary_table
from .optimize import efficient_frontier, max_sharpe, min_variance, random_portfolios
from .returns import load_prices, shrunk_covariance, simple_returns
from .risk_parity import equal_risk_contribution, inverse_volatility, risk_contributions

__version__ = "0.1.0"

__all__ = [
    "kelly",
    "metrics",
    "montecarlo",
    "optimize",
    "returns",
    "risk_parity",
    "continuous_kelly",
    "fractional_kelly",
    "growth_curve",
    "kelly_fraction",
    "max_drawdown",
    "sharpe_ratio",
    "sortino_ratio",
    "summary_table",
    "efficient_frontier",
    "max_sharpe",
    "min_variance",
    "random_portfolios",
    "load_prices",
    "shrunk_covariance",
    "simple_returns",
    "equal_risk_contribution",
    "inverse_volatility",
    "risk_contributions",
    "__version__",
]
