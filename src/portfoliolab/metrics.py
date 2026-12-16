"""Performance and risk metrics for a series of periodic simple returns.

Unit convention, used by every ratio here: take one periodic series, compute
the per-period numerator and denominator from that same series, then scale
the numerator by ``periods_per_year`` and the denominator by
``sqrt(periods_per_year)``. Annual rates passed in (``risk_free``,
``target``) are converted to per-period rates by compounding:
``(1 + annual) ** (1 / periods_per_year) - 1``.

VaR and CVaR are reported as positive numbers meaning "loss as a fraction of
wealth over one period".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .returns import TRADING_DAYS

__all__ = [
    "Drawdown",
    "per_period_rate",
    "wealth_index",
    "cagr",
    "annual_volatility",
    "sharpe_ratio",
    "downside_deviation",
    "sortino_ratio",
    "drawdown_series",
    "max_drawdown",
    "calmar_ratio",
    "var_historical",
    "cvar_historical",
    "var_parametric",
    "cvar_parametric",
    "summary",
    "summary_table",
]


def _clean(returns) -> pd.Series:
    if isinstance(returns, pd.Series):
        return returns.dropna().astype(float)
    return pd.Series(np.asarray(returns, float)).dropna()


def per_period_rate(annual_rate: float, periods_per_year: int = TRADING_DAYS) -> float:
    """Compounded per-period equivalent of an annual rate."""
    return (1.0 + annual_rate) ** (1.0 / periods_per_year) - 1.0


def wealth_index(returns, start: float = 1.0) -> pd.Series:
    """Cumulative wealth ``start * prod(1 + r)``."""
    return start * (1.0 + _clean(returns)).cumprod()


def cagr(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate, ``prod(1 + r) ** (ppy / n) - 1``."""
    r = _clean(returns)
    if len(r) == 0:
        return np.nan
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth <= 0:
        return -1.0
    return growth ** (periods_per_year / len(r)) - 1.0


def annual_volatility(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """``std(r, ddof=1) * sqrt(ppy)``."""
    return float(_clean(returns).std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio.

    ``excess_t = r_t - rf_period``;
    ``Sharpe = mean(excess) * ppy / (std(excess) * sqrt(ppy))``.
    """
    ex = _clean(returns) - per_period_rate(risk_free, periods_per_year)
    sd = ex.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return np.nan
    return float(ex.mean() * periods_per_year / (sd * np.sqrt(periods_per_year)))


def downside_deviation(returns, target: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised downside deviation below an annual ``target`` rate.

    ``DD = sqrt(mean(min(r_t - t_period, 0)^2)) * sqrt(ppy)``. The mean runs
    over all periods (not only the losing ones), which is the usual
    lower-partial-moment definition.
    """
    r = _clean(returns)
    shortfall = np.minimum(r.to_numpy() - per_period_rate(target, periods_per_year), 0.0)
    return float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(periods_per_year))


def sortino_ratio(returns, target: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sortino ratio against an annual minimum acceptable return.

    ``Sortino = mean(r - t_period) * ppy / DD`` where ``DD`` is
    :func:`downside_deviation` from the same series and the same target. Both
    pieces are annual, so the ratio is unit consistent. Returns ``inf`` when
    there is no shortfall and the excess return is positive, ``nan`` when there
    is neither shortfall nor positive excess.
    """
    r = _clean(returns)
    num = float((r - per_period_rate(target, periods_per_year)).mean() * periods_per_year)
    dd = downside_deviation(r, target, periods_per_year)
    if dd == 0:
        return np.inf if num > 0 else np.nan
    return num / dd


def drawdown_series(returns) -> pd.Series:
    """Drawdown from the running peak at each date: ``W_t / max_{s<=t} W_s - 1``.

    The starting wealth of 1 counts as a peak, so a loss on day one shows up.
    """
    w = wealth_index(returns)
    peak = np.maximum(w.cummax(), 1.0)
    return w / peak - 1.0


@dataclass(frozen=True)
class Drawdown:
    """Largest peak-to-trough fall. ``depth`` is negative (e.g. -0.32)."""

    depth: float
    peak: object
    trough: object
    recovery: object | None
    duration: int | None  # periods from peak to recovery, None if not recovered


def max_drawdown(returns) -> Drawdown:
    """Maximum drawdown with peak, trough and recovery labels.

    Labels come from the series index (dates for a dated series). The peak is
    the last running high before the trough; recovery is the first later date
    where wealth gets back to that high. A peak equal to the starting wealth
    (before the first return) is labelled ``"start"``.
    """
    r = _clean(returns)
    w = wealth_index(r)
    dd = drawdown_series(r)
    if len(dd) == 0 or dd.min() >= 0:
        idx0 = r.index[0] if len(r) else None
        return Drawdown(0.0, idx0, idx0, idx0, 0)
    t_pos = int(np.argmin(dd.to_numpy()))
    trough = dd.index[t_pos]
    wv = w.to_numpy()
    running = np.maximum.accumulate(np.concatenate([[1.0], wv]))  # include start
    peak_value = running[t_pos + 1]
    hits = np.flatnonzero(np.isclose(np.concatenate([[1.0], wv[: t_pos + 1]]), peak_value))
    peak_pos = int(hits[-1]) - 1  # -1 means the starting point
    peak = "start" if peak_pos < 0 else w.index[peak_pos]
    after = np.flatnonzero(wv[t_pos + 1 :] >= peak_value - 1e-12)
    if len(after):
        rec_pos = t_pos + 1 + int(after[0])
        recovery, duration = w.index[rec_pos], rec_pos - peak_pos
    else:
        recovery, duration = None, None
    return Drawdown(float(dd.iloc[t_pos]), peak, trough, recovery, duration)


def calmar_ratio(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """``CAGR / |max drawdown|``."""
    mdd = max_drawdown(returns).depth
    if mdd == 0:
        return np.inf
    return cagr(returns, periods_per_year) / abs(mdd)


def _tail_count(n: int, level: float) -> int:
    if not 0.5 <= level < 1.0:
        raise ValueError("level should be a confidence level such as 0.95 or 0.99")
    return max(1, int(np.ceil(round(n * (1.0 - level), 10))))


def var_historical(returns, level: float = 0.95) -> float:
    """Historical VaR: the ``k``-th worst loss with ``k = ceil(n (1 - level))``.

    With 100 observations at 95% that is the 5th worst return, sign flipped.
    """
    r = np.sort(_clean(returns).to_numpy())
    k = _tail_count(len(r), level)
    return float(-r[k - 1])


def cvar_historical(returns, level: float = 0.95) -> float:
    """Historical CVaR (expected shortfall): mean of the ``k`` worst returns,
    sign flipped, with the same ``k`` as :func:`var_historical`."""
    r = np.sort(_clean(returns).to_numpy())
    k = _tail_count(len(r), level)
    return float(-r[:k].mean())


def var_parametric(returns, level: float = 0.95) -> float:
    """Gaussian VaR: ``z * sigma - mu`` with ``z = Phi^{-1}(level)``."""
    r = _clean(returns)
    z = norm.ppf(level)
    return float(z * r.std(ddof=1) - r.mean())


def cvar_parametric(returns, level: float = 0.95) -> float:
    """Gaussian CVaR: ``sigma * phi(z) / (1 - level) - mu``."""
    r = _clean(returns)
    z = norm.ppf(level)
    return float(r.std(ddof=1) * norm.pdf(z) / (1.0 - level) - r.mean())


def summary(
    returns,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    level: float = 0.95,
) -> pd.Series:
    """Headline metrics for one return series."""
    r = _clean(returns)
    mdd = max_drawdown(r)
    return pd.Series(
        {
            "CAGR": cagr(r, periods_per_year),
            "Volatility": annual_volatility(r, periods_per_year),
            "Sharpe": sharpe_ratio(r, risk_free, periods_per_year),
            "Sortino": sortino_ratio(r, risk_free, periods_per_year),
            "Max drawdown": mdd.depth,
            "Calmar": calmar_ratio(r, periods_per_year),
            f"VaR {level:.0%} (1p)": var_historical(r, level),
            f"CVaR {level:.0%} (1p)": cvar_historical(r, level),
        }
    )


def summary_table(
    returns: pd.DataFrame | dict,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    level: float = 0.95,
) -> pd.DataFrame:
    """:func:`summary` for each column (or dict entry); one column per series.

    The Sortino ratio uses the risk-free rate as its target, so Sharpe and
    Sortino share a numerator.
    """
    items = returns.items() if isinstance(returns, (pd.DataFrame, dict)) else returns
    return pd.DataFrame(
        {name: summary(r, risk_free, periods_per_year, level) for name, r in items}
    )
