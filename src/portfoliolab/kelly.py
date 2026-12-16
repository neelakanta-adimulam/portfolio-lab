"""Kelly sizing for single bets and for portfolios.

Discrete bet
------------
Stake a fraction ``f`` of wealth on a bet that wins with probability ``p``.
A win adds ``W`` per unit staked, a loss takes away ``L`` per unit staked.
Expected log growth per bet is

    g(f) = p * ln(1 + f W) + (1 - p) * ln(1 - f L)

Setting ``g'(f) = 0`` gives

    f* = p / L - (1 - p) / W

The textbook form ``f* = p - (1 - p) / b`` with odds ``b = W / L`` is the same
answer multiplied by ``L``. It is the fraction of wealth you can *lose* on the
bet, not the position size, and the two only agree when ``L = 1`` (you lose
the whole stake). Mixing them up over-sizes positions whose stop loss is
smaller than the stake. :func:`kelly_fraction` returns the position size and
:func:`kelly_risk_fraction` returns the textbook quantity.

Continuous, many assets
-----------------------
With excess drift ``mu - r`` and covariance ``Sigma`` (annualised, log-normal
assets, continuous rebalancing) the growth-optimal fractions are
``f* = Sigma^{-1} (mu - r)`` and the growth rate is
``g(f) = r + f'(mu - r) - f' Sigma f / 2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "KellyEstimate",
    "kelly_fraction",
    "kelly_risk_fraction",
    "fractional_kelly",
    "kelly_from_trades",
    "growth_rate",
    "growth_curve",
    "continuous_kelly",
    "continuous_growth_rate",
]


def _check(p: float, win: float, loss: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be a probability in [0, 1]")
    if win <= 0 or loss <= 0:
        raise ValueError("win and loss must be positive sizes (e.g. 0.06 and 0.03)")


def kelly_fraction(p: float, win: float, loss: float = 1.0) -> float:
    """Growth-optimal fraction of wealth to put into the bet.

    ``win`` and ``loss`` are positive fractions of the stake, e.g. a trade with
    a 6% target and a 3% stop has ``win=0.06, loss=0.03``. The result can be
    negative (the bet has negative edge) or above 1 (leverage); clip it to
    your own limits.
    """
    _check(p, win, loss)
    return p / loss - (1.0 - p) / win


def kelly_risk_fraction(p: float, win: float, loss: float = 1.0) -> float:
    """Textbook ``p - (1 - p) / b`` with ``b = win / loss``.

    This is the fraction of wealth put *at risk* (``f* x L``), which is what
    the formula means when a loss wipes out the stake.
    """
    _check(p, win, loss)
    b = win / loss
    return p - (1.0 - p) / b


def fractional_kelly(f_star: float | np.ndarray, fraction: float = 0.5):
    """Scale a Kelly answer down, e.g. half Kelly. Keeps most of the growth
    with much less variance and less damage from a mis-estimated edge."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    return f_star * fraction


@dataclass(frozen=True)
class KellyEstimate:
    """Kelly inputs and outputs estimated from a list of trade returns."""

    p: float
    avg_win: float
    avg_loss: float
    odds: float
    f_star: float
    risk_fraction: float
    n_trades: int


def kelly_from_trades(trade_returns) -> KellyEstimate:
    """Estimate ``p``, ``W`` (average win) and ``L`` (average absolute loss)
    from per-trade returns, then compute both Kelly quantities.

    Trades with a return of exactly zero are ignored. Averaging wins and losses
    is a simplification: it treats every trade as a two-outcome bet.
    """
    r = np.asarray(trade_returns, float)
    r = r[~np.isnan(r) & (r != 0)]
    wins, losses = r[r > 0], -r[r < 0]
    if len(wins) == 0 or len(losses) == 0:
        raise ValueError("need at least one winning and one losing trade")
    p = len(wins) / len(r)
    w, l_ = float(wins.mean()), float(losses.mean())
    return KellyEstimate(
        p=p,
        avg_win=w,
        avg_loss=l_,
        odds=w / l_,
        f_star=kelly_fraction(p, w, l_),
        risk_fraction=kelly_risk_fraction(p, w, l_),
        n_trades=len(r),
    )


def growth_rate(f, p: float, win: float, loss: float = 1.0):
    """Expected log growth per bet, ``p ln(1 + fW) + (1 - p) ln(1 - fL)``.

    Vectorised over ``f``. Returns ``-inf`` where a loss would wipe out
    wealth (``f >= 1 / L``).
    """
    _check(p, win, loss)
    f = np.asarray(f, float)
    up = 1.0 + f * win
    down = 1.0 - f * loss
    with np.errstate(divide="ignore", invalid="ignore"):
        g = p * np.log(up) + (1.0 - p) * np.log(down)
    g = np.where((up > 0) & (down > 0), g, -np.inf)
    return g if g.ndim else float(g)


def growth_curve(
    p: float, win: float, loss: float = 1.0, fractions=None, n: int = 201
) -> pd.DataFrame:
    """Growth rate against bet fraction, for charts.

    By default ``f`` runs from 0 to the point where growth turns negative
    again (about ``2 f*``), capped just below the ruin point ``1 / L``.
    """
    if fractions is None:
        f_star = kelly_fraction(p, win, loss)
        upper = min(max(2.2 * f_star, 0.05), 0.999 / loss)
        fractions = np.linspace(0.0, upper, n)
    f = np.asarray(fractions, float)
    return pd.DataFrame({"fraction": f, "growth": growth_rate(f, p, win, loss)})


def continuous_kelly(mu, cov, risk_free: float = 0.0) -> pd.Series | np.ndarray:
    """Growth-optimal leverage per asset, ``Sigma^{-1} (mu - r)``.

    For one asset this is ``(mu - r) / sigma^2``. Answers often sum to well
    above 1, which is a statement about leverage, not a recommendation.
    """
    m = np.atleast_1d(np.asarray(mu, float))
    c = np.atleast_2d(np.asarray(cov, float))
    f = np.linalg.solve(c, m - risk_free)
    if isinstance(mu, pd.Series):
        return pd.Series(f, index=mu.index, name="kelly")
    return f


def continuous_growth_rate(f, mu, cov, risk_free: float = 0.0) -> float:
    """``g(f) = r + f'(mu - r) - 0.5 f' Sigma f`` (continuous compounding)."""
    f = np.atleast_1d(np.asarray(f, float))
    m = np.atleast_1d(np.asarray(mu, float))
    c = np.atleast_2d(np.asarray(cov, float))
    return float(risk_free + f @ (m - risk_free) - 0.5 * f @ c @ f)
