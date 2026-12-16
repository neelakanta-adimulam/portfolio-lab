"""Mean-variance portfolio optimisation.

All solvers use scipy's SLSQP with a budget constraint (weights sum to 1) and
box bounds on each weight. The default bounds ``(0, 1)`` give a long-only,
fully invested portfolio. Inputs are annualised: ``mu`` is a vector of
expected returns and ``cov`` a covariance matrix in the same units.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

Bounds = tuple[float, float] | Sequence[tuple[float, float]]

__all__ = [
    "PortfolioPoint",
    "portfolio_return",
    "portfolio_volatility",
    "portfolio_performance",
    "min_variance",
    "max_sharpe",
    "target_return",
    "target_volatility",
    "max_return",
    "efficient_frontier",
    "random_portfolios",
]


@dataclass(frozen=True)
class PortfolioPoint:
    """Expected return, volatility and Sharpe ratio of one portfolio."""

    expected_return: float
    volatility: float
    sharpe: float


# --------------------------------------------------------------------------- helpers


def _labels(mu_or_cov) -> list[str] | None:
    if isinstance(mu_or_cov, pd.Series):
        return list(mu_or_cov.index)
    if isinstance(mu_or_cov, pd.DataFrame):
        return list(mu_or_cov.columns)
    return None


def _as_series(w: np.ndarray, labels: list[str] | None) -> pd.Series:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    if labels is None:
        labels = [f"asset_{i}" for i in range(len(w))]
    return pd.Series(w, index=labels, name="weight")


def _bounds(bounds: Bounds, n: int) -> list[tuple[float, float]]:
    if len(bounds) == 2 and np.isscalar(bounds[0]):
        b = [(float(bounds[0]), float(bounds[1]))] * n
    else:
        b = [(float(lo), float(hi)) for lo, hi in bounds]  # type: ignore[misc]
    if len(b) != n:
        raise ValueError(f"expected {n} bounds, got {len(b)}")
    lo = sum(x[0] for x in b)
    hi = sum(x[1] for x in b)
    if lo > 1 + 1e-9 or hi < 1 - 1e-9:
        raise ValueError("bounds make a fully invested portfolio infeasible")
    return b


def _start(b: list[tuple[float, float]]) -> np.ndarray:
    """A feasible-ish starting point: equal weight clipped into the box."""
    n = len(b)
    w = np.clip(np.full(n, 1.0 / n), [x[0] for x in b], [x[1] for x in b])
    return w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)


def _budget() -> dict:
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}


def _solve(fun, jac, b, x0, extra_constraints=()) -> np.ndarray:
    res = minimize(
        fun,
        x0,
        jac=jac,
        method="SLSQP",
        bounds=b,
        constraints=[_budget(), *extra_constraints],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    w = np.clip(res.x, [x[0] for x in b], [x[1] for x in b])
    return w / w.sum()


# --------------------------------------------------------------------------- metrics


def portfolio_return(weights, mu) -> float:
    """``w' mu``."""
    return float(np.asarray(weights, float) @ np.asarray(mu, float))


def portfolio_volatility(weights, cov) -> float:
    """``sqrt(w' Sigma w)``."""
    w = np.asarray(weights, float)
    return float(np.sqrt(max(w @ np.asarray(cov, float) @ w, 0.0)))


def portfolio_performance(weights, mu, cov, risk_free: float = 0.0) -> PortfolioPoint:
    """Return, volatility and Sharpe ratio ``(w'mu - rf) / sigma``."""
    r = portfolio_return(weights, mu)
    v = portfolio_volatility(weights, cov)
    s = (r - risk_free) / v if v > 0 else np.nan
    return PortfolioPoint(r, v, s)


# --------------------------------------------------------------------------- solvers


def min_variance(cov, bounds: Bounds = (0.0, 1.0)) -> pd.Series:
    """Global minimum-variance portfolio within the bounds."""
    c = np.asarray(cov, float)
    b = _bounds(bounds, c.shape[0])
    w = _solve(lambda w: w @ c @ w, lambda w: 2 * c @ w, b, _start(b))
    return _as_series(w, _labels(cov))


def max_sharpe(mu, cov, risk_free: float = 0.0, bounds: Bounds = (0.0, 1.0)) -> pd.Series:
    """Tangency portfolio: maximise ``(w'mu - rf) / sqrt(w' Sigma w)``.

    Raises ``ValueError`` if no asset beats the risk-free rate, because then the
    Sharpe-maximising portfolio is not meaningful. The problem is solved from a
    few starting points and the best answer is kept, since the Sharpe ratio is
    not convex in ``w``.
    """
    m = np.asarray(mu, float)
    c = np.asarray(cov, float)
    n = len(m)
    b = _bounds(bounds, n)
    excess = m - risk_free
    if np.all(excess <= 0):
        raise ValueError("no asset has an expected return above the risk-free rate")

    def neg_sharpe(w):
        v = np.sqrt(w @ c @ w)
        return -(w @ excess) / v

    def grad(w):
        v2 = w @ c @ w
        v = np.sqrt(v2)
        ex = w @ excess
        return -(excess * v - ex * (c @ w) / v) / v2

    starts = [_start(b)]
    lo = np.array([x[0] for x in b])
    hi = np.array([x[1] for x in b])
    for i in np.argsort(-excess)[: min(3, n)]:
        x = lo.copy()
        x[i] = min(hi[i], 1 - lo.sum() + lo[i])
        rest = 1 - x.sum()
        if rest > 1e-12:  # spread any remainder evenly within the box
            room = hi - x
            x += room / room.sum() * rest
        starts.append(x)

    best, best_val = None, np.inf
    for x0 in starts:
        try:
            w = _solve(neg_sharpe, grad, b, x0)
        except RuntimeError:
            continue
        val = neg_sharpe(w)
        if val < best_val:
            best, best_val = w, val
    if best is None:
        raise RuntimeError("max-Sharpe optimisation failed from every starting point")
    return _as_series(best, _labels(mu))


def max_return(mu, bounds: Bounds = (0.0, 1.0)) -> pd.Series:
    """Highest-return portfolio within the bounds (a small linear programme)."""
    m = np.asarray(mu, float)
    b = _bounds(bounds, len(m))
    res = linprog(-m, A_eq=np.ones((1, len(m))), b_eq=[1.0], bounds=b, method="highs")
    if not res.success:
        raise RuntimeError(f"linprog failed: {res.message}")
    return _as_series(res.x, _labels(mu))


def target_return(mu, cov, target: float, bounds: Bounds = (0.0, 1.0)) -> pd.Series:
    """Minimum-variance portfolio whose expected return equals ``target``."""
    m = np.asarray(mu, float)
    c = np.asarray(cov, float)
    b = _bounds(bounds, len(m))
    top = portfolio_return(max_return(m, b), m)
    bottom = -portfolio_return(max_return(-m, b), -m)
    if not bottom - 1e-9 <= target <= top + 1e-9:
        raise ValueError(f"target return {target:.4f} outside feasible range [{bottom:.4f}, {top:.4f}]")
    con = {"type": "eq", "fun": lambda w: w @ m - target, "jac": lambda w: m}
    w = _solve(lambda w: w @ c @ w, lambda w: 2 * c @ w, b, _start(b), [con])
    return _as_series(w, _labels(mu))


def target_volatility(mu, cov, target_vol: float, bounds: Bounds = (0.0, 1.0)) -> pd.Series:
    """Highest-return portfolio with volatility at most ``target_vol``."""
    m = np.asarray(mu, float)
    c = np.asarray(cov, float)
    b = _bounds(bounds, len(m))
    w_min = min_variance(c, b).to_numpy()
    if portfolio_volatility(w_min, c) > target_vol + 1e-9:
        raise ValueError("target volatility is below the minimum-variance volatility")
    con = {
        "type": "ineq",
        "fun": lambda w: target_vol**2 - w @ c @ w,
        "jac": lambda w: -2 * c @ w,
    }
    w = _solve(lambda w: -(w @ m), lambda w: -m, b, w_min, [con])
    return _as_series(w, _labels(mu))


def efficient_frontier(
    mu, cov, n_points: int = 40, risk_free: float = 0.0, bounds: Bounds = (0.0, 1.0)
) -> pd.DataFrame:
    """Sample the efficient frontier from the min-variance point to the
    max-return point.

    Returns a DataFrame with columns ``return``, ``volatility``, ``sharpe`` and
    one weight column per asset, one row per frontier point.
    """
    m = np.asarray(mu, float)
    c = np.asarray(cov, float)
    labels = _labels(mu) or _labels(cov) or [f"asset_{i}" for i in range(len(m))]
    b = _bounds(bounds, len(m))
    w0 = min_variance(c, b).to_numpy()
    lo = portfolio_return(w0, m)
    hi = portfolio_return(max_return(m, b), m)
    rows = []
    for t in np.linspace(lo, hi, n_points):
        w = w0 if t == lo else target_return(m, c, float(t), b).to_numpy()
        p = portfolio_performance(w, m, c, risk_free)
        rows.append([p.expected_return, p.volatility, p.sharpe, *w])
    return pd.DataFrame(rows, columns=["return", "volatility", "sharpe", *labels])


def random_portfolios(
    mu,
    cov,
    n: int = 5000,
    risk_free: float = 0.0,
    seed: int | None = 0,
    concentration: float = 1.0,
) -> pd.DataFrame:
    """Random long-only portfolios for charts.

    Weights are drawn from a Dirichlet distribution. Half use ``concentration``
    and half a smaller value (more lopsided portfolios), which fills the cloud
    out toward the single-asset corners.
    """
    m = np.asarray(mu, float)
    c = np.asarray(cov, float)
    k = len(m)
    rng = np.random.default_rng(seed)
    half = n // 2
    w = np.vstack(
        [
            rng.dirichlet(np.full(k, concentration), size=half),
            rng.dirichlet(np.full(k, concentration * 0.25), size=n - half),
        ]
    )
    r = w @ m
    v = np.sqrt(np.einsum("ij,jk,ik->i", w, c, w))
    out = pd.DataFrame({"return": r, "volatility": v, "sharpe": (r - risk_free) / v})
    labels = _labels(mu) or [f"asset_{i}" for i in range(k)]
    return pd.concat([out, pd.DataFrame(w, columns=labels)], axis=1)
