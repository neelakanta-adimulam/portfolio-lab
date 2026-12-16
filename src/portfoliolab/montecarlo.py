"""Monte Carlo wealth paths for a fixed-weight portfolio.

Two generators:

* :func:`simulate_gbm` draws correlated normal log returns for each asset
  (multi-asset geometric Brownian motion) and rebalances to fixed weights
  every step.
* :func:`block_bootstrap` resamples blocks of historical portfolio returns,
  which keeps fat tails and short-run autocorrelation that a normal model
  misses.

Both return an array of shape ``(n_steps + 1, n_paths)`` whose first row is
the starting wealth. Everything is vectorised and seeded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import TRADING_DAYS

__all__ = [
    "simulate_gbm",
    "block_bootstrap",
    "fan_percentiles",
    "prob_drawdown_breach",
    "prob_terminal_loss",
    "gbm_median",
]


def simulate_gbm(
    mu,
    cov,
    weights=None,
    n_steps: int = TRADING_DAYS,
    n_paths: int = 10_000,
    initial: float = 1.0,
    periods_per_year: int = TRADING_DAYS,
    seed: int | None = 0,
) -> np.ndarray:
    """Simulate wealth under multi-asset GBM with per-step rebalancing.

    ``mu`` (annual arithmetic drift) and ``cov`` (annual covariance) describe
    each asset. Per step the asset log returns are normal with mean
    ``(mu - sigma^2 / 2) dt`` and covariance ``cov * dt``, ``dt = 1 / ppy``.
    The portfolio's simple return each step is ``w' (exp(x) - 1)``.

    For a single asset (scalars ``mu`` and ``cov = sigma^2``) this is exact GBM
    and the median terminal wealth is ``initial * exp((mu - sigma^2/2) T)``.
    """
    m = np.atleast_1d(np.asarray(mu, float))
    c = np.atleast_2d(np.asarray(cov, float))
    k = len(m)
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float)
    if w.shape != (k,):
        raise ValueError("weights must have one entry per asset")
    dt = 1.0 / periods_per_year
    drift = (m - 0.5 * np.diag(c)) * dt
    chol = np.linalg.cholesky(c * dt + 1e-18 * np.eye(k))
    rng = np.random.default_rng(seed)
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = initial
    # Work through the horizon in chunks so memory stays around 30 MB.
    chunk = max(1, int(4_000_000 // (n_paths * k)))
    level = np.full(n_paths, float(initial))
    for s in range(0, n_steps, chunk):
        e = min(s + chunk, n_steps)
        x = drift + rng.standard_normal((e - s, n_paths, k)) @ chol.T
        if k == 1:
            growth = np.exp(x[..., 0])
        else:
            growth = 1.0 + np.expm1(x) @ w
        block = level * np.cumprod(growth, axis=0)
        paths[s + 1 : e + 1] = block
        level = block[-1]
    return paths


def block_bootstrap(
    returns,
    weights=None,
    n_steps: int = TRADING_DAYS,
    n_paths: int = 10_000,
    block_size: int = 21,
    initial: float = 1.0,
    seed: int | None = 0,
) -> np.ndarray:
    """Circular block bootstrap of historical returns.

    ``returns`` is a Series, or a DataFrame of asset returns combined with
    ``weights`` into a daily-rebalanced portfolio series first (so cross-asset
    correlation on each day is kept). Blocks of ``block_size`` consecutive
    periods are drawn with random starts, wrapping round the end of the sample.
    """
    if isinstance(returns, pd.DataFrame):
        k = returns.shape[1]
        w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float)
        r = returns.dropna().to_numpy() @ w
    else:
        r = np.asarray(returns, float)
        r = r[~np.isnan(r)]
    n = len(r)
    if n < block_size:
        raise ValueError("history is shorter than one block")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_steps // block_size)
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_size)) % n
    sampled = r[idx.reshape(n_paths, -1)[:, :n_steps]].T  # (n_steps, n_paths)
    paths = np.empty((n_steps + 1, n_paths))
    paths[0] = initial
    paths[1:] = initial * np.cumprod(1.0 + sampled, axis=0)
    return paths


def fan_percentiles(paths: np.ndarray, percentiles=(5, 25, 50, 75, 95)) -> pd.DataFrame:
    """Percentiles of wealth at each step: one row per step, one column per
    percentile (named ``p5``, ``p25``...)."""
    q = np.percentile(paths, percentiles, axis=1).T
    return pd.DataFrame(q, columns=[f"p{p}" for p in percentiles])


def prob_drawdown_breach(paths: np.ndarray, threshold: float = -0.20) -> float:
    """Probability that wealth ever falls to ``initial * (1 + threshold)`` or
    lower at any step (e.g. ``-0.20`` = a 20% loss from the start)."""
    floor = paths[0] * (1.0 + threshold)
    return float(np.mean((paths <= floor).any(axis=0)))


def prob_terminal_loss(paths: np.ndarray, threshold: float = 0.0) -> float:
    """Probability that final wealth is at or below ``initial * (1 + threshold)``."""
    return float(np.mean(paths[-1] <= paths[0] * (1.0 + threshold)))


def gbm_median(mu: float, sigma: float, years: float, initial: float = 1.0) -> float:
    """Analytic median of GBM wealth, ``initial * exp((mu - sigma^2/2) T)``."""
    return float(initial * np.exp((mu - 0.5 * sigma**2) * years))
