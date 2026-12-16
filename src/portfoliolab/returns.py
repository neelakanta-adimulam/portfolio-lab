"""Returns, annualisation and covariance estimation.

Everything here works on a table of prices or periodic returns with one
column per asset and a date index. Annualisation always takes an explicit
``periods_per_year`` argument (252 for daily data, 52 weekly, 12 monthly) so
that units stay consistent across the package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252

__all__ = [
    "TRADING_DAYS",
    "load_prices",
    "simple_returns",
    "log_returns",
    "annualise_mean",
    "annualise_vol",
    "sample_covariance",
    "constant_correlation_target",
    "shrinkage_intensity",
    "shrunk_covariance",
    "cov_to_corr",
]


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a CSV of prices with a ``Date`` column (or a first column of dates).

    Lines starting with ``#`` are treated as comments. Rows are sorted by date
    and columns are cast to float.
    """
    df = pd.read_csv(path, comment="#")
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "Date"
    return df.astype(float)


def simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Period-on-period simple returns ``P_t / P_{t-1} - 1`` (first row dropped)."""
    return prices.pct_change(fill_method=None).iloc[1:]


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Period-on-period log returns ``ln(P_t / P_{t-1})`` (first row dropped)."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def annualise_mean(
    returns: pd.DataFrame | pd.Series, periods_per_year: int = TRADING_DAYS
) -> pd.Series | float:
    """Arithmetic mean return scaled to one year: ``mean(r) * periods_per_year``.

    This is the drift used by mean-variance optimisation. It is not the CAGR:
    for simple returns the geometric rate is lower by roughly half the variance.
    """
    return returns.mean() * periods_per_year


def annualise_vol(
    returns: pd.DataFrame | pd.Series, periods_per_year: int = TRADING_DAYS
) -> pd.Series | float:
    """Sample standard deviation (ddof=1) scaled by ``sqrt(periods_per_year)``."""
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def sample_covariance(
    returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Annualised sample covariance matrix (ddof=1)."""
    return returns.cov(ddof=1) * periods_per_year


def cov_to_corr(cov: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""
    c = np.asarray(cov, dtype=float)
    sd = np.sqrt(np.diag(c))
    corr = c / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    if isinstance(cov, pd.DataFrame):
        return pd.DataFrame(corr, index=cov.index, columns=cov.columns)
    return corr


def constant_correlation_target(cov: np.ndarray) -> np.ndarray:
    """Shrinkage target that keeps each variance but sets every correlation
    to the average off-diagonal correlation of ``cov``."""
    c = np.asarray(cov, dtype=float)
    n = c.shape[0]
    sd = np.sqrt(np.diag(c))
    corr = c / np.outer(sd, sd)
    if n > 1:
        rbar = (corr.sum() - n) / (n * (n - 1))
    else:
        rbar = 0.0
    target = rbar * np.outer(sd, sd)
    np.fill_diagonal(target, np.diag(c))
    return target


def shrinkage_intensity(returns: pd.DataFrame | np.ndarray) -> float:
    """Estimate the shrinkage intensity toward the constant-correlation target.

    Follows the asymptotic recipe of Ledoit and Wolf (2003): with demeaned
    returns ``x`` (T x N) and sample covariance ``S = x'x / T``,

    * ``pi``    = sum of the estimated variances of every entry of ``S``
    * ``rho``   = the part of ``pi`` that the target ``F`` also carries
    * ``gamma`` = squared Frobenius distance ``||F - S||^2``

    and the intensity is ``clip((pi - rho) / gamma / T, 0, 1)``. It is computed on
    periodic (not annualised) data; the value is scale free.
    """
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    t, n = x.shape
    if t < 2 or n < 2:
        return 0.0
    x = x - x.mean(axis=0)
    s = x.T @ x / t
    sd = np.sqrt(np.diag(s))
    target = constant_correlation_target(s)
    rbar = (target[0, 1] / (sd[0] * sd[1])) if n > 1 else 0.0

    # pi_ij: variance of the (i, j) entry of the sample covariance.
    x2 = x**2
    pi_mat = (x2.T @ x2) / t - s**2
    pi_hat = pi_mat.sum()

    # theta_{ii,ij} = mean over t of (x_i^2 - s_ii)(x_i x_j - s_ij)
    theta = (x**3).T @ x / t - np.diag(s)[:, None] * s
    ratio = sd[None, :] / sd[:, None]  # sqrt(s_jj / s_ii)
    off = rbar * (ratio * theta + ratio.T * theta.T) / 2.0
    np.fill_diagonal(off, 0.0)
    rho_hat = np.trace(pi_mat) + off.sum()

    gamma_hat = np.sum((target - s) ** 2)
    if gamma_hat <= 0:
        return 0.0
    kappa = (pi_hat - rho_hat) / gamma_hat
    return float(np.clip(kappa / t, 0.0, 1.0))


def shrunk_covariance(
    returns: pd.DataFrame,
    periods_per_year: int = TRADING_DAYS,
    intensity: float | str = "auto",
) -> pd.DataFrame:
    """Annualised covariance shrunk toward the constant-correlation target.

    ``Sigma = delta * F + (1 - delta) * S``. Pass a number in [0, 1] for
    ``intensity`` to fix ``delta`` yourself, or ``"auto"`` to estimate it with
    :func:`shrinkage_intensity`. ``delta = 0`` returns the sample covariance
    (with ddof=1), ``delta = 1`` returns the target.
    """
    clean = returns.dropna()
    s = clean.cov(ddof=1).to_numpy() * periods_per_year
    if intensity == "auto":
        delta = shrinkage_intensity(clean)
    else:
        delta = float(intensity)
        if not 0.0 <= delta <= 1.0:
            raise ValueError("intensity must be in [0, 1] or 'auto'")
    f = constant_correlation_target(s)
    out = delta * f + (1.0 - delta) * s
    return pd.DataFrame(out, index=returns.columns, columns=returns.columns)
