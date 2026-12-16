"""Risk-based allocation: equal risk contribution and inverse volatility.

Risk contribution of asset ``i`` to portfolio volatility ``sigma_p``:

    RC_i = w_i * (Sigma w)_i / sigma_p,      sum_i RC_i = sigma_p

Equal risk contribution (ERC) asks for every ``RC_i`` to be the same.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = [
    "risk_contributions",
    "equal_risk_contribution",
    "risk_budget_weights",
    "inverse_volatility",
    "risk_report",
]


def _labels(cov) -> list[str]:
    if isinstance(cov, pd.DataFrame):
        return list(cov.columns)
    return [f"asset_{i}" for i in range(np.asarray(cov).shape[0])]


def risk_contributions(weights, cov, relative: bool = False) -> pd.Series:
    """Risk contribution of each asset to portfolio volatility.

    With ``relative=True`` the contributions are divided by ``sigma_p`` so
    they sum to 1.
    """
    w = np.asarray(weights, float)
    c = np.asarray(cov, float)
    marginal = c @ w
    sigma = np.sqrt(w @ marginal)
    rc = w * marginal / sigma
    if relative:
        rc = rc / sigma
    index = weights.index if isinstance(weights, pd.Series) else _labels(cov)
    return pd.Series(rc, index=index, name="risk_contribution")


def risk_budget_weights(
    cov, budget=None, tol: float = 1e-12, max_iter: int = 100
) -> pd.Series:
    """Long-only weights whose relative risk contributions equal ``budget``.

    Uses the convex reformulation of Spinu (2013): minimise

        f(y) = 0.5 * y' Sigma y - sum_i b_i * ln(y_i),   y > 0

    The first-order condition is ``y_i (Sigma y)_i = b_i``, so after
    normalising ``w = y / sum(y)`` each asset's share of risk is ``b_i``. The
    function is strictly convex, so Newton's method with a step that keeps
    ``y`` positive converges to the unique answer in a handful of steps.
    """
    c = np.asarray(cov, float)
    n = c.shape[0]
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, float)
    if b.shape != (n,) or np.any(b <= 0):
        raise ValueError("budget must be a positive vector with one entry per asset")
    b = b / b.sum()

    # Start from inverse-vol weights scaled so the objective is well conditioned.
    y = 1.0 / np.sqrt(np.diag(c))
    y = y / np.sqrt(y @ c @ y)

    for _ in range(max_iter):
        cy = c @ y
        grad = cy - b / y
        if np.max(np.abs(grad * y)) < tol:
            break
        hess = c + np.diag(b / y**2)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        # Back off until y stays strictly positive (the log barrier needs it).
        while np.any(y - t * step <= 0):
            t *= 0.5
        y = y - t * step
    else:  # pragma: no cover - Newton converges long before this on PSD input
        raise RuntimeError("risk budgeting did not converge")

    w = y / y.sum()
    return pd.Series(w, index=_labels(cov), name="weight")


def equal_risk_contribution(cov, tol: float = 1e-12) -> pd.Series:
    """Equal risk contribution (risk parity) weights."""
    return risk_budget_weights(cov, None, tol=tol)


def inverse_volatility(cov) -> pd.Series:
    """Weights proportional to ``1 / sigma_i``.

    This equals ERC only when all correlations are equal. It is a quick,
    estimation-light baseline.
    """
    c = np.asarray(cov, float)
    inv = 1.0 / np.sqrt(np.diag(c))
    return pd.Series(inv / inv.sum(), index=_labels(cov), name="weight")


def risk_report(portfolios: Mapping[str, pd.Series], cov) -> pd.DataFrame:
    """Weights and relative risk contributions for several portfolios.

    Returns a DataFrame with a two-level column index ``(portfolio, field)``
    where field is ``weight`` or ``risk_share``, one row per asset, plus a final
    row ``volatility`` holding each portfolio's annualised volatility.
    """
    c = np.asarray(cov, float)
    frames = {}
    for name, w in portfolios.items():
        w = pd.Series(np.asarray(w, float), index=_labels(cov))
        rc = risk_contributions(w, cov, relative=True)
        vol = float(np.sqrt(w.to_numpy() @ c @ w.to_numpy()))
        df = pd.DataFrame({"weight": w, "risk_share": rc})
        df.loc["volatility"] = [vol, np.nan]
        frames[name] = df
    return pd.concat(frames, axis=1)
