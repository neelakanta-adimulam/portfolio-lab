"""Command line entry point: ``portfoliolab report prices.csv``."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .metrics import summary_table
from .optimize import max_sharpe, min_variance, portfolio_performance
from .returns import TRADING_DAYS, annualise_mean, load_prices, shrunk_covariance, simple_returns
from .risk_parity import equal_risk_contribution, inverse_volatility


def build_report(
    prices: pd.DataFrame,
    risk_free: float = 0.065,
    periods_per_year: int = TRADING_DAYS,
    shrinkage: float | str = "auto",
    max_weight: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weights and in-sample metrics for four allocation methods.

    Returns ``(weights, metrics)``. Metrics come from holding each set of
    weights with daily rebalancing over the same history used to estimate
    them, so they flatter the optimised portfolios. Treat them as a
    description of the sample, not a forecast.
    """
    rets = simple_returns(prices).dropna()
    mu = annualise_mean(rets, periods_per_year)
    cov = shrunk_covariance(rets, periods_per_year, intensity=shrinkage)
    bounds = (0.0, max_weight)
    weights = pd.DataFrame(
        {
            "Min variance": min_variance(cov, bounds),
            "Max Sharpe": max_sharpe(mu, cov, risk_free, bounds),
            "Risk parity": equal_risk_contribution(cov),
            "Inverse vol": inverse_volatility(cov),
        }
    )
    port = {name: rets @ w for name, w in weights.items()}
    metrics = summary_table(port, risk_free, periods_per_year)
    ex_ante = pd.DataFrame(
        {
            name: {
                "Exp. return (model)": portfolio_performance(w, mu, cov, risk_free).expected_return,
                "Volatility (model)": portfolio_performance(w, mu, cov, risk_free).volatility,
            }
            for name, w in weights.items()
        }
    )
    return weights, pd.concat([ex_ante, metrics])


def _fmt(df: pd.DataFrame, ratio_rows: tuple[str, ...]) -> str:
    out = df.copy().astype(object)
    for row in df.index:
        for col in df.columns:
            v = df.at[row, col]
            out.at[row, col] = f"{v:.2f}" if row in ratio_rows else f"{v:.1%}"
    return out.to_string()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="portfoliolab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="weights and metrics for a CSV of prices")
    rep.add_argument("prices", help="CSV with a Date column and one price column per asset")
    rep.add_argument("--rf", type=float, default=0.065, help="annual risk-free rate (default 0.065)")
    rep.add_argument("--ppy", type=int, default=TRADING_DAYS, help="periods per year (default 252)")
    rep.add_argument("--shrink", default="auto",
                     help="covariance shrinkage intensity in [0, 1] or 'auto' (default)")
    rep.add_argument("--max-weight", type=float, default=1.0, help="upper bound per asset")
    args = parser.parse_args(argv)

    prices = load_prices(args.prices)
    shrink = args.shrink if args.shrink == "auto" else float(args.shrink)
    weights, metrics = build_report(prices, args.rf, args.ppy, shrink, args.max_weight)
    first, last = prices.index[0].date(), prices.index[-1].date()
    print(f"portfoliolab report  {args.prices}")
    print(f"{len(prices)} rows, {first} to {last}, rf = {args.rf:.2%}\n")
    print("Weights")
    print(_fmt(weights, ()))
    print("\nMetrics (in-sample, daily rebalanced)")
    print(_fmt(metrics, ("Sharpe", "Sortino", "Calmar")))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
