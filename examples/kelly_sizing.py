"""Kelly sizing for a trade with a target and a stop, plus a portfolio view.

    python examples/kelly_sizing.py
"""

import numpy as np

from portfoliolab import kelly
from portfoliolab.returns import annualise_mean, load_prices, shrunk_covariance, simple_returns

# A setup that wins 6% half the time and loses 3% the other half.
p, win, loss = 0.50, 0.06, 0.03
f = kelly.kelly_fraction(p, win, loss)
risk = kelly.kelly_risk_fraction(p, win, loss)
print(f"position size f* = p/L - (1-p)/W = {f:.2f}x wealth")
print(f"wealth at risk if stopped out   = {risk:.1%}  (the textbook p - (1-p)/b)")
print(f"half Kelly position             = {kelly.fractional_kelly(f, 0.5):.2f}x wealth")

# Trade log -> Kelly inputs
trades = np.array([0.05, -0.02, 0.07, -0.03, -0.025, 0.04, 0.06, -0.03, 0.02, -0.01])
est = kelly.kelly_from_trades(trades)
print(f"\nfrom {est.n_trades} trades: p={est.p:.0%}, W={est.avg_win:.2%}, L={est.avg_loss:.2%}, "
      f"f*={est.f_star:.2f}x, at risk {est.risk_fraction:.1%}")

# Continuous multi-asset Kelly on the simulated sample
rets = simple_returns(load_prices("data/sample/prices.csv"))
mu, cov = annualise_mean(rets), shrunk_covariance(rets)
f_multi = kelly.continuous_kelly(mu, cov, risk_free=0.065)
print("\ncontinuous Kelly leverage per bucket (simulated data):")
print(f_multi.round(2).to_string())
print(f"gross leverage {f_multi.abs().sum():.1f}x, growth rate {kelly.continuous_growth_rate(f_multi, mu, cov, 0.065):.1%}")
