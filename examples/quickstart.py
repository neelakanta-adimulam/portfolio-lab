"""The Quick start snippet from the README, runnable as a script.

    python examples/quickstart.py
"""

import portfoliolab as pl
from portfoliolab.returns import annualise_mean

prices = pl.load_prices("data/sample/prices.csv")  # simulated sample data
rets = pl.simple_returns(prices)
mu, cov = annualise_mean(rets), pl.shrunk_covariance(rets)

w = pl.max_sharpe(mu, cov, risk_free=0.065)
erc = pl.equal_risk_contribution(cov)
print(w.round(3).to_string())
print(pl.risk_contributions(erc, cov, relative=True).round(4).to_string())
print(pl.summary_table({"Max Sharpe": rets @ w, "Risk parity": rets @ erc}, risk_free=0.065).round(3))
