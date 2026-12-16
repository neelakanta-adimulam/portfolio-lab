# portfolio-lab

Portfolio construction and risk analytics for Indian multi-asset portfolios: efficient frontier, risk parity, Kelly sizing, drawdowns and Monte Carlo, in plain Python.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-5a8cf2)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2eb961)](LICENSE)
[![CI](https://github.com/neelakanta-adimulam/portfolio-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/neelakanta-adimulam/portfolio-lab/actions/workflows/ci.yml)
[![tests: pytest](https://img.shields.io/badge/tests-pytest-F5A524)](tests)

![Efficient frontier being traced over a cloud of random portfolios](assets/hero.gif)

<sub>Six buckets (Large Cap, Mid Cap, IT, Banks, Gold, 10Y G-Sec) on simulated data. The cloud is 4,000 random long-only portfolios, the saffron line is the efficient frontier, the star is the max-Sharpe portfolio at a 6.5% risk-free rate.</sub>

## What it does

- **Mean-variance optimisation** with scipy SLSQP: minimum variance, maximum Sharpe, target return, target volatility and a full efficient frontier, long-only by default with per-asset bounds.
- **Risk parity** that is actually solved: equal risk contribution weights from a convex Newton method, checked to 1e-6, plus inverse-vol weights and custom risk budgets.
- **Kelly sizing** for bets with any win and loss size (not only "lose the whole stake"), fractional Kelly, growth curves, and the continuous multi-asset form $\Sigma^{-1}(\mu - r)$.
- **Performance metrics** with consistent units: CAGR, volatility, Sharpe, Sortino, max drawdown with dates, Calmar, historical and Gaussian VaR and CVaR.
- **Monte Carlo** wealth paths from multi-asset GBM or a block bootstrap of history, with percentile fans and breach probabilities.
- **Covariance shrinkage** toward a constant-correlation target, with a fixed or estimated intensity.
- **A CLI** that prints weights and metrics for four allocation methods from any price CSV.

## Quick start

```bash
git clone https://github.com/neelakanta-adimulam/portfolio-lab
cd portfolio-lab
pip install -e .
```

```python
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
```

Output (simulated data):

```text
Large Cap    0.033
Mid Cap      0.347
IT           0.122
Banks        0.000
Gold         0.261
G-Sec 10Y    0.236
Large Cap    0.1667
Mid Cap      0.1667
...
G-Sec 10Y    0.1667
               Max Sharpe  Risk parity
CAGR                0.127        0.107
Volatility          0.107        0.076
Sharpe              0.584        0.551
Sortino             0.839        0.785
Max drawdown       -0.142       -0.096
Calmar              0.898        1.116
VaR 95% (1p)        0.011        0.007
CVaR 95% (1p)       0.015        0.011
```

Every bucket carries exactly one sixth of the risk-parity portfolio's risk. The same script is in `examples/quickstart.py`.

From the command line:

```bash
portfoliolab report data/sample/prices.csv --rf 0.065
```

```text
Weights
          Min variance Max Sharpe Risk parity Inverse vol
Large Cap         3.8%       3.3%       10.3%       14.7%
Mid Cap           0.0%      34.7%        8.1%       10.9%
IT                4.5%      12.2%        9.1%       10.1%
Banks             0.0%       0.0%        7.6%        9.8%
Gold              7.3%      26.1%       18.5%       14.6%
G-Sec 10Y        84.4%      23.6%       46.4%       40.1%

Metrics (in-sample, daily rebalanced)
                    Min variance Max Sharpe Risk parity Inverse vol
Exp. return (model)         8.1%      12.6%       10.5%       11.1%
Volatility (model)          5.3%      10.7%        7.6%        8.8%
...
Max drawdown               -6.2%     -14.2%       -9.6%      -10.7%
```

## Output gallery

All charts come from `examples/make_readme_assets.py`.

| | |
|---|---|
| ![Weights vs share of risk for four portfolios](assets/risk_contributions.png) | ![Monte Carlo fan chart](assets/monte_carlo_fan.png) |
| **Weights vs risk.** The min-variance portfolio puts 84% of its money in the G-Sec, and that bond also carries 84% of its risk. Risk parity spreads risk evenly. | **Five years ahead.** Block bootstrap of the risk-parity portfolio: median, 25-75 and 5-95 percentile bands. |
| ![Kelly growth curves](assets/kelly_growth.png) | ![Wealth and underwater drawdown chart](assets/drawdown.png) |
| **Kelly curves.** Growth peaks at $f^*$. Half Kelly keeps about 75% of the growth. Bet C shows why the loss size matters. | **Drawdowns.** Growth of 1 on a log scale and the underwater curve, deepest risk-parity drawdown marked. |

More in `assets/`: `efficient_frontier.png` (static frontier) and `correlation_heatmap.png`.

## How it works

### Returns and covariance

Simple returns $r_t = P_t / P_{t-1} - 1$. Annual drift is $\mu = 252\,\bar r$ and the annual covariance is $252\,S$, where $S$ is the sample covariance of daily returns. Every function takes `periods_per_year`, so weekly or monthly data work the same way.

Sample covariances are noisy, so `shrunk_covariance` blends them with a structured target:

$$\hat\Sigma = \delta F + (1 - \delta) S, \qquad F_{ii} = S_{ii},\quad F_{ij} = \bar\rho \sqrt{S_{ii} S_{jj}}$$

$F$ keeps each variance but gives every pair the average correlation $\bar\rho$. You can fix $\delta$ yourself or let `shrinkage_intensity` estimate it with the Ledoit and Wolf (2003) asymptotic formula, written from the paper's definitions. With 2,087 daily observations and six assets it picks $\delta \approx 0.007$: plenty of data, so little shrinkage. On short samples it shrinks much harder (a test checks this).

### Mean-variance

All optimisers solve, with SLSQP,

$$\min_w \; w^\top \Sigma w \quad \text{s.t.} \quad \mathbf 1^\top w = 1, \quad \ell_i \le w_i \le u_i$$

with an extra constraint $w^\top\mu = m$ for a target return. Max Sharpe maximises $(w^\top\mu - r_f)/\sqrt{w^\top\Sigma w}$ with an analytic gradient, started from several points because the ratio is not convex. The frontier sweeps target returns from the min-variance portfolio up to the highest feasible return (found with a small linear programme).

**Limits.** The output is only as good as $\mu$. Eight years of daily data still leave a standard error of roughly $\sigma/\sqrt{8} \approx 7\%$ on an equity bucket's annual mean, which is why max-Sharpe weights jump around and why risk parity, which ignores $\mu$, is a useful comparison.

### Risk parity

Asset $i$'s contribution to portfolio volatility $\sigma_p = \sqrt{w^\top\Sigma w}$ is

$$RC_i = \frac{w_i (\Sigma w)_i}{\sigma_p}, \qquad \sum_i RC_i = \sigma_p$$

Equal risk contribution asks for $RC_i = \sigma_p / n$. Instead of minimising squared differences (which can stall), the package solves the convex problem from Spinu (2013):

$$\min_{y > 0} \; \tfrac12 y^\top \Sigma y - \sum_i b_i \ln y_i$$

Its first-order condition is $y_i(\Sigma y)_i = b_i$, so $w = y / \mathbf 1^\top y$ has risk shares exactly equal to the budget $b$. Newton's method with a positivity-keeping step converges in a few iterations; the tests check equal shares to $10^{-6}$ on the six-asset sample.

### Kelly

For a bet that wins $W$ per unit staked with probability $p$ and loses $L$ per unit staked otherwise, expected log growth is

$$g(f) = p \ln(1 + fW) + (1 - p)\ln(1 - fL), \qquad f^* = \frac{p}{L} - \frac{1 - p}{W}$$

The common textbook version $f^* = p - (1 - p)/b$ with $b = W/L$ is the same answer multiplied by $L$. It tells you the fraction of wealth **at risk**, not the position size, and the two only match when $L = 1$. A trade with a 6% target and a 3% stop at $p = 0.5$ has $f^* = 8.33\times$ wealth (25% of wealth at risk if stopped out). `kelly_fraction` returns the position size and `kelly_risk_fraction` the textbook quantity, so it is clear which is which.

For many assets with continuous rebalancing, $f^* = \Sigma^{-1}(\mu - r)$ and $g(f) = r + f^\top(\mu - r) - \tfrac12 f^\top \Sigma f$. For one asset that is $(\mu - r)/\sigma^2$.

**Limits.** Kelly assumes you know $p$, $W$ and $L$. You do not, and over-betting costs far more than under-betting, so fractional Kelly (often half) is the practical default. The stop-loss version also ignores gaps through the stop.

### Metrics

One rule keeps the ratios honest: build numerator and denominator from the same periodic series, then annualise each in its own units. Annual rates are turned into per-period rates by compounding, $r_{\text{period}} = (1 + r)^{1/N} - 1$.

$$\text{Sharpe} = \frac{N\,\overline{(r_t - r_f)}}{\sqrt N\,\mathrm{sd}(r_t - r_f)}, \qquad \text{Sortino} = \frac{N\,\overline{(r_t - \tau)}}{\sqrt N \sqrt{\overline{\min(r_t - \tau, 0)^2}}}$$

Mixing an annual numerator with a daily downside deviation inflates Sortino by $\sqrt{252} \approx 15.9$; a test checks that exact gap so it cannot creep back in. A series with no shortfall gets a Sortino of $+\infty$.

Max drawdown reports depth, peak, trough and recovery dates. Historical VaR at level $c$ is the $k$-th worst return with $k = \lceil n(1 - c) \rceil$, and CVaR is the mean of those $k$ returns. Gaussian VaR is $z_c\sigma - \mu$ and Gaussian CVaR is $\sigma\,\varphi(z_c)/(1 - c) - \mu$. Both are one-period losses, reported as positive numbers.

### Monte Carlo

- **GBM:** each step draws correlated log returns $x \sim N\big((\mu - \tfrac12\sigma^2)\Delta t,\ \Sigma\Delta t\big)$ and the portfolio grows by $1 + w^\top(e^{x} - 1)$, so weights are rebalanced every step. For one asset the median of terminal wealth is $e^{(\mu - \sigma^2/2)T}$, and a test checks the simulation against it.
- **Block bootstrap:** resample 21-day blocks of historical portfolio returns (circular, random starts). It keeps fat tails and volatility clustering that GBM drops, but it can never produce a day worse than the worst one in the sample.

On the sample, the chance that the risk-parity portfolio ever sits 10% below its starting value over five years is 3.3% with the bootstrap and 2.2% under GBM. The gap is the fat tails.

Everything here ignores costs, taxes and slippage, and the in-sample metrics flatter optimised portfolios because the weights were fitted on the same data.

## Project layout

```text
portfolio-lab/
├── src/portfoliolab/
│   ├── returns.py        # returns, annualisation, covariance shrinkage
│   ├── optimize.py       # min variance, max Sharpe, targets, frontier
│   ├── risk_parity.py    # ERC, risk budgets, inverse vol, risk report
│   ├── kelly.py          # discrete and continuous Kelly, growth curves
│   ├── metrics.py        # CAGR, Sharpe, Sortino, drawdowns, VaR, CVaR
│   ├── montecarlo.py     # GBM and block bootstrap paths, fans
│   ├── plotting.py       # dark theme and chart functions
│   └── cli.py            # `portfoliolab report`
├── tests/                # pytest, one file per module
├── examples/
│   ├── quickstart.py
│   ├── kelly_sizing.py
│   └── make_readme_assets.py
├── scripts/
│   ├── make_sample_data.py
│   └── fetch_data.py
├── data/sample/          # simulated prices + README
└── assets/               # README images and hero GIF
```

## Data

`data/sample/prices.csv` is **simulated**. It is about eight years of daily prices for six buckets, generated by `scripts/make_sample_data.py` with a fixed seed: Student-t shocks, a set correlation matrix, a calm/turbulent volatility regime and one short stress episode. It is not market history. See `data/sample/README.md`.

To use real prices, run this on your own machine:

```bash
pip install yfinance
python scripts/fetch_data.py --start 2018-01-01 --out data/real/prices.csv
portfoliolab report data/real/prices.csv
```

It maps the buckets to Yahoo tickers (`^NSEI`, `^NSEMDCP50`, `^CNXIT`, `^NSEBANK`, `GOLDBEES.NS`, `LTGILTBEES.NS`). Check them first: Yahoo symbols change, and the ETFs have shorter histories than the indices.

## Tests

```bash
pip install -e .[dev]
pytest -q
```

54 tests. They check the maths against closed forms and hand-built cases:

- two-asset minimum variance against $w_1 = (\sigma_2^2 - \sigma_{12}) / (\sigma_1^2 + \sigma_2^2 - 2\sigma_{12})$, and the unconstrained case against $\Sigma^{-1}\mathbf 1 / \mathbf 1^\top\Sigma^{-1}\mathbf 1$
- max Sharpe beats every frontier point and every random portfolio, and equals the tangency portfolio when unconstrained
- weights sum to 1 and respect bounds for every optimiser
- ERC risk contributions equal within $10^{-6}$; ERC equals inverse vol when correlations are equal
- Kelly: $p = 0.6$, even money gives 0.2; general $W, L$ cases by hand; the growth curve peaks at $f^*$; one-asset continuous Kelly equals $(\mu - r)/\sigma^2$
- Sharpe and Sortino scale by $\sqrt{N_1/N_2}$ when the period count changes; no-downside Sortino is $\infty$
- max drawdown, peak, trough and recovery on a hand-built series; historical VaR on a known array
- GBM median and mean within 1% of the analytic values for 40,000 seeded paths

## Disclaimer

This is an educational project. It is not investment advice, and the sample data is simulated. Do your own research before putting money anywhere.

---

Built by Neelakanta Adimulam · [neelakanta.in](https://neelakanta.in) · [LinkedIn](https://www.linkedin.com/in/neelakanta-adimulam)
