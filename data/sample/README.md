# Sample data (simulated)

`prices.csv` is **simulated**. It is not market history and no number in it
describes a real index, fund or company.

- 2,088 business days, 2018-01-01 to 2025-12-31, every bucket starts at 100
- Buckets: Large Cap, Mid Cap, IT, Banks, Gold, G-Sec 10Y
- Made by `scripts/make_sample_data.py` (seed 2026) from a model with
  Student-t shocks, a fixed correlation matrix, a calm/turbulent volatility
  regime and one short equity stress episode. Each bucket's long-run growth
  rate is pinned to a chosen drift and volatility (equities 14 to 21% vol,
  gold about 14%, the 10Y G-Sec about 5%).

The bucket names, dates and parameters are picked to feel like an Indian
multi-asset portfolio so the examples read naturally. To run the same tools
on real prices, use `scripts/fetch_data.py` on your own machine.
