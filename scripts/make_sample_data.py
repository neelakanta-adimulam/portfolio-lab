"""Generate the SIMULATED sample price file used by the examples and tests.

    python scripts/make_sample_data.py

Writes data/sample/prices.csv: about 8 years of business-day prices for six
Indian asset buckets, each starting at 100. Nothing here is market history.
The numbers come from a seeded random model:

* daily log returns with Student-t shocks (df = 5, rescaled to unit variance)
  so tails are fatter than normal,
* a fixed correlation matrix chosen to look like Indian markets in broad
  strokes (equities move together, gold and the 10Y G-Sec diversify),
* a two-state volatility regime (calm / turbulent) plus one short stress
  episode where equities sell off and correlations rise,
* the average daily log return of each bucket is then set to
  ``(drift - vol^2 / 2) / 252``, which pins each bucket's long-run growth
  rate to the parameters below whatever the random shocks did.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
START, END = "2018-01-01", "2025-12-31"
OUT = Path(__file__).resolve().parents[1] / "data" / "sample" / "prices.csv"

BUCKETS = ["Large Cap", "Mid Cap", "IT", "Banks", "Gold", "G-Sec 10Y"]
# Annual arithmetic drift and calm-regime volatility (the turbulent regime and
# the stress episode push realised vol a little higher).
DRIFT = np.array([0.130, 0.165, 0.145, 0.140, 0.100, 0.072])
VOL = np.array([0.140, 0.190, 0.200, 0.210, 0.135, 0.048])
CORR = np.array(
    [
        # LC    MC     IT    Banks  Gold   GSec
        [1.00, 0.82, 0.62, 0.84, -0.05, 0.12],
        [0.82, 1.00, 0.55, 0.74, -0.03, 0.08],
        [0.62, 0.55, 1.00, 0.40, 0.02, -0.04],
        [0.84, 0.74, 0.40, 1.00, -0.08, 0.18],
        [-0.05, -0.03, 0.02, -0.08, 1.00, 0.15],
        [0.12, 0.08, -0.04, 0.18, 0.15, 1.00],
    ]
)
TURBULENT_VOL_MULT = 1.6
P_STAY_CALM, P_STAY_TURB = 0.985, 0.94
STRESS_DAYS = 28
STRESS_DRIFT = np.array([-0.011, -0.014, -0.010, -0.015, 0.0008, 0.0004])  # per day
STRESS_VOL_MULT = 2.8
STRESS_CORR_BLEND = 0.5  # pull equity correlations halfway toward 0.95


def simulate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START, END)
    n, k = len(dates) - 1, len(BUCKETS)  # n daily returns between the dates
    dt = 1.0 / 252

    df = 5
    shocks = rng.standard_t(df, size=(n, k)) / np.sqrt(df / (df - 2))
    chol_calm = np.linalg.cholesky(CORR)
    stress_corr = CORR.copy()
    eq = slice(0, 4)
    stress_corr[eq, eq] = (1 - STRESS_CORR_BLEND) * CORR[eq, eq] + STRESS_CORR_BLEND * 0.95
    np.fill_diagonal(stress_corr, 1.0)
    chol_stress = np.linalg.cholesky(stress_corr)

    # Two-state Markov regime for volatility.
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = P_STAY_CALM if state[t - 1] == 0 else P_STAY_TURB
        state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
    vol_mult = np.where(state == 1, TURBULENT_VOL_MULT, 1.0)

    # One stress episode somewhere in the middle half of the sample.
    s0 = int(rng.integers(n // 4, 3 * n // 4 - STRESS_DAYS))
    stress = np.zeros(n, dtype=bool)
    stress[s0 : s0 + STRESS_DAYS] = True

    z = np.where(stress[:, None], shocks @ chol_stress.T, shocks @ chol_calm.T)
    mult = np.where(stress, STRESS_VOL_MULT, vol_mult)[:, None]
    x = z * VOL * np.sqrt(dt) * mult
    x[stress] += STRESS_DRIFT

    # Match each bucket's mean log return to its target drift.
    target = (DRIFT - 0.5 * VOL**2) * dt
    x = x - x.mean(axis=0) + target

    prices = 100.0 * np.exp(np.vstack([np.zeros(k), np.cumsum(x, axis=0)]))
    out = pd.DataFrame(prices, index=dates, columns=BUCKETS).round(4)
    out.index.name = "Date"
    return out


def main() -> None:
    prices = simulate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(OUT)
    print(f"wrote {OUT} ({len(prices)} rows, {prices.index[0].date()} to {prices.index[-1].date()})")


if __name__ == "__main__":
    main()
