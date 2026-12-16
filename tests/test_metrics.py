import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from portfoliolab import metrics as M


@pytest.fixture()
def noisy():
    rng = np.random.default_rng(7)
    return pd.Series(rng.normal(0.0004, 0.01, 3000))


def test_cagr_simple_case():
    r = pd.Series([0.10, 0.10])  # two years of 10%
    assert M.cagr(r, periods_per_year=1) == pytest.approx(0.10)
    r = pd.Series([0.21])  # one two-year period at ppy=0.5 means 10% a year
    assert M.cagr(r, periods_per_year=0.5) == pytest.approx(0.10)


def test_sharpe_matches_manual_formula(noisy):
    rf = 0.05
    rf_d = (1 + rf) ** (1 / 252) - 1
    ex = noisy - rf_d
    manual = ex.mean() / ex.std(ddof=1) * np.sqrt(252)
    assert M.sharpe_ratio(noisy, rf, 252) == pytest.approx(manual)


def test_sharpe_sortino_scale_with_sqrt_periods(noisy):
    # Same periodic series read as daily vs weekly: with a zero rate, both
    # ratios scale exactly by sqrt(ppy_a / ppy_b), because numerator and
    # denominator come from the same series in matching units.
    k = np.sqrt(252 / 52)
    assert M.sharpe_ratio(noisy, 0.0, 252) == pytest.approx(k * M.sharpe_ratio(noisy, 0.0, 52))
    assert M.sortino_ratio(noisy, 0.0, 252) == pytest.approx(k * M.sortino_ratio(noisy, 0.0, 52))
    # Annualised vol scales by the same factor.
    assert M.annual_volatility(noisy, 252) == pytest.approx(k * M.annual_volatility(noisy, 52))


def test_sortino_manual_and_units(noisy):
    t_d = (1 + 0.04) ** (1 / 252) - 1
    down = np.minimum(noisy - t_d, 0)
    dd_annual = np.sqrt(np.mean(down**2)) * np.sqrt(252)
    num_annual = (noisy - t_d).mean() * 252
    assert M.downside_deviation(noisy, 0.04) == pytest.approx(dd_annual)
    assert M.sortino_ratio(noisy, 0.04) == pytest.approx(num_annual / dd_annual)
    # A unit mismatch (annual numerator over a daily deviation) would be ~sqrt(252) = 15.9x larger.
    wrong = num_annual / np.sqrt(np.mean(down**2))
    assert wrong / M.sortino_ratio(noisy, 0.04) == pytest.approx(np.sqrt(252))


def test_sortino_with_no_downside():
    r = pd.Series([0.01, 0.02, 0.005, 0.0])
    assert M.sortino_ratio(r, 0.0) == np.inf
    assert np.isnan(M.sortino_ratio(pd.Series([0.0, 0.0, 0.0]), 0.0))


def test_max_drawdown_hand_built():
    idx = pd.date_range("2024-01-01", periods=7, freq="D")
    wealth = pd.Series([100, 120, 90, 60, 80, 125, 110], index=idx, dtype=float)
    r = wealth.pct_change().iloc[1:]
    m = M.max_drawdown(r)
    assert m.depth == pytest.approx(60 / 120 - 1)  # -50%
    assert m.peak == idx[1]
    assert m.trough == idx[3]
    assert m.recovery == idx[5]
    assert m.duration == 4
    dd = M.drawdown_series(r)
    assert dd.min() == pytest.approx(-0.5)


def test_max_drawdown_from_start_and_unrecovered():
    r = pd.Series([-0.1, -0.1, 0.05])
    m = M.max_drawdown(r)
    assert m.depth == pytest.approx(0.81 - 1)
    assert m.peak == "start"
    assert m.recovery is None


def test_calmar():
    r = pd.Series([0.10, -0.20, 0.30])
    expected = M.cagr(r, 1) / abs(M.max_drawdown(r).depth)
    assert M.calmar_ratio(r, 1) == pytest.approx(expected)


def test_historical_var_known_array():
    r = -np.arange(1, 101) / 1000.0  # losses of 0.1% ... 10%
    r = np.random.default_rng(0).permutation(r)
    # 95%: k = ceil(100 * 0.05) = 5 -> 5th worst loss = 9.6%
    assert M.var_historical(r, 0.95) == pytest.approx(0.096)
    assert M.cvar_historical(r, 0.95) == pytest.approx(np.mean([0.100, 0.099, 0.098, 0.097, 0.096]))
    # 99%: k = 1 -> worst loss
    assert M.var_historical(r, 0.99) == pytest.approx(0.100)


def test_parametric_var_cvar():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.02, 500))
    mu, sd = r.mean(), r.std(ddof=1)
    assert M.var_parametric(r, 0.99) == pytest.approx(norm.ppf(0.99) * sd - mu)
    assert M.cvar_parametric(r, 0.99) == pytest.approx(sd * norm.pdf(norm.ppf(0.99)) / 0.01 - mu)
    assert M.cvar_parametric(r, 0.99) > M.var_parametric(r, 0.99)


def test_summary_table(rets):
    tab = M.summary_table(rets)
    assert list(tab.columns) == list(rets.columns)
    assert "Sharpe" in tab.index and "Max drawdown" in tab.index
    assert (tab.loc["Max drawdown"] < 0).all()
