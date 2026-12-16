import numpy as np
import pandas as pd
import pytest

from portfoliolab import optimize as O


def test_two_asset_min_variance_closed_form():
    s1, s2, rho = 0.20, 0.10, 0.3
    c12 = rho * s1 * s2
    cov = np.array([[s1**2, c12], [c12, s2**2]])
    w1 = (s2**2 - c12) / (s1**2 + s2**2 - 2 * c12)
    w = O.min_variance(cov)
    assert w.iloc[0] == pytest.approx(w1, abs=1e-6)
    assert w.sum() == pytest.approx(1.0)


def test_unconstrained_min_variance_matches_inverse_formula(three_asset):
    _, cov = three_asset
    inv = np.linalg.inv(cov.to_numpy())
    w_exact = inv.sum(axis=1) / inv.sum()
    w = O.min_variance(cov, bounds=(-1.0, 2.0))
    assert np.allclose(w, w_exact, atol=1e-6)


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (0.05, 0.6), [(0, 0.5), (0.1, 0.4), (0, 1)]])
def test_weights_sum_to_one_and_respect_bounds(three_asset, bounds):
    mu, cov = three_asset
    lo_hi = [bounds] * 3 if np.isscalar(bounds[0]) else bounds
    for w in (
        O.min_variance(cov, bounds),
        O.max_sharpe(mu, cov, 0.05, bounds),
        O.target_return(mu, cov, 0.10, bounds),
        O.target_volatility(mu, cov, 0.11, bounds),
    ):
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
        for wi, (lo, hi) in zip(w, lo_hi):
            assert lo - 1e-9 <= wi <= hi + 1e-9


def test_target_return_and_vol_hit_targets(three_asset):
    mu, cov = three_asset
    w = O.target_return(mu, cov, 0.10)
    assert O.portfolio_return(w, mu) == pytest.approx(0.10, abs=1e-7)
    w = O.target_volatility(mu, cov, 0.12)
    assert O.portfolio_volatility(w, cov) == pytest.approx(0.12, abs=1e-6)


def test_max_sharpe_beats_frontier(three_asset):
    mu, cov = three_asset
    rf = 0.05
    w = O.max_sharpe(mu, cov, rf)
    best = O.portfolio_performance(w, mu, cov, rf).sharpe
    frontier = O.efficient_frontier(mu, cov, n_points=60, risk_free=rf)
    assert (frontier["sharpe"] <= best + 1e-7).all()
    cloud = O.random_portfolios(mu, cov, n=4000, risk_free=rf, seed=1)
    assert (cloud["sharpe"] <= best + 1e-9).all()


def test_max_sharpe_unconstrained_is_tangency(three_asset):
    mu, cov = three_asset
    rf = 0.04
    z = np.linalg.solve(cov.to_numpy(), (mu - rf).to_numpy())
    w = O.max_sharpe(mu, cov, rf, bounds=(-2.0, 3.0))
    assert np.allclose(w, z / z.sum(), atol=1e-5)


def test_frontier_is_monotone_and_starts_at_min_var(three_asset):
    mu, cov = three_asset
    f = O.efficient_frontier(mu, cov, n_points=25)
    assert np.all(np.diff(f["return"]) > 0)
    assert np.all(np.diff(f["volatility"]) > -1e-9)
    wmv = O.min_variance(cov)
    assert f["volatility"].iloc[0] == pytest.approx(O.portfolio_volatility(wmv, cov), abs=1e-9)
    assert f["return"].iloc[-1] == pytest.approx(mu.max(), abs=1e-9)
    assert set(mu.index) <= set(f.columns)


def test_infeasible_inputs_raise(three_asset):
    mu, cov = three_asset
    with pytest.raises(ValueError):
        O.min_variance(cov, bounds=(0.0, 0.2))
    with pytest.raises(ValueError):
        O.target_return(mu, cov, 0.50)
    with pytest.raises(ValueError):
        O.max_sharpe(mu, cov, risk_free=0.20)


def test_works_on_sample_data(rets):
    from portfoliolab.returns import annualise_mean, shrunk_covariance

    mu = annualise_mean(rets)
    cov = shrunk_covariance(rets)
    w = O.max_sharpe(mu, cov, 0.065)
    assert isinstance(w, pd.Series) and list(w.index) == list(rets.columns)
    assert w.sum() == pytest.approx(1.0)
