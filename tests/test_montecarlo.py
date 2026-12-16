import numpy as np
import pandas as pd
import pytest

from portfoliolab import montecarlo as MC


def test_gbm_median_matches_analytic():
    mu, sigma = 0.12, 0.20
    paths = MC.simulate_gbm(mu, sigma**2, n_steps=252 * 2, n_paths=40_000, seed=11)
    sim = np.median(paths[-1])
    exact = MC.gbm_median(mu, sigma, 2.0)
    assert sim == pytest.approx(exact, rel=0.01)
    assert paths.shape == (252 * 2 + 1, 40_000)
    assert np.all(paths[0] == 1.0)


def test_gbm_mean_matches_analytic():
    mu, sigma = 0.10, 0.15
    paths = MC.simulate_gbm(mu, sigma**2, n_steps=252, n_paths=40_000, seed=5, initial=100.0)
    assert paths[-1].mean() == pytest.approx(100 * np.exp(mu), rel=0.01)


def test_seed_reproducible(three_asset):
    mu, cov = three_asset
    a = MC.simulate_gbm(mu, cov, [0.3, 0.3, 0.4], n_steps=50, n_paths=500, seed=3)
    b = MC.simulate_gbm(mu, cov, [0.3, 0.3, 0.4], n_steps=50, n_paths=500, seed=3)
    assert np.array_equal(a, b)


def test_block_bootstrap_shapes_and_values(rets):
    paths = MC.block_bootstrap(rets, n_steps=300, n_paths=200, block_size=20, seed=2)
    assert paths.shape == (301, 200)
    # every simulated step must be one of the historical portfolio returns
    port = (rets.dropna().to_numpy() @ np.full(rets.shape[1], 1 / rets.shape[1]))
    step = paths[1:] / paths[:-1] - 1
    assert np.isin(np.round(step[:, 0], 12), np.round(port, 12)).all()


def test_block_bootstrap_keeps_blocks():
    r = pd.Series(np.arange(100) / 1e4)
    paths = MC.block_bootstrap(r, n_steps=10, n_paths=1, block_size=10, seed=0)
    step = np.round(paths[1:, 0] / paths[:-1, 0] - 1, 10) * 1e4
    d = np.diff(np.round(step))
    assert np.all((d == 1) | (d == -99))  # consecutive, wrapping at the end


def test_fan_and_probabilities():
    paths = np.array([[1.0, 1.0, 1.0, 1.0], [0.9, 1.1, 0.7, 1.0], [1.2, 1.3, 0.75, 0.95]])
    fan = MC.fan_percentiles(paths)
    assert list(fan.columns) == ["p5", "p25", "p50", "p75", "p95"]
    assert fan.loc[0, "p50"] == 1.0
    assert MC.prob_drawdown_breach(paths, -0.25) == pytest.approx(0.25)
    assert MC.prob_drawdown_breach(paths, -0.05) == pytest.approx(0.75)
    assert MC.prob_terminal_loss(paths, 0.0) == pytest.approx(0.5)
