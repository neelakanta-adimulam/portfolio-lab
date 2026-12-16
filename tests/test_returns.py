import numpy as np
import pandas as pd
import pytest

from portfoliolab import returns as R


def test_simple_and_log_returns():
    p = pd.Series([100.0, 110.0, 99.0])
    assert np.allclose(R.simple_returns(p), [0.10, -0.10])
    assert np.allclose(R.log_returns(p), np.log([1.1, 0.9]))


def test_annualisation_uses_periods_per_year():
    r = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert R.annualise_mean(r, 12) == pytest.approx(r.mean() * 12)
    assert R.annualise_vol(r, 52) == pytest.approx(r.std(ddof=1) * np.sqrt(52))


def test_sample_data_shape(prices):
    assert list(prices.columns) == ["Large Cap", "Mid Cap", "IT", "Banks", "Gold", "G-Sec 10Y"]
    assert len(prices) > 2000
    assert (prices > 0).all().all()


def test_constant_correlation_target():
    cov = np.array([[0.04, 0.006, 0.0], [0.006, 0.09, 0.018], [0.0, 0.018, 0.01]])
    f = R.constant_correlation_target(cov)
    corr = R.cov_to_corr(f)
    off = corr[~np.eye(3, dtype=bool)]
    assert np.allclose(off, off[0])  # every correlation the same
    assert np.allclose(np.diag(f), np.diag(cov))  # variances kept
    # correlations are 0.006/(0.2*0.3) = 0.1, 0.0 and 0.018/(0.3*0.1) = 0.6
    rbar = (0.1 + 0.0 + 0.6) / 3
    assert off[0] == pytest.approx(rbar)


def test_shrinkage_endpoints_and_auto(rets):
    s0 = R.shrunk_covariance(rets, intensity=0.0)
    assert np.allclose(s0, R.sample_covariance(rets))
    s1 = R.shrunk_covariance(rets, intensity=1.0)
    assert np.allclose(s1, R.constant_correlation_target(R.sample_covariance(rets).to_numpy()))
    delta = R.shrinkage_intensity(rets)
    assert 0.0 <= delta <= 1.0
    auto = R.shrunk_covariance(rets, intensity="auto")
    assert np.all(np.linalg.eigvalsh(auto) > 0)
    with pytest.raises(ValueError):
        R.shrunk_covariance(rets, intensity=1.5)


def test_auto_shrinkage_larger_for_short_samples():
    rng = np.random.default_rng(3)
    # Correlations that are far from equal, so the target is biased and a
    # long sample should lean on the sample covariance instead.
    corr = np.array([[1.0, 0.8, 0.1, 0.0], [0.8, 1.0, 0.2, -0.1], [0.1, 0.2, 1.0, 0.6], [0.0, -0.1, 0.6, 1.0]])
    cov = np.kron(np.eye(2), corr) * 0.5 + 0.5 * np.eye(8)
    x_short = rng.multivariate_normal(np.zeros(8), cov, size=20)
    x_long = rng.multivariate_normal(np.zeros(8), cov, size=5000)
    assert R.shrinkage_intensity(x_long) < 0.1
    assert R.shrinkage_intensity(x_short) > R.shrinkage_intensity(x_long)
