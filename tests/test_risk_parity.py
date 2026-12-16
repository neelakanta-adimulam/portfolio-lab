import numpy as np
import pandas as pd
import pytest

from portfoliolab import risk_parity as RP


def test_erc_risk_contributions_equal(three_asset):
    _, cov = three_asset
    w = RP.equal_risk_contribution(cov)
    rc = RP.risk_contributions(w, cov, relative=True)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    assert np.max(np.abs(rc - 1 / 3)) < 1e-6
    abs_rc = RP.risk_contributions(w, cov)
    vol = np.sqrt(w @ cov.to_numpy() @ w)
    assert abs_rc.sum() == pytest.approx(vol)


def test_erc_on_six_asset_sample(rets):
    from portfoliolab.returns import sample_covariance

    cov = sample_covariance(rets)
    w = RP.equal_risk_contribution(cov)
    rc = RP.risk_contributions(w, cov, relative=True)
    assert np.max(np.abs(rc - 1 / 6)) < 1e-6


def test_risk_budget(three_asset):
    _, cov = three_asset
    b = np.array([0.5, 0.3, 0.2])
    w = RP.risk_budget_weights(cov, b)
    rc = RP.risk_contributions(w, cov, relative=True)
    assert np.allclose(rc, b, atol=1e-6)


def test_inverse_vol_weights():
    vol = np.array([0.1, 0.2, 0.4])
    cov = np.diag(vol**2)
    w = RP.inverse_volatility(cov)
    expected = (1 / vol) / (1 / vol).sum()
    assert np.allclose(w, expected)
    assert np.allclose(w, [4 / 7, 2 / 7, 1 / 7])


def test_erc_equals_inverse_vol_when_correlations_equal():
    vol = np.array([0.1, 0.25, 0.18, 0.05])
    corr = np.full((4, 4), 0.4) + 0.6 * np.eye(4)
    cov = np.outer(vol, vol) * corr
    assert np.allclose(RP.equal_risk_contribution(cov), RP.inverse_volatility(cov), atol=1e-8)


def test_risk_report(three_asset):
    _, cov = three_asset
    rep = RP.risk_report({"ERC": RP.equal_risk_contribution(cov), "IV": RP.inverse_volatility(cov)}, cov)
    assert rep[("ERC", "risk_share")].drop("volatility").sum() == pytest.approx(1.0)
    assert rep.loc["volatility", ("IV", "weight")] > 0
    assert isinstance(rep.columns, pd.MultiIndex)
