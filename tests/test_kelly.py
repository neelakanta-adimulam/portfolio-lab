import numpy as np
import pytest

from portfoliolab import kelly as K


def test_even_money_known_value():
    assert K.kelly_fraction(0.6, 1.0, 1.0) == pytest.approx(0.2)
    assert K.kelly_risk_fraction(0.6, 1.0, 1.0) == pytest.approx(0.2)


def test_general_win_loss_hand_computed():
    # p = 0.55, win 6%, loss 3%: f* = 0.55/0.03 - 0.45/0.06 = 18.333 - 7.5 = 10.8333
    assert K.kelly_fraction(0.55, 0.06, 0.03) == pytest.approx(0.55 / 0.03 - 0.45 / 0.06)
    assert K.kelly_fraction(0.55, 0.06, 0.03) == pytest.approx(10.833333, rel=1e-6)
    # p = 0.4, win 50%, loss 20%: f* = 0.4/0.2 - 0.6/0.5 = 2.0 - 1.2 = 0.8
    assert K.kelly_fraction(0.4, 0.5, 0.2) == pytest.approx(0.8)
    # The textbook b-form is the amount at risk: f* x L
    assert K.kelly_risk_fraction(0.4, 0.5, 0.2) == pytest.approx(0.8 * 0.2)


def test_textbook_form_only_matches_when_loss_is_one():
    p, w = 0.55, 1.5
    assert K.kelly_fraction(p, w, 1.0) == pytest.approx(K.kelly_risk_fraction(p, w, 1.0))
    assert K.kelly_fraction(p, w, 0.5) != pytest.approx(K.kelly_risk_fraction(p, w, 0.5))


@pytest.mark.parametrize("p,win,loss", [(0.6, 1.0, 1.0), (0.4, 0.5, 0.2), (0.53, 0.02, 0.015)])
def test_growth_curve_peaks_at_f_star(p, win, loss):
    f_star = K.kelly_fraction(p, win, loss)
    curve = K.growth_curve(p, win, loss, n=20001)
    peak = curve.loc[curve["growth"].idxmax(), "fraction"]
    step = curve["fraction"].iloc[1] - curve["fraction"].iloc[0]
    assert peak == pytest.approx(f_star, abs=step)
    eps = 1e-4 * max(f_star, 1e-3)
    g = K.growth_rate
    assert g(f_star, p, win, loss) > g(f_star - eps, p, win, loss)
    assert g(f_star, p, win, loss) > g(f_star + eps, p, win, loss)


def test_growth_rate_ruin_and_negative_edge():
    assert K.growth_rate(1.0, 0.6, 1.0, 1.0) == -np.inf
    assert K.kelly_fraction(0.4, 1.0, 1.0) < 0
    assert K.growth_rate(0.0, 0.6, 1.0, 1.0) == 0.0


def test_fractional_kelly():
    assert K.fractional_kelly(0.2, 0.5) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        K.fractional_kelly(0.2, 0.0)


def test_kelly_from_trades():
    trades = [0.06, 0.06, 0.06, -0.03, -0.03]  # p = 0.6, W = 6%, L = 3%
    est = K.kelly_from_trades(trades)
    assert est.p == pytest.approx(0.6)
    assert est.odds == pytest.approx(2.0)
    assert est.f_star == pytest.approx(0.6 / 0.03 - 0.4 / 0.06)
    assert est.risk_fraction == pytest.approx(0.6 - 0.4 / 2.0)


def test_continuous_kelly_single_asset():
    mu, sigma, r = 0.12, 0.2, 0.05
    f = K.continuous_kelly([mu], [[sigma**2]], r)
    assert f[0] == pytest.approx((mu - r) / sigma**2)


def test_continuous_kelly_multi_asset_maximises_growth(three_asset):
    mu, cov = three_asset
    f = K.continuous_kelly(mu, cov, 0.04).to_numpy()
    g0 = K.continuous_growth_rate(f, mu, cov, 0.04)
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert g0 >= K.continuous_growth_rate(f + rng.normal(0, 0.05, 3), mu, cov, 0.04)


def test_bad_inputs():
    with pytest.raises(ValueError):
        K.kelly_fraction(1.2, 1.0, 1.0)
    with pytest.raises(ValueError):
        K.kelly_fraction(0.5, 1.0, 0.0)
