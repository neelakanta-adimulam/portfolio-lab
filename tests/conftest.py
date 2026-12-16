from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfoliolab.returns import load_prices, simple_returns

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return load_prices(ROOT / "data" / "sample" / "prices.csv")


@pytest.fixture(scope="session")
def rets(prices) -> pd.DataFrame:
    return simple_returns(prices)


@pytest.fixture()
def three_asset():
    """A small, well-conditioned annual (mu, cov) problem."""
    names = ["A", "B", "C"]
    vol = np.array([0.15, 0.20, 0.08])
    corr = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]])
    cov = pd.DataFrame(np.outer(vol, vol) * corr, index=names, columns=names)
    mu = pd.Series([0.11, 0.14, 0.07], index=names)
    return mu, cov
