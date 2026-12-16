from pathlib import Path

from portfoliolab.cli import build_report, main

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "prices.csv"


def test_build_report(prices):
    w, m = build_report(prices)
    assert list(w.columns) == ["Min variance", "Max Sharpe", "Risk parity", "Inverse vol"]
    assert (abs(w.sum() - 1) < 1e-9).all()
    assert "Sharpe" in m.index


def test_main_prints(capsys):
    assert main(["report", str(SAMPLE)]) == 0
    out = capsys.readouterr().out
    assert "Max Sharpe" in out and "Risk parity" in out
