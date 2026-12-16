"""Download real daily prices for the six buckets with yfinance.

    pip install yfinance
    python scripts/fetch_data.py --start 2018-01-01 --out data/real/prices.csv
    portfoliolab report data/real/prices.csv

Run this on your own machine. The repo ships only simulated data.

Check the tickers before you trust the output. Yahoo symbols for Indian
indices and ETFs change from time to time, some series have gaps, and the
ETFs below have shorter histories than the indices. Index levels are price
indices (no dividends), while the ETFs' adjusted closes include
distributions, so returns are not perfectly like for like.
"""

from __future__ import annotations

import argparse
from pathlib import Path

TICKERS = {
    "Large Cap": "^NSEI",  # NIFTY 50
    "Mid Cap": "^NSEMDCP50",  # NIFTY Midcap 50
    "IT": "^CNXIT",  # NIFTY IT
    "Banks": "^NSEBANK",  # NIFTY Bank
    "Gold": "GOLDBEES.NS",  # Nippon India ETF Gold BeES
    "G-Sec 10Y": "LTGILTBEES.NS",  # Nippon long-term gilt ETF; SETF10GILT.NS is an alternative
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", default="data/real/prices.csv")
    args = parser.parse_args()

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("yfinance is not installed: pip install yfinance") from exc

    frames = {}
    for bucket, ticker in TICKERS.items():
        df = yf.download(ticker, start=args.start, end=args.end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"  {bucket:10s} {ticker:15s} no data, check the ticker")
            continue
        close = df["Close"]
        if hasattr(close, "columns"):  # newer yfinance returns a one-column frame
            close = close.iloc[:, 0]
        frames[bucket] = close.rename(bucket)
        print(f"  {bucket:10s} {ticker:15s} {close.index[0].date()} to {close.index[-1].date()}")

    if not frames:
        raise SystemExit("nothing downloaded")
    import pandas as pd

    prices = pd.concat(frames.values(), axis=1).sort_index()
    # Keep days where every bucket traded; forward-fill single-day holes first.
    prices = prices.ffill(limit=1).dropna()
    prices.index.name = "Date"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prices.round(4).to_csv(out)
    print(f"wrote {out}: {len(prices)} rows, {prices.index[0].date()} to {prices.index[-1].date()}")


if __name__ == "__main__":
    main()
