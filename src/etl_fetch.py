import os

import pandas as pd
import yfinance as yf

RAW_PATH = os.getenv("RAW_DATA_PATH", "data/raw/btc.csv")


def fetch_btc(start="2018-01-01"):
    df = yf.download("BTC-USD", start=start, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("No data returned from yfinance")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    return df


def main():
    df = fetch_btc()
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    df.to_csv(RAW_PATH)
    first, last = df.index.min().date(), df.index.max().date()
    print(f"Saved {len(df)} rows to {RAW_PATH} ({first} to {last})")


if __name__ == "__main__":
    main()
