import os
import pandas as pd
import yfinance as yf


def download_stock_data(ticker="AAPL", start="2018-01-01", end=None):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data downloaded for ticker {ticker}")

    os.makedirs("data", exist_ok=True)
    file_path = f"data/{ticker}_stock_data.csv"
    df.to_csv(file_path)

    print(f"Saved stock data to {file_path}")
    return df