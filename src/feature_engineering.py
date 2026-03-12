import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove duplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    needed_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[needed_cols].copy()

    # Force numeric conversion
    df[needed_cols] = df[needed_cols].apply(pd.to_numeric, errors="coerce")

    # Drop rows with bad values
    df = df.dropna()

    df["Return_1"] = df["Close"].pct_change()
    df["Return_5"] = df["Close"].pct_change(5)
    df["Return_10"] = df["Close"].pct_change(10)

    df["SMA_5"] = df["Close"].rolling(5).mean()
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()

    df["Volatility_5"] = df["Close"].rolling(5).std()
    df["Volatility_10"] = df["Close"].rolling(10).std()

    df["Close_Lag_1"] = df["Close"].shift(1)
    df["Close_Lag_2"] = df["Close"].shift(2)
    df["Volume_Lag_1"] = df["Volume"].shift(1)
    df["Volume_Lag_2"] = df["Volume"].shift(2)

    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    return df.dropna()