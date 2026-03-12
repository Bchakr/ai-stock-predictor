from src.data_loader import download_stock_data
from src.feature_engineering import create_features
from src.train_model import train_model
from src.predict import predict_latest


def main():
    print("Downloading stock data...")
    df = download_stock_data("AAPL")

    print("Creating features...")
    df = create_features(df)

    print("Training model...")
    _, feature_columns = train_model(df)

    print("Making latest prediction...")
    predict_latest(df, feature_columns)


if __name__ == "__main__":
    main()