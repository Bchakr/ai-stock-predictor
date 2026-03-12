import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from src.utils import save_model


def train_model(df: pd.DataFrame):
    feature_columns = [
        "Return_1", "Return_5", "Return_10",
        "SMA_5", "SMA_10", "SMA_20",
        "Volatility_5", "Volatility_10",
        "Close_Lag_1", "Close_Lag_2",
        "Volume_Lag_1", "Volume_Lag_2"
    ]

    X = df[feature_columns]
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    save_model(model, "models/stock_model.pkl")
    print("Model saved to models/stock_model.pkl")

    return model, feature_columns