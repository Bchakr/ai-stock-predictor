from src.utils import load_model


def predict_latest(df, feature_columns):
    model = load_model("models/stock_model.pkl")

    latest_row = df.iloc[-1:][feature_columns]
    prediction = model.predict(latest_row)[0]
    probability = model.predict_proba(latest_row)[0]

    label = "UP" if prediction == 1 else "DOWN"

    print("\nLatest Prediction:")
    print(f"Prediction: {label}")
    print(f"Probability Down: {probability[0]:.4f}")
    print(f"Probability Up:   {probability[1]:.4f}")
    
    return {
        "prediction": label,
        "probability_down": float(probability[0]),
        "probability_up": float(probability[1])
    }