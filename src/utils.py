import os
import joblib


def save_model(model, path: str):
    """
    Save a trained model to disk
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    """
    Load a saved model
    """
    return joblib.load(path)