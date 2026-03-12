from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pandas as pd

from src.predict import predict_latest
from src.feature_engineering import create_features

app = FastAPI(title="AI Stock Predictor")

templates = Jinja2Templates(directory="app/templates")
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/predict")
def predict():
    df = pd.read_csv("data/AAPL_stock_data.csv")
    df = create_features(df)

    feature_columns = [
        "Return_1","Return_5","Return_10",
        "SMA_5","SMA_10","SMA_20",
        "Volatility_5","Volatility_10",
        "Close_Lag_1","Close_Lag_2",
        "Volume_Lag_1","Volume_Lag_2"
    ]

    return predict_latest(df, feature_columns)