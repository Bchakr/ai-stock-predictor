# AI Stock Predictor

A full-stack machine learning web app that predicts next-day Apple stock movement using historical market data, feature engineering, and a Random Forest classifier.

## Tech Stack
- FastAPI
- Pandas
- Scikit-learn
- yFinance
- Jinja2
- HTML/CSS

## Features
- Downloads stock data
- Engineers time-series features
- Trains a model
- Predicts next-day movement
- Displays results in a web UI

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
python -m uvicorn app.api:app --reload
