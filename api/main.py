from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data_ingestion import get_data
from src.preprocessing import add_technical_indicators
from src.predict import load_model_and_scaler, predict_next_days
from src.train import train_model
from dotenv import load_dotenv
import uvicorn

load_dotenv()

app = FastAPI(title="StockVision AI API (PyTorch Edition)", version="3.0.0")

class PredictionRequest(BaseModel):
    ticker: str
    source: str = 'yfinance'
    forecast_days: int = 30
    sequence_length: int = 60

class PredictionResponse(BaseModel):
    ticker: str
    forecast: List[float]
    dates: List[str]
    confidence: str

@app.post("/train/{ticker}")
def start_model_training(ticker: str):
    """Trigger on-demand training for a specific stock."""
    try:
        model, scaler = train_model(ticker)
        if model is not None:
             return {"status": "success", "message": f"Model trained for {ticker}", "ticker": ticker}
        else:
             raise HTTPException(status_code=500, detail=f"Training failed for {ticker}. Check logs.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat(), "framework": "PyTorch"}

@app.get("/stocks/history")
def get_stock_history(ticker: str, days: int = 365, source: str = 'yfinance'):
    """Fetch history with technical indicators."""
    massive_key = os.getenv("MASSIVE_API_KEY")
    av_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    
    # Fetch data (Fixed multi-source logic)
    massive_key = os.getenv("MASSIVE_API_KEY")
    av_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    
    df = get_data(ticker, source=source, massive_key=massive_key, av_key=av_key)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {ticker} from {source}")
        
    # Crucial: Always add technical indicators for the dashboard subplots
    df_with_ti = add_technical_indicators(df.copy())
    history = df_with_ti.reset_index()
    date_col = 'Date' if 'Date' in history.columns else history.columns[0]
    history['Date'] = history[date_col].dt.strftime('%Y-%m-%d')
    return history.tail(days).to_dict(orient='records')

@app.post("/predict", response_model=PredictionResponse)
def run_prediction(request: PredictionRequest):
    """Run advanced PyTorch LSTM inference."""
    try:
        # 1. Fetch live data for indicator padding
        massive_key = os.getenv("MASSIVE_API_KEY")
        av_key = os.getenv("ALPHA_VANTAGE_API_KEY")
        
        df = get_data(request.ticker, source=request.source, 
                     massive_key=massive_key, av_key=av_key)
        
        if df.empty or len(df) < 250:
            raise HTTPException(status_code=400, detail="Insufficient data to compute technical indicators (Needs ~250 days)")
            
        # 2. Add indicators and filter for model features
        df_with_ti = add_technical_indicators(df.copy())
        
        # 3. Load model resources
        model, scaler, feature_cols = load_model_and_scaler(request.ticker)
        
        # 4. Filter for columns used by the model
        df_for_model = df_with_ti[feature_cols].copy()
        df_for_model.dropna(inplace=True)
        
        if len(df_for_model) < request.sequence_length:
            raise HTTPException(status_code=400, detail="Insufficient data after indicator calculation.")
            
        # 5. Preprocess last sequence
        last_n_days = df_for_model.tail(request.sequence_length)
        # Pass the DataFrame directly (not .values) to keep feature names
        last_sequence_scaled = scaler.transform(last_n_days)
        
        # 6. Generate forecast
        target_idx = feature_cols.index('Close')
        forecast_prices = predict_next_days(model, scaler, last_sequence_scaled, 
                                          n_days=request.forecast_days, 
                                          target_idx=target_idx)
        
        # 7. Generate dates
        last_date = df_for_model.index[-1]
        forecast_dates = [(last_date + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(request.forecast_days)]
        
        return {
            "ticker": request.ticker,
            "forecast": forecast_prices.tolist(),
            "dates": forecast_dates,
            "confidence": "high (PyTorch LSTM)"
        }
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
