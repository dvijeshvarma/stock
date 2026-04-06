import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime, timedelta
from src.data_ingestion import fetch_yfinance_data, save_raw_data
from src.preprocessing import preprocess_data, save_scaler, split_data
from src.model import create_lstm_model, save_model
from dotenv import load_dotenv
import joblib
import logging

# 1. Setup Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"logs/training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

load_dotenv()

def train_model(ticker: str):
    """
    Train a PyTorch Multi-Feature LSTM model using Yahoo Finance with logging.
    """
    try:
        logger.info(f"START: Starting training process for {ticker}...")
        
        # 1. Ingest Data
        logger.info(f"FETCH: Fetching historical data for {ticker} from Yahoo Finance...")
        df = fetch_yfinance_data(ticker, "2015-01-01", datetime.now().strftime('%Y-%m-%d'))
        
        if df is None or df.empty:
            logger.error(f"ERROR: Could not retrieve data for {ticker}. Aborting.")
            return None
            
        logger.info(f"SUCCESS: Successfully retrieved {len(df)} rows for {ticker}.")
        save_raw_data(df, ticker)
        
        # 2. Advanced Preprocessing
        logger.info("PROCESS: Running expert feature engineering (RSI, MACD, Moving Averages)...")
        X, y, scaler, feature_cols = preprocess_data(df)
        save_scaler(scaler, ticker)
        
        logger.info(f"FEATURES: Features used: {', '.join(feature_cols)}")
        joblib.dump(feature_cols, f"models/{ticker}_features.pkl")
        
        X_train, X_test, y_train, y_test = split_data(X, y)
        
        # Convert to PyTorch Tensors
        X_train = torch.FloatTensor(X_train)
        y_train = torch.FloatTensor(y_train).view(-1, 1)
        
        train_data = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        
        # 3. Create Model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"MODEL: Initializing LSTM model on {device}...")
        model = create_lstm_model(n_features=X.shape[2]).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # 4. Training Loop
        epochs = 100
        patience = 12
        best_loss = float('inf')
        counter = 0
        
        logger.info(f"TRAIN: Training started for {epochs} epochs (Patience: {patience})...")
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            avg_loss = train_loss / len(train_loader)
            
            # Early Stopping and Checkpointing
            if avg_loss < best_loss:
                best_loss = avg_loss
                counter = 0
                save_model(model, ticker)
            else:
                counter += 1
                
            if (epoch + 1) % 5 == 0:
                logger.info(f"STEP: Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.6f}")
                
            if counter >= patience:
                logger.warning(f"STOP: Early stopping triggered at epoch {epoch+1}.")
                break
        
        logger.info(f"RESULT: Training complete! Best Loss: {best_loss:.6f}")
        return model, scaler

    except Exception as e:
        logger.error(f"CRITICAL: An error occurred during training: {str(e)}", exc_info=True)
        return None

if __name__ == "__main__":
    train_model("AAPL")
