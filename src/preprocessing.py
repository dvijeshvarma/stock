import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

def add_technical_indicators(df: pd.DataFrame):
    """
    Add technical indicators using pure Pandas/Numpy (no external dependencies).
    """
    # 1. Moving Averages (Trend)
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    
    # 2. RSI (Momentum)
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI_14"] = 100 - (100 / (1 + rs))
    
    # 3. MACD (Momentum)
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    
    # 4. Bollinger Bands (Volatility)
    sma_20 = df["Close"].rolling(window=20).mean()
    std_20 = df["Close"].rolling(window=20).std()
    df["BBU_20"] = sma_20 + (std_20 * 2)
    df["BBL_20"] = sma_20 - (std_20 * 2)
    
    # 5. Volume Indicators
    if "Volume" in df.columns:
        # Simple OBV implementation
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        
    return df

def preprocess_data(df: pd.DataFrame, target_col: str = 'Close', sequence_length: int = 60):
    """
    Preprocess data with custom indicators and multi-feature scaling.
    """
    # 1. Fill missing price values
    df[target_col] = df[target_col].ffill()
    
    # 2. Add Technical Indicators
    df_with_features = add_technical_indicators(df.copy())
    
    # 3. Drop rows with NaN (from rolling calculations)
    df_with_features.dropna(inplace=True)
    
    if df_with_features.empty:
        raise ValueError("Dataset is empty after adding indicators. Ensure you have at least 50+ rows of data.")
        
    # 4. Scale multi-feature data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df_with_features)
    
    # 5. Create sequences
    target_idx = df_with_features.columns.get_loc(target_col)
    
    X, y = [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i, :])
        y.append(scaled_data[i, target_idx])
        
    return np.array(X), np.array(y), scaler, df_with_features.columns.tolist()

def save_scaler(scaler, ticker: str, output_dir: str = "scalers"):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    file_path = os.path.join(output_dir, f"{ticker}_scaler.pkl")
    joblib.dump(scaler, file_path)
    return file_path

def split_data(X, y, train_split: float = 0.8):
    split_idx = int(len(X) * train_split)
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]
