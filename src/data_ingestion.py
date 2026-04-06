import yfinance as yf
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
try:
    from massive import RESTClient
except ImportError:
    RESTClient = None
try:
    from alpha_vantage.timeseries import TimeSeries
except ImportError:
    TimeSeries = None

def save_raw_data(df: pd.DataFrame, ticker: str, output_dir: str = "data/raw"):
    """Save raw fetched data to a CSV file for auditing/debugging."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    file_path = os.path.join(output_dir, f"{ticker}_raw.csv")
    df.to_csv(file_path)
    return file_path

def fetch_yfinance_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date)
        return df[['Close', 'Volume']] if not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def fetch_alpha_vantage_data(ticker: str, api_key: str) -> pd.DataFrame:
    """Fetch daily adjusted data from Alpha Vantage."""
    if not TimeSeries or not api_key:
        return pd.DataFrame()
        
    try:
        ts = TimeSeries(key=api_key, output_format='pandas')
        # Use 'compact' (last 100 days) which is 100% free for everyone
        data, meta_data = ts.get_daily(symbol=ticker, outputsize='compact')
        
        # Alpha Vantage returns columns as '1. open', '2. high', etc.
        data = data.rename(columns={
            '4. close': 'Close',
            '5. volume': 'Volume'
        })
        data.index = pd.to_datetime(data.index)
        return data[['Close', 'Volume']].sort_index()
    except Exception as e:
        print(f"Alpha Vantage API Error: {e}")
        return pd.DataFrame()

def fetch_massive_data(ticker: str, start_date: str, end_date: str, api_key: str) -> pd.DataFrame:
    """Fetch from Massive (formerly Polygon.io)."""
    if not RESTClient or not api_key:
        return pd.DataFrame()
    
    try:
        client = RESTClient(api_key=api_key)
        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=start_date,
            to=end_date,
            limit=50000,
        ):
            aggs.append(a)
        
        if not aggs:
            return pd.DataFrame()
            
        df = pd.DataFrame(aggs)
        df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('Date', inplace=True)
        
        # Absolute Safety Normalization
        # Detect any variation of 'Close'
        for c in ['close', 'c', 'Close', 'C']:
            if c in df.columns:
                df.rename(columns={c: 'Close'}, inplace=True)
                break
        
        # Detect any variation of 'Volume'
        for v in ['volume', 'v', 'Volume', 'V', 'vol']:
            if v in df.columns:
                df.rename(columns={v: 'Volume'}, inplace=True)
                break

        # Final Return Safety
        if 'Close' not in df.columns:
            return pd.DataFrame()
            
        if 'Volume' not in df.columns:
            df['Volume'] = 0  # Fill missing volume to avoid index errors
             
        return df[['Close', 'Volume']]
    except Exception as e:
        print(f"Massive API Error: {e}")
        return pd.DataFrame()

def load_local_data(ticker: str, file_path: str) -> pd.DataFrame:
    """Load and normalize data from local Kaggle CSVs."""
    if not os.path.exists(file_path):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(file_path)
        
        # Format 1: all_stocks_5yr.csv (Long Format: date,open,high,low,close,volume,Name)
        if 'Name' in df.columns and 'close' in df.columns:
            ticker_df = df[df['Name'] == ticker].copy()
            ticker_df['Date'] = pd.to_datetime(ticker_df['date'])
            ticker_df.set_index('Date', inplace=True)
            ticker_df = ticker_df.rename(columns={'close': 'Close', 'volume': 'Volume'})
            return ticker_df[['Close', 'Volume']]
            
        # Format 2: Stock Market Dataset.csv
        date_col = 'Date' if 'Date' in df.columns else df.columns[1]
        
        potential_price_cols = [f"{ticker}_Price", f"{ticker.capitalize()}_Price", f"{ticker}_price"]
        price_col = next((c for c in df.columns if c in potential_price_cols), None)
        
        potential_vol_cols = [f"{ticker}_Vol.", f"{ticker.capitalize()}_Vol.", f"{ticker}_volume"]
        vol_col = next((c for c in df.columns if c in potential_vol_cols), None)
        
        if price_col:
            df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
            df.set_index(date_col, inplace=True)
            df[price_col] = df[price_col].astype(str).str.replace(',', '').astype(float)
            if vol_col:
                df[vol_col] = df[vol_col].astype(str).str.replace(',', '').replace('nan', '0').astype(float)
            return df.rename(columns={price_col: 'Close', vol_col: 'Volume' if vol_col else price_col})[['Close', 'Volume'] if vol_col else ['Close']]

    except Exception as e:
        print(f"Local Load Error: {e}")
    return pd.DataFrame()

def get_data(ticker: str, source: str = 'yfinance', file_path: str = None, 
             massive_key: str = None, av_key: str = None) -> pd.DataFrame:
    """Unified entry point to get normalized stock data."""
    if source == 'local' and file_path:
        return load_local_data(ticker, file_path)
    elif source == 'massive' and massive_key:
        start = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        end = datetime.now().strftime('%Y-%m-%d')
        return fetch_massive_data(ticker, start, end, massive_key)
    elif source == 'alphavantage' and av_key:
        return fetch_alpha_vantage_data(ticker, av_key)
    else:
        # Default yfinance
        start = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        end = datetime.now().strftime('%Y-%m-%d')
        return fetch_yfinance_data(ticker, start, end)
