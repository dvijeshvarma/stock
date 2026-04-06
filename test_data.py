import os
import pandas as pd
from dotenv import load_dotenv
from src.data_ingestion import get_data

# 1. Load Keys
load_dotenv()

def test_all_keys(ticker="AAPL"):
    print(f"\n--- 🛡️ StockVision API Key Verification System ---")
    print(f"Testing connectivity for ticker: {ticker}\n")

    sources = [
        {"name": "Yahoo Finance", "source": "yfinance", "key_env": None},
        {"name": "Alpha Vantage", "source": "alphavantage", "key_env": "ALPHA_VANTAGE_API_KEY"},
        {"name": "Massive (Polygon.io)", "source": "massive", "key_env": "MASSIVE_API_KEY"}
    ]

    for s in sources:
        print(f"📡 Testing {s['name']}...")
        
        # Get Keys
        av_key = os.getenv("ALPHA_VANTAGE_API_KEY")
        massive_key = os.getenv("MASSIVE_API_KEY")
        
        try:
            # Attempt to fetch data
            df = get_data(ticker, source=s['source'], massive_key=massive_key, av_key=av_key)
            
            if not df.empty:
                print(f"✅ Success! Fetched {len(df)} rows. Last Price: ${df['Close'].iloc[-1]:.2f}")
            else:
                print(f"❌ Failed! Source returned empty data. Check for 'None' in .env or API limits.")
        except Exception as e:
            print(f"🚫 Critical Error: {str(e)}")
        print("-" * 40)

if __name__ == "__main__":
    test_all_keys()
