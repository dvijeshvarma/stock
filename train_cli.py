import argparse
from src.train import train_model

def main():
    parser = argparse.ArgumentParser(description="StockVision AI - Yahoo Finance LSTM Training")
    parser.add_argument("ticker", type=str, help="Stock ticker symbol (e.g., AAPL, TSLA, GOOGL)")
    
    args = parser.parse_args()
    
    print(f"--- Starting Training for {args.ticker} ---")
    try:
        model, scaler = train_model(args.ticker)
        if model:
            print(f"✅ Success! Model trained and saved to models/{args.ticker}_model.pt")
    except Exception as e:
        print(f"❌ Training failed: {e}")

if __name__ == "__main__":
    main()
