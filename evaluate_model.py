import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.predict import load_model_and_scaler
from src.data_ingestion import fetch_yfinance_data
from src.preprocessing import add_technical_indicators
from sklearn.metrics import mean_squared_error
import os

def evaluate_ticker(ticker="AAPL"):
    print(f"\n--- 🧪 StockVision AI Model Evaluation: {ticker} ---")
    
    try:
        # 1. Load Model and Scaler
        model, scaler, feature_cols = load_model_and_scaler(ticker)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 2. Fetch Fresh Data for Testing (Last 2 years)
        end_date = pd.Timestamp.now().strftime('%Y-%m-%d')
        start_date = (pd.Timestamp.now() - pd.Timedelta(days=730)).strftime('%Y-%m-%d')
        df = fetch_yfinance_data(ticker, start_date, end_date)
        
        if df.empty:
            print(f"Error: Could not fetch evaluation data for {ticker}.")
            return

        # 3. Preprocess
        df_ti = add_technical_indicators(df.copy())
        df_ti.dropna(inplace=True)
        
        # Ensure we use only the features the model was trained on
        data_filtered = df_ti[feature_cols].copy()
        scaled_data = scaler.transform(data_filtered)
        
        # 4. Create Sequences
        seq_length = 60
        X_test, y_actual = [], []
        for i in range(seq_length, len(scaled_data)):
            X_test.append(scaled_data[i-seq_length:i])
            y_actual.append(scaled_data[i, 0]) # Assuming Close is at index 0
            
        X_test, y_actual = np.array(X_test), np.array(y_actual)
        X_tensor = torch.FloatTensor(X_test).to(device)
        
        # 5. Model Inference
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(X_tensor).cpu().numpy()
            
        # 6. Inverse Scaling for Real Prices
        # Inverse transform requires same feature count
        dummy_pred = np.zeros((len(y_pred_scaled), len(feature_cols)))
        dummy_pred[:, 0] = y_pred_scaled.flatten()
        y_pred = scaler.inverse_transform(dummy_pred)[:, 0]
        
        dummy_actual = np.zeros((len(y_actual), len(feature_cols)))
        dummy_actual[:, 0] = y_actual.flatten()
        y_true = scaler.inverse_transform(dummy_actual)[:, 0]
        
        # 7. Metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        print(f"📊 Evaluation Score: RMSE = {rmse:.4f}")
        print(f"💡 (A lower RMSE indicates higher prediction accuracy)")

        # 8. Plot results
        plt.figure(figsize=(12, 6))
        plt.plot(y_true, label='Actual Price', color='#00d4ff', alpha=0.8)
        plt.plot(y_pred, label='AI Prediction', color='#ff4b4b', linestyle='--')
        plt.title(f'StockVision AI: {ticker} Prediction Accuracy')
        plt.xlabel('Time (Test Samples)')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save the plot
        os.makedirs("results", exist_ok=True)
        plot_path = f"results/{ticker}_evaluation.png"
        plt.savefig(plot_path)
        print(f"📈 Evaluation plot saved to: {plot_path}")
        plt.show()

    except FileNotFoundError:
        print(f"❌ Model for {ticker} not found. Please train it first using: py train_cli.py {ticker}")
    except Exception as e:
        print(f"🚫 Critical Error during evaluation: {e}")

if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    evaluate_ticker(ticker)
