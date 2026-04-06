import torch
import numpy as np
import joblib
import os
from src.model import StockLSTM

def load_model_and_scaler(ticker: str, models_dir: str = "models", scalers_dir: str = "scalers"):
    """
    Load saved PyTorch LSTM model, MinMaxScaler, and feature list.
    """
    model_path = os.path.join(models_dir, f"{ticker}_model.pt")
    scaler_path = os.path.join(scalers_dir, f"{ticker}_scaler.pkl")
    features_path = os.path.join(models_dir, f"{ticker}_features.pkl")
    
    if not all(os.path.exists(p) for p in [model_path, scaler_path, features_path]):
        raise FileNotFoundError(f"PyTorch resources for {ticker} not found. Please train the model first.")
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_cols = joblib.load(features_path)
    
    # Recreate model architecture and load weights
    model = StockLSTM(n_features=len(feature_cols)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    scaler = joblib.load(scaler_path)
    
    return model, scaler, feature_cols

def predict_next_days(model, scaler, last_normalized_sequence, n_days: int = 30, target_idx: int = 0):
    """
    Recursive forecasting using PyTorch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = []
    current_sequence = last_normalized_sequence.copy()
    
    # Ensure current_sequence is (Seq, Features)
    
    model.eval()
    with torch.no_grad():
        for _ in range(n_days):
            # 1. Convert to tensor and add batch dimension [1, Seq, Features]
            input_tensor = torch.FloatTensor(current_sequence).unsqueeze(0).to(device)
            
            # 2. Predict next day
            pred = model(input_tensor)
            pred_val = pred.cpu().item()
            predictions.append(pred_val)
            
            # 3. Create next time-step row
            next_row = current_sequence[-1].copy()
            next_row[target_idx] = pred_val
            
            # 4. Slide window
            current_sequence = np.append(current_sequence[1:], [next_row], axis=0)
            
    # 5. Inverse transform
    dummy_input = np.zeros((n_days, scaler.n_features_in_))
    dummy_input[:, target_idx] = np.array(predictions)
    full_inverse = scaler.inverse_transform(dummy_input)
    
    return full_inverse[:, target_idx]
