import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

def calculate_metrics(y_true, y_pred):
    """
    Calculate performance metrics: MAE, RMSE, MAPE, R2.
    """
    # 1. MAE
    mae = mean_absolute_error(y_true, y_pred)
    
    # 2. RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 3. MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # 4. R2 Score
    r2 = r2_score(y_true, y_pred)
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }

def print_evaluation(metrics: dict, ticker: str):
    """
    Pretty print evaluation results.
    """
    print(f"\n--- Evaluation Metrics for {ticker} ---")
    print(f"Mean Absolute Error (MAE): {metrics['MAE']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f}")
    print(f"Mean Absolute Percentage Error (MAPE): {metrics['MAPE']:.4f}%")
    print(f"R-squared Score (R2): {metrics['R2']:.4f}")

if __name__ == "__main__":
    # Test evaluation
    y_true = np.array([150, 152, 155, 149])
    y_pred = np.array([148, 153, 154, 150])
    metrics = calculate_metrics(y_true, y_pred)
    print_evaluation(metrics, "TEST")
