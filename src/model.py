import torch
import torch.nn as nn
import os

class StockLSTM(nn.Module):
    """
    Multi-Feature LSTM Model using PyTorch.
    Input shape: (Batch, Sequence_Length, Num_Features)
    """
    def __init__(self, n_features, hidden_dim=128, n_layers=2, output_dim=1, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        
        # LSTM Layer
        # batch_first=True means input shape is (Batch, Seq, Features)
        self.lstm = nn.LSTM(n_features, hidden_dim, n_layers, 
                            dropout=dropout, batch_first=True)
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, output_dim)
        
    def forward(self, x):
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.n_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.n_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc1(out[:, -1, :])
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

def create_lstm_model(n_features):
    """Factory to create the model."""
    return StockLSTM(n_features=n_features)

def save_model(model, ticker: str, output_dir: str = "models"):
    """Save the PyTorch model state."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    file_path = os.path.join(output_dir, f"{ticker}_model.pt")
    torch.save(model.state_dict(), file_path)
    return file_path

if __name__ == "__main__":
    # Test model instantiation
    model = StockLSTM(n_features=10)
    print(model)
    # Test forward pass with dummy data (batch=1, seq=60, feat=10)
    dummy_input = torch.randn(1, 60, 10)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
