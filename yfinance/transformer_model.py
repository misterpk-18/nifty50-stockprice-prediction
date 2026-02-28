
# /// CELL 0: Imports & Seed ///
import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
import random
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import time
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)
# Revert to CPU to match original notebook behavior (which lacked MPS check)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Generate timestamp for plot filenames
timestamp = int(time.time())
print(f"Timestamp for plots: {timestamp}")

# Get script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# /// CELL 1-5: Data Loading ///
# Download Apple (AAPL) stock price data
print("Downloading APPL data...")
# Revert to default yfinance behavior
data_25 = yf.download("AAPL", start="2020-01-01", end="2025-01-01")
data_23 = yf.download("AAPL", start="2020-01-01", end="2023-01-01")

print("\n #####################################################################\n")
print(data_25.head())
print("Total number data points (2025):", len(data_25))
print("Total number of data points till 2023: ", len(data_23))

# Prepare original values for plotting/comparison
original_value_2023 = data_23[["Close"]].values.reshape(-1)
original_value_2025 = data_25[["Close"]].values.reshape(-1)

# /// CELL 14, 15, 16: Preprocessing ///
# Use data_23 for training
data = data_23[['Close']]
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)
print("Scaled data length:", len(scaled_data))

def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i+time_step, 0])
    return np.array(X), np.array(y)

time_step = 60
X, y = create_dataset(scaled_data, time_step)
print("X shape:", X.shape, "y shape:", y.shape)

X = X.reshape(X.shape[0], X.shape[1], 1)
X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, time_step, 1).to(device)
y_tensor = torch.tensor(y, dtype=torch.float32).reshape(-1, 1).to(device)


# /// CELL 28: Model Definition (Transformer) ///
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0)/d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class StockTransformer(nn.Module):
    def __init__(self, feature_size=1, d_model=64, num_layers=4, nhead=8, pred_len=1):
        super().__init__()
        self.pred_len = pred_len

        # Input embedding (for 1 feature ➝ 64 dim)
        self.input_fc = nn.Linear(feature_size, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.3,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output regression head
        self.output_fc = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, pred_len)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.input_fc.weight)
        for p in self.output_fc:
            if isinstance(p, nn.Linear):
                nn.init.xavier_uniform_(p.weight)

    def forward(self, x):
        x = self.input_fc(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        out = self.output_fc(x)
        return out


# /// CELL 29: Training ///
model = StockTransformer(feature_size=1, pred_len=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

print("Starting training for 200 epochs...")
for epoch in range(200):
    model.train()
    optimizer.zero_grad()

    pred = model(X_tensor)
    loss = criterion(pred, y_tensor)
    loss.backward()
    optimizer.step()
    scheduler.step()

    print("Epoch: ", epoch, "Loss: ", loss.item())


# /// CELL 30: Prediction (Validation on Training Data) ///
model.eval()
with torch.no_grad():
    predictions = model(X_tensor).cpu().numpy()
predicted_prices = scaler.inverse_transform(predictions)
actual_prices = scaler.inverse_transform(y.reshape(-1, 1))


# /// CELL 31: Plotting Prediction ///
plt.figure(figsize=(12,6))
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.title("Transformer Stock Price Prediction")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(script_dir, f"transformer_prediction_{timestamp}.png"))
# plt.show()
plt.close()


# /// CELL 32: Evaluation Metrics ///
mse = mean_squared_error(actual_prices, predicted_prices)
rmse = np.sqrt(mse)
print("MSE:", mse)
print("RMSE:", rmse)


# /// CELL 33: Future Prediction Setup ///
last_60 = scaled_data[-60:]
input_seq = last_60.reshape(1, 60, 1)

model.eval()
future_predictions = []
print("Predicting future 502 steps...")

for _ in range(502):
    inp = torch.tensor(input_seq, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(inp).cpu().numpy()
    future_predictions.append(pred[0][0])
    input_seq = np.append(input_seq[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))
print("First 5 future predictions:")
print(future_predictions[:5])

# /// CELL 34: Plot Future Predictions ///
plt.figure(figsize=(12,6))
plt.plot(future_predictions, label="Future Prediction (Next 500 Points)")
plt.xlabel("Future Time Steps")
plt.ylabel("Stock Price")
plt.title("Next 500 Stock Price Predictions using Transformer")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(script_dir, f"transformer_future_{timestamp}.png"))
# plt.show()
plt.close()


# /// CELL 35: Compare with Original (2025 Data) ///
number_of_timepoints = np.arange(1, len(data_25)+1)
plt.figure(figsize=(12,6))
plt.plot(number_of_timepoints, original_value_2025, marker='o', linewidth=2, label='Original')
plt.plot(number_of_timepoints[len(original_value_2023):], future_predictions, linewidth=2, label='Pred')
plt.xlabel("Time Points")
plt.ylabel("Stocks Prices")
plt.title("Stocks prices vs Time Stamps")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(script_dir, f"transformer_compare_{timestamp}.png"))
# plt.show()
plt.close()


# /// CELL 36: Future Evaluation ///
y_true = original_value_2025[len(original_value_2023):]
y_pred = future_predictions

min_len = min(len(y_true), len(y_pred))
y_true = y_true[:min_len]
y_pred = y_pred[:min_len]

mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
print("Future Mean Squared Error (MSE):", mse)
print("Future Mean Squared Error (RMSE):", rmse)
