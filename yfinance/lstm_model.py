
# /// CELL 0: Imports & Seed ///
import torch
import torch.nn as nn
import torch.optim as optim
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
# Revert to default yfinance behavior (auto_adjust=True usually) to match original code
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

# /// CELL 17: Model Definition ///
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        # Dense layers after LSTM
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

        # Better weight initialization
        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, x):
        o, _ = self.lstm(x)
        out = o[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

# /// CELL 20: Training ///
epochs = 500
model = StockLSTM().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
model.train()

print(f"Starting training for {epochs} epochs...")
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/{epochs}  Loss: {loss.item():.6f}")

# /// CELL 21: Prediction (Validation on Training Data) ///
model.eval()
with torch.no_grad():
    predictions = model(X_tensor).cpu().numpy()

predicted_prices = scaler.inverse_transform(predictions)
actual_prices = scaler.inverse_transform(y.reshape(-1, 1))

# /// CELL 22: Plotting Prediction ///
plt.figure(figsize=(12,6))
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.xlabel("Time")
plt.ylabel("Stock Price")
plt.title("LSTM Stock Price Prediction")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(script_dir, f"lstm_prediction_{timestamp}.png"))
# plt.show()
plt.close()

# /// CELL 23: Evaluation Metrics ///
mse = mean_squared_error(actual_prices, predicted_prices)
rmse = np.sqrt(mse)
print("MSE:", mse)
print("RMSE:", rmse)

# /// CELL 24: Future Prediction Setup ///
last_60 = scaled_data[-60:]
input_seq = last_60.reshape(1, 60, 1)

# /// CELL 25: Future Prediction Loop ///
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

# /// CELL 26: Plot Future Predictions ///
plt.figure(figsize=(12,6))
plt.plot(future_predictions, label="Future Prediction (Next 500 Points)")
plt.xlabel("Future Time Steps")
plt.ylabel("Stock Price")
plt.title("Next 500 Stock Price Predictions using LSTM")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(script_dir, f"lstm_future_{timestamp}.png"))
# plt.show()
plt.close()

# /// CELL 27: Compare with Original (2025 Data) ///
number_of_timepoints = np.arange(1, len(data_25)+1)
plt.figure(figsize=(12,6))
plt.plot(number_of_timepoints, original_value_2025, marker='o', linewidth=2, label='Original')
# Note: aligning future predictions after the training data (2023)
plt.plot(number_of_timepoints[len(original_value_2023):], future_predictions, linewidth=2, label='Pred')
plt.xlabel("Time Points")
plt.ylabel("Stocks Prices")
plt.title("Stocks prices vs Time Stamps")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(script_dir, f"lstm_compare_{timestamp}.png"))
# plt.show()
plt.close()

# /// CELL 28: Future Evaluation ///
y_true = original_value_2025[len(original_value_2023):]
y_pred = future_predictions
# Truncate to match lengths if necessary (though logic suggests they should match 502 vs diff)
min_len = min(len(y_true), len(y_pred))
y_true = y_true[:min_len]
y_pred = y_pred[:min_len]

mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
print("Future Mean Squared Error (MSE):", mse)
print("Future Mean Squared Error (RMSE):", rmse)
