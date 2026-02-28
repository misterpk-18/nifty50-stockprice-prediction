
# /// CELL 0: Imports & Seed ///
import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import time
import os
import json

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
# Revert to CPU to match original notebook behavior 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Generate timestamp for plot filenames
timestamp = int(time.time())
print(f"Timestamp for plots: {timestamp}")

# Get script directory
script_dir = os.path.dirname(os.path.abspath(__file__))


# /// CELL 1-5: Data Loading & Preprocessing ///
csv_path = os.path.join(os.path.dirname(script_dir), "data", "NIFTY 50_minute.csv")
print(f"Loading data from {csv_path}...")

# Load CSV
df = pd.read_csv(csv_path)
df.columns = [c.lower() for c in df.columns]

# Parse dates and set index
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Resample to Daily frequency, taking the last 'close' of the day
daily_df = df['close'].resample('1D').last().dropna()
print("Total daily data points:", len(daily_df))

# Filter Data
train_start = "2020-10-01"
train_end = "2024-12-31"
test_start = "2025-01-01"
test_end = "2025-01-31"

train_data = daily_df.loc[train_start:train_end]
test_data = daily_df.loc[test_start:test_end]

print("Train Data points (Oct 2020 - Dec 2024):", len(train_data))
print("Test Data points (Jan 2025):", len(test_data))

if len(train_data) == 0:
    raise ValueError("No training data found in specified range!")

# --- PLOT 1: Train and Test Split ---
plt.figure(figsize=(12, 6))
plt.plot(train_data.index, train_data.values, label='Train (2020-2024)')
plt.plot(test_data.index, test_data.values, label='Test (Jan 2025)', color='orange')
plt.xlabel("Date")
plt.ylabel("Nifty Price")
plt.title("Plot 1: Nifty Data Split (Train vs Test)")
plt.legend()
plt.grid(True)
save_path_split = os.path.join(script_dir, f"transformer_plot1_split_{timestamp}.png")
plt.savefig(save_path_split)
plt.close()
print(f"Saved Plot 1 to: {save_path_split}")


# Scaling
data_train = train_data.values.reshape(-1, 1)
scaler = MinMaxScaler(feature_range=(0,1))
scaled_train_data = scaler.fit_transform(data_train)

time_step = 60
full_dataset = pd.concat((train_data[-time_step:], test_data), axis=0)
full_dataset_values = full_dataset.values.reshape(-1, 1)
scaled_full_test = scaler.transform(full_dataset_values)

def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i+time_step, 0])
    return np.array(X), np.array(y)

# Train Sequences
X_train, y_train = create_dataset(scaled_train_data, time_step)
print("X_train shape:", X_train.shape, "y_train shape:", y_train.shape)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)

# Test Sequences
X_test = []
y_test = [] 
for i in range(len(test_data)):
    X_test.append(scaled_full_test[i : i+time_step, 0])
    y_test.append(scaled_full_test[i+time_step, 0])

X_test = np.array(X_test)
y_test = np.array(y_test)
print("X_test shape:", X_test.shape, "y_test shape:", y_test.shape)

X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)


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
        self.input_fc = nn.Linear(feature_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=0.3,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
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

# /// Training ///
model = StockTransformer(feature_size=1, pred_len=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

print("Starting training for 200 epochs...")
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    pred = model(X_train_tensor)
    loss = criterion(pred, y_train_tensor)
    loss.backward()
    optimizer.step()
    scheduler.step()
    if (epoch+1) % 20 == 0:
        print("Epoch: ", epoch, "Loss: ", loss.item())

# /// Prediction on Test Data (Jan 2025) ///
model.eval()
with torch.no_grad():
    predictions = model(X_test_tensor).cpu().numpy()
    # Also get predictions for Training data for full plot
    train_predictions_scaled = model(X_train_tensor).cpu().numpy()

predicted_prices = scaler.inverse_transform(predictions)
actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))
predicted_train_prices = scaler.inverse_transform(train_predictions_scaled)

# --- PLOT 2: Predicted and Actual (Full Data Context) ---
plt.figure(figsize=(12, 6))
# Plot Full Actual Data
full_date_index = train_data.index.append(test_data.index)
full_values = np.concatenate((train_data.values, test_data.values))

plt.plot(full_date_index, full_values, label='Actual Data (Full History)', color='blue', alpha=0.6)
# Plot Predictions (Test Only)
plt.plot(test_data.index, predicted_prices, label='Predicted (Test Only)', color='red', linewidth=2)

plt.xlabel("Date")
plt.ylabel("Nifty Price")
plt.title("Plot 2: Actual (Full) vs Predicted (Test)")
plt.legend()
plt.grid(True)
save_path_full = os.path.join(script_dir, f"transformer_plot2_full_{timestamp}.png")
plt.savefig(save_path_full)
plt.close()
print(f"Saved Plot 2 to: {save_path_full}")


# --- PLOT 3: Day-wise Test Data (Zoomed In) ---
plt.figure(figsize=(12, 6))
plt.plot(test_data.index, actual_prices, 'b-o', label="Actual Price (Jan 2025)")
plt.plot(test_data.index, predicted_prices, 'r--x', label="Predicted Price")

plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))
plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=1))
plt.gcf().autofmt_xdate()

plt.xlabel("Date (Jan 2025)")
plt.ylabel("Nifty Price")
plt.title("Plot 3: Day-wise Actual vs Predicted (Jan 2025)")
plt.legend()
plt.grid(True)
save_path_day = os.path.join(script_dir, f"transformer_plot3_daywise_{timestamp}.png")
plt.savefig(save_path_day)
plt.close()
print(f"Saved Plot 3 to: {save_path_day}")

# --- PLOT 4: Overall True vs Predicted (Full Train + Test) ---
# Align Training predictions: 
full_pred_array = np.empty_like(full_values)
full_pred_array[:] = np.nan

valid_train_preds_count = len(predicted_train_prices)
# Start index in full array = time_step
full_pred_array[time_step : time_step + valid_train_preds_count] = predicted_train_prices.flatten()

# Test part
train_len = len(train_data)
test_start_idx = train_len
full_pred_array[test_start_idx : test_start_idx + len(predicted_prices)] = predicted_prices.flatten()

plt.figure(figsize=(12, 6))
plt.plot(full_date_index, full_values, label='Overall True (Actual)', color='blue', alpha=0.6)
plt.plot(full_date_index, full_pred_array, label='Overall Predicted', color='green', alpha=0.7, linestyle='--')

plt.xlabel("Date")
plt.ylabel("Nifty Price")
plt.title("Plot 4: Overall True vs Predicted (Complete Data)")
plt.legend()
plt.grid(True)
save_path_overall = os.path.join(script_dir, f"transformer_plot4_overall_{timestamp}.png")
plt.savefig(save_path_overall)
plt.close()
print(f"Saved Plot 4 to: {save_path_overall}")


# /// Evaluation & Metrics Saving ///
# 1. Test Price Metrics
test_mse = mean_squared_error(actual_prices, predicted_prices)
test_rmse = np.sqrt(test_mse)

# 2. Overall Price Metrics
mask = ~np.isnan(full_pred_array)
overall_mse = mean_squared_error(full_values[mask], full_pred_array[mask])
overall_rmse = np.sqrt(overall_mse)

# 3. Test Slope Metrics
# Slope = Price[t] - Price[t-1]
test_actual_slope = np.diff(actual_prices.flatten())
test_pred_slope = np.diff(predicted_prices.flatten())
test_slope_mse = mean_squared_error(test_actual_slope, test_pred_slope)
test_slope_rmse = np.sqrt(test_slope_mse)

# 4. Overall Slope Metrics
# We take diff of the masked/sparse arrays
full_actual_slope = np.diff(full_values.flatten())
full_pred_slope = np.diff(full_pred_array.flatten())

# Mask again for slopes:
# Note: np.diff reduces size by 1. 
# We need to find indices where BOTH (t) and (t-1) were valid in pred array.
slope_mask = ~np.isnan(full_pred_slope)
overall_slope_mse = mean_squared_error(full_actual_slope[slope_mask], full_pred_slope[slope_mask])
overall_slope_rmse = np.sqrt(overall_slope_mse)


print("--- Price Metrics ---")
print("Test MSE:", test_mse)
print("Test RMSE:", test_rmse)
print("Overall MSE:", overall_mse)
print("Overall RMSE:", overall_rmse)
print("\n--- Slope Metrics ---")
print("Test Slope MSE:", test_slope_mse)
print("Test Slope RMSE:", test_slope_rmse)
print("Overall Slope MSE:", overall_slope_mse)
print("Overall Slope RMSE:", overall_slope_rmse)


# Update JSON
metrics_file = os.path.join(script_dir, "metrics.json")

# Read existing
if os.path.exists(metrics_file):
    with open(metrics_file, "r") as f:
        try:
            metrics_data = json.load(f)
        except json.JSONDecodeError:
            metrics_data = {}
else:
    metrics_data = {}

# Update for Transformer
metrics_data["transformer"] = {
    "test_mse": float(test_mse),
    "test_rmse": float(test_rmse),
    "overall_mse": float(overall_mse),
    "overall_rmse": float(overall_rmse),
    "test_slope_mse": float(test_slope_mse),
    "test_slope_rmse": float(test_slope_rmse),
    "overall_slope_mse": float(overall_slope_mse),
    "overall_slope_rmse": float(overall_slope_rmse)
}

# Write back
with open(metrics_file, "w") as f:
    json.dump(metrics_data, f, indent=4)
    print(f"Metrics saved to {metrics_file}")
