
# /// CELL 0: Imports & Seed ///
import torch
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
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

# Generate timestamp for plot filenames
timestamp = int(time.time())
print(f"Timestamp for plots: {timestamp}")

# Get script directory to save plots there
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

# Prepare arrays for plotting/validation
original_value_train = train_data.values
original_value_test = test_data.values


# --- PLOT 1: Train and Test Split ---
plt.figure(figsize=(12, 6))
plt.plot(train_data.index, train_data.values, label='Train (2020-2024)')
plt.plot(test_data.index, test_data.values, label='Test (Jan 2025)', color='orange')
plt.xlabel("Date")
plt.ylabel("Nifty Price")
plt.title("Plot 1: Nifty Data Split (Train vs Test)")
plt.legend()
plt.grid(True)
save_path_split = os.path.join(script_dir, f"arima_plot1_split_{timestamp}.png")
plt.savefig(save_path_split)
plt.close()
print(f"Saved Plot 1 to: {save_path_split}")


# /// CELL 6-8: ARIMA Analysis & Training ///
print("Number of training points: ", len(train_data))
ts = train_data.diff().dropna()
model = ARIMA(ts, order=(2, 1, 2))
model_fit = model.fit()

# /// CELL 9-11: Forecasting ///
forecast_steps = len(test_data)
pred = []

if forecast_steps == 0:
    print("No test data found to predict against.")
else:
    print("Number of predicted values: ", forecast_steps)
    forecast = model_fit.forecast(steps=forecast_steps)
    pred_mean = forecast.values
    
    # Reconstruct predictions from diffs
    prev = original_value_train[-1]
    for i in range(forecast_steps):
        pr = prev + pred_mean[i]
        pred.append(pr)
        prev = pr
    
    print("First 5 predictions:", pred[:5])


    # --- PLOT 2: Predicted and Actual (Full Data Context) ---
    plt.figure(figsize=(12, 6))
    # Plot Full Actual Data (Train + Test)
    full_date_index = train_data.index.append(test_data.index)
    full_values = np.concatenate((train_data.values, test_data.values))
    
    plt.plot(full_date_index, full_values, label='Actual Data (Full History)', color='blue', alpha=0.6)
    
    # Plot Predictions (Validation/Test only)
    plt.plot(test_data.index, pred, label='Predicted (Test Only)', color='red', linewidth=2)
    
    plt.xlabel("Date")
    plt.ylabel("Nifty Price")
    plt.title("Plot 2: Actual (Full) vs Predicted (Test)")
    plt.legend()
    plt.grid(True)
    save_path_full = os.path.join(script_dir, f"arima_plot2_full_{timestamp}.png")
    plt.savefig(save_path_full)
    plt.close()
    print(f"Saved Plot 2 to: {save_path_full}")


    # --- PLOT 3: Day-wise Test Data (Zoomed In) ---
    plt.figure(figsize=(12, 6))
    plt.plot(test_data.index, test_data.values, 'b-o', label='Actual Test Data')
    plt.plot(test_data.index, pred, 'r--x', label='Predicted Test Data')
    
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=1)) # Daily interval for detailed view
    plt.gcf().autofmt_xdate()
    
    plt.xlabel("Date (Jan 2025)")
    plt.ylabel("Nifty Price")
    plt.title("Plot 3: Day-wise Actual vs Predicted (Jan 2025)")
    plt.legend()
    plt.grid(True)
    save_path_day = os.path.join(script_dir, f"arima_plot3_daywise_{timestamp}.png")
    plt.savefig(save_path_day)
    plt.close()
    print(f"Saved Plot 3 to: {save_path_day}")

    # --- PLOT 4: Overall True vs Predicted (Full Train + Test) ---
    # Reconstruct In-sample Predictions (Train)
    fitted_diffs = model_fit.fittedvalues
    
    # Re-calculating properly for One-Step-Ahead In-Sample
    # Pred_Price_t = Actual_Price_{t-1} + Pred_Diff_t
    train_preds = []
    # First point: No prediction (or just use actual)
    train_preds.append(train_data.values[0]) 
    
    for i in range(len(fitted_diffs)):
        # ts[i] corresponds to train_data[i+1] - train_data[i]
        # fitted_diffs[i] is prediction for ts[i]
        # So Pred_Price_{i+1} = Actual_Price_{i} + fitted_diffs[i]
        actual_prev = train_data.values[i]
        pred_val = actual_prev + fitted_diffs.iloc[i]
        train_preds.append(pred_val)
        
    full_predictions = np.concatenate((train_preds, pred))
    
    plt.figure(figsize=(12, 6))
    plt.plot(full_date_index, full_values, label='Overall True (Actual)', color='blue', alpha=0.6)
    plt.plot(full_date_index, full_predictions, label='Overall Predicted', color='green', alpha=0.7, linestyle='--')
    
    plt.xlabel("Date")
    plt.ylabel("Nifty Price")
    plt.title("Plot 4: Overall True vs Predicted (Complete Data)")
    plt.legend()
    plt.grid(True)
    save_path_overall = os.path.join(script_dir, f"arima_plot4_overall_{timestamp}.png")
    plt.savefig(save_path_overall)
    plt.close()
    print(f"Saved Plot 4 to: {save_path_overall}")


    # /// Evaluation & Metrics Saving ///
    # 1. Test Price Metrics
    test_mse = mean_squared_error(test_data.values, pred)
    test_rmse = np.sqrt(test_mse)
    
    # 2. Overall Price Metrics
    overall_mse = mean_squared_error(full_values, full_predictions)
    overall_rmse = np.sqrt(overall_mse)
    
    # 3. Test Slope Metrics
    # Slope = Price[t] - Price[t-1]
    # np.diff returns array of size N-1
    test_actual_slope = np.diff(test_data.values.flatten())
    test_pred_slope = np.diff(np.array(pred).flatten())
    test_slope_mse = mean_squared_error(test_actual_slope, test_pred_slope)
    test_slope_rmse = np.sqrt(test_slope_mse)

    # 4. Overall Slope Metrics
    full_actual_slope = np.diff(full_values.flatten())
    full_pred_slope = np.diff(full_predictions.flatten())
    overall_slope_mse = mean_squared_error(full_actual_slope, full_pred_slope)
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
    
    # Update for ARIMA
    metrics_data["arima"] = {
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
