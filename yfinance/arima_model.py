
# /// CELL 0: Imports & Seed ///
import torch
import numpy as np
import random
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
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

# Generate timestamp for plot filenames
timestamp = int(time.time())
print(f"Timestamp for plots: {timestamp}")

# Get script directory to save plots there
script_dir = os.path.dirname(os.path.abspath(__file__))


# /// CELL 1-5: Data Loading ///
# Reverted to default yfinance settings
data_25 = yf.download("AAPL", start="2020-01-01", end="2025-01-01")
print("\n #####################################################################\n")
print(data_25.head())
print("Total number data points (2025):", len(data_25))

# Plot initial data
# CELL 2
data = data_25[['Close']]
plt.figure()
plt.plot(data)
plt.title("AAPL Close Price (2020-2025)")
plt.savefig(os.path.join(script_dir, f"arima_data_2025_{timestamp}.png"))
plt.close()


data_23 = yf.download("AAPL", start="2020-01-01", end="2023-01-01")
print("\n#####################################################################")
print("Total number of data points till 2023: ", len(data_23))

# Prepare values
original_value_2023=data_23[["Close"]].values.reshape(-1)
original_value_2025=data_25[["Close"]].values.reshape(-1)

# CELL 5: Plot comparison
number_of_timepoints = np.arange(1, len(data_25)+1)
plt.figure()
plt.plot(number_of_timepoints, original_value_2025, marker='o', linewidth=2, label='Upto 2025')
plt.plot(number_of_timepoints[:len(original_value_2023)], original_value_2023, linewidth=2, label='Upto 2023')
plt.xlabel("Time Points")
plt.ylabel("Stocks Prices")
plt.title("Stocks prices vs Time Stamps")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(script_dir, f"arima_data_split_{timestamp}.png"))
plt.close()


# /// CELL 6-8: ARIMA Analysis & Training ///
data = data_23[['Close']] # Use training data for ARIMA fit
print("Number of data points: ",len(data))

# Stationarity test
result = adfuller(data)
print("p-value:", result[1])

ts = data.diff().dropna()

model = ARIMA(ts, order=(2,1,2))
model_fit = model.fit()

# /// CELL 9-11: Forecasting ///
c = len(original_value_2025) - len(original_value_2023)
print("Number of predicts values: ", c)
forecast = model_fit.forecast(steps=c)
# print(forecast)

pred_mean = forecast.values
pred_757 = pred_mean[0] + original_value_2023[-1]
print("Predicted value: ", pred_757)
print("Original value: ", original_value_2025[len(original_value_2023)])

# Reconstruct predictions from diffs
number_of_predicted_value = c
pred = []
prev = original_value_2023[-1]
for i in range(0, number_of_predicted_value):
  pr = prev + pred_mean[i]
  pred.append(pr.item())
  prev = pr

print(len(pred), pred[:5])


# /// CELL 12: Plot Predictions ///
number_of_timepoints = np.arange(1, len(data_25)+1)
plt.figure()
plt.plot(number_of_timepoints, original_value_2025, marker='o', linewidth=2, label='Original')
plt.plot(number_of_timepoints[len(original_value_2023):], pred, linewidth=2, label='Pred')
plt.xlabel("Time Points")
plt.ylabel("Stocks Prices")
plt.title("ARIMA Stocks prices vs Time Stamps")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(script_dir, f"arima_prediction_{timestamp}.png"))
plt.close()


# /// CELL 13: Evaluation ///
y_true = original_value_2025[len(original_value_2023):]
y_pred = pred
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
