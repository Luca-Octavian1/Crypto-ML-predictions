import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt

df_gru = pd.read_csv("Ansamblu/eth_gru_prices.csv", index_col=0, parse_dates=True)
df_xgb = pd.read_csv("Ansamblu/eth_xgb_prices.csv", index_col=0, parse_dates=True)

df = df_gru.merge(df_xgb, on='Date')

df.drop(columns="close_today", inplace=True)
df.drop(columns="Real_log_return", inplace=True)
df.drop(columns="Real_Close", inplace=True)

df.rename(columns={
    'Pred_log_return': 'gru_pred_return',
    'Predicted_Close': 'gru_pred_price',
    'pred_log_return': 'xgb_pred_return',
    'predicted_price': 'xgb_pred_price',
    'real_log_return': 'real_return',
    'actual_price': 'real_price'
}, inplace=True)    

df['pred_return']=df['gru_pred_return']*0.5 + df['xgb_pred_return']*0.5
df['pred_price']=df['gru_pred_price']*0.5 + df['xgb_pred_price']*0.5


naive_mae = mean_absolute_error(df['real_return'], np.zeros(len(df)))
mse = mean_squared_error(df['real_return'], df['pred_return'])
mae = mean_absolute_error(df['real_return'], df['pred_return'])
mape_price = mean_absolute_percentage_error(df['real_price'], df['pred_price']) * 100
da = np.mean(np.sign(df['pred_return']) == np.sign(df['real_return'])) * 100

print("-" * 30)
print("ENSEMBLE METRICS (Log Returns)")
print("-" * 30)
print(f"Naive MAE: {naive_mae:.6f}")
print(f"MAE: {mae:.6f}")
print(f"MSE: {mse:.6f}")
print(f"MAPE (price):  {mape_price:.2f}%")
print(f"DA:  {da:.2f}%")

plt.figure(figsize=(14, 6))
plt.plot(df.index, df['real_return'], label='Real Log Return', linewidth=1)
plt.plot(df.index, df['pred_return'], label='Predicted Log Return (Ensemble)', linewidth=1, alpha=0.8)
plt.xlabel('Date')
plt.ylabel('Log Return')
plt.title('Ensemble model: Predicted vs Real Log Return')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
