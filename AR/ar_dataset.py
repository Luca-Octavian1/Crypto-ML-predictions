import pandas as pd
import numpy as np

df_master = pd.read_csv("Data/btc_final.csv", index_col=0, parse_dates=True)

df_xgb = pd.DataFrame(index=df_master.index)

log_return_current = np.log(df_master['Close']/df_master['Close'].shift(1))
df_xgb['target_log_return'] = log_return_current.shift(-1)

df_xgb['log_return'] = log_return_current
df_xgb['log_return_lag_1'] = df_xgb['log_return'].shift(1)
df_xgb['log_return_lag_2'] = df_xgb['log_return'].shift(2)
df_xgb['log_return_lag_3'] = df_xgb['log_return'].shift(3)
df_xgb['log_return_lag_4'] = df_xgb['log_return'].shift(4)
df_xgb['log_return_lag_5'] = df_xgb['log_return'].shift(5)
df_xgb['log_return_lag_6'] = df_xgb['log_return'].shift(6)
df_xgb['log_return_lag_7'] = df_xgb['log_return'].shift(7)


df_xgb.dropna(inplace=True)

df_xgb.to_csv('AR/ar_dataset.csv')
