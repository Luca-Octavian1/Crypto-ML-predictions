import pandas as pd
import numpy as np

df_master = pd.read_csv("Data/eth_final.csv", index_col=0, parse_dates=True)
# Close - pret de inchidere (USD)
# High - pret maxim (USD)
# Low - pret minim (USD)
# Open - pret de deschidere (USD)
# Volume - volumul tranzactionat in ziua respectiva (USD)
# fundingRate - taxa medie platita intre traderi pe piata futures (platita la fiecare 8 ore) (forma zecimala)
# Open_Interest - numarul de contracte deschise (BTC)
# fng_value - index fear and greed (0-100  fear-greed)
# MACD (12, 26, 9) - moving average convergence divergence
# RSI (14) - Relative Strength Index
# Bollinger Bands %B (20, 2)

df_eth = pd.DataFrame(index=df_master.index)
# log_return = randament logartimic (logartimam pentru a normaliza)
log_return_current = np.log(df_master['Close']/df_master['Close'].shift(1))
df_eth['target_log_return'] = log_return_current.shift(-1)
# coloana ajutatoare pentru lag-uri
df_eth['log_return'] = log_return_current
df_eth['log_return_lag_1'] = df_eth['log_return'].shift(1) # randamentul de ieri
df_eth['log_return_lag_2'] = df_eth['log_return'].shift(2) # randamentul de acum 2 zile

df_eth['daily_range'] = (df_master['High']-df_master['Low'])/df_master['Open']
df_eth['daily_range_lag_1'] = df_eth['daily_range'].shift(1)
df_eth['daily_range_lag_2'] = df_eth['daily_range'].shift(2)

df_eth['volume_change'] = np.log(df_master['Volume']/df_master['Volume'].shift(1))
df_eth['volume_change_lag_1'] = df_eth['volume_change'].shift(1)
df_eth['volume_change_lag_2'] = df_eth['volume_change'].shift(2)

df_eth['oi_change'] = np.log(df_master['Open_Interest']/df_master['Open_Interest'].shift(1))
df_eth['oi_change_lag_1'] = df_eth['oi_change'].shift(1)
df_eth['oi_change_lag_2'] = df_eth['oi_change'].shift(2)

df_eth['fng_value'] = df_master['fng_value']
df_eth['fng_value_lag_1'] = df_eth['fng_value'].shift(1)
df_eth['fng_value_lag_2'] = df_eth['fng_value'].shift(2)

df_eth['funding_rate'] = df_master['fundingRate']
df_eth['funding_rate_lag_1'] = df_eth['funding_rate'].shift(1)
df_eth['funding_rate_lag_2'] = df_eth['funding_rate'].shift(2)

df_eth['log_return_7d'] = df_eth['log_return'].rolling(7).sum()
df_eth['log_return_14d'] = df_eth['log_return'].rolling(14).sum()
df_eth['ewma_log_return_7d'] = df_eth['log_return'].ewm(span=7, adjust=False).mean()
df_eth['ewma_log_return_14d'] = df_eth['log_return'].ewm(span=14, adjust=False).mean()

df_eth['volatility_7d'] = df_eth['log_return'].rolling(7).std()
df_eth['ewma_vol_7d'] = df_eth['log_return'].ewm(span=7, adjust=False).std()
df_eth['ewma_vol_14d'] = df_eth['log_return'].ewm(span=14, adjust=False).std()

df_eth['range_7d'] = df_eth['daily_range'].rolling(7).mean()
df_eth['range_14d'] = df_eth['daily_range'].rolling(14).mean()
df_eth['ewma_range_7d'] = df_eth['daily_range'].ewm(span=7, adjust=False).mean()

df_eth['volume_change_7d'] = df_eth['volume_change'].rolling(7).sum()
df_eth['volume_change_14d'] = df_eth['volume_change'].rolling(14).sum()

df_eth['oi_change_7d'] = df_eth['oi_change'].rolling(7).sum()
df_eth['oi_change_14d'] = df_eth['oi_change'].rolling(14).sum()

df_eth['fng_value_7d'] = df_eth['fng_value'].rolling(7).mean()
df_eth['fng_value_14d'] = df_eth['fng_value'].rolling(14).mean()
df_eth['ewma_fng_7d'] = df_eth['fng_value'].ewm(span=7, adjust=False).mean()
df_eth['ewma_fng_14d'] = df_eth['fng_value'].ewm(span=14, adjust=False).mean()

df_eth['funding_rate_7d'] = df_eth['funding_rate'].rolling(7).mean()
df_eth['funding_rate_14d'] = df_eth['funding_rate'].rolling(14).mean()
df_eth['ewma_funding_7d'] = df_eth['funding_rate'].ewm(span=7, adjust=False).mean()

day_of_week = df_eth.index.dayofweek  # Monday=0, Sunday=6
df_eth['day_of_week'] = day_of_week
# df_eth['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
# df_eth['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)

# MACD (12, 26, 9) - normalizat prin impartire la Close pentru a fi scale-invariant
ema_12 = df_master['Close'].ewm(span=12, adjust=False).mean()
ema_26 = df_master['Close'].ewm(span=26, adjust=False).mean()
macd_line = ema_12 - ema_26
signal_line = macd_line.ewm(span=9, adjust=False).mean()
macd_histogram = macd_line - signal_line

df_eth['macd_line'] = macd_line / df_master['Close']
df_eth['macd_histogram'] = macd_histogram / df_master['Close']

# RSI
delta = df_master['Close'].diff()
gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)

avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

rs = avg_gain / avg_loss
df_eth['rsi_14'] = 100 - (100 / (1 + rs))

# Bollinger Bands %B (20, 2)
sma_20 = df_master['Close'].rolling(window=20).mean()
std_20 = df_master['Close'].rolling(window=20).std()
upper_band = sma_20 + (std_20 * 2)
lower_band = sma_20 - (std_20 * 2)
df_eth['bollinger_b_pct'] = (df_master['Close'] - lower_band) / (upper_band - lower_band)


#log_return S&P500
df_eth['sp500_log_return'] = np.log(df_master['sp500_close'] / df_master['sp500_close'].shift(1))
df_eth['sp500_log_return_lag_1'] = df_eth['sp500_log_return'].shift(1)
df_eth['sp500_log_return_lag_2'] = df_eth['sp500_log_return'].shift(2)
df_eth['sp500_log_return_7d'] = df_eth['sp500_log_return'].rolling(7).sum()
df_eth['sp500_log_return_14d'] = df_eth['sp500_log_return'].rolling(14).sum()
df_eth['ewma_sp500_log_return_7d'] = df_eth['sp500_log_return'].ewm(span=7, adjust=False).mean()
df_eth['ewma_sp500_log_return_14d'] = df_eth['sp500_log_return'].ewm(span=14, adjust=False).mean()

df_eth.dropna(inplace=True)

df_eth.to_csv('v2/eth_xgb_dataset_v2.csv')
