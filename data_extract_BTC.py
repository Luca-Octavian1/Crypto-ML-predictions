import yfinance as yf
import pandas as pd
import requests
import time

# btc_data = pd.DataFrame(data=yf.download('BTC-USD', start='2021-01-01', end='2026-02-01'))
# btc_data.columns = btc_data.columns.droplevel(1)
# print(btc_data.columns)
# btc_data.to_csv("Data/btc_CHLOV.csv")

# url = "https://api.alternative.me/fng/?limit=1876"
# response = requests.get(url).json()
# df = pd.DataFrame(response['data'])
# df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='s').dt.strftime('%Y-%m-%d')
# df.rename(columns={'value': 'fng_value', 'timestamp': 'Date'}, inplace=True)
# df = df[['fng_value', 'Date']]
# df = df.iloc[20:]
# df = df.iloc[::-1]
# df.set_index('Date', inplace=True)
# df.to_csv("Data/btc_fear_and_greed_index.csv")


# def extrage_funding_rate(symbol, start_date, end_date):
#     url = "https://fapi.binance.com/fapi/v1/fundingRate"
#     start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
#     end_ts = int((pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
#     toate_datele = []
#     while start_ts < end_ts:
#         params = {
#             "symbol": symbol,
#             "limit": 1000,
#             "startTime": start_ts,
#             "endTime": end_ts
#         }
#         response = requests.get(url, params=params).json()
#         if not response or (isinstance(response, dict) and "code" in response):
#             break
#         toate_datele.extend(response)
#         # trecem la urmatorul calup de date
#         start_ts = response[-1]['fundingTime'] + 1
#         time.sleep(0.2)
#
#     df = pd.DataFrame(toate_datele)
#
#     df['fundingRate'] = df['fundingRate'].astype(float)
#     df['Date'] = pd.to_datetime(df['fundingTime'], unit='ms').dt.strftime('%Y-%m-%d')
#     df_daily = df.groupby('Date')[['fundingRate']].mean()
#
#     return df_daily
#
#
# df_funding = extrage_funding_rate("BTCUSDT", "2021-01-01", "2026-01-31")
# df_funding.to_csv("Data/btc_funding_rate.csv", float_format='%.6f')


# def extrage_oi_coinalyze(api_key, start_date, end_date):
#     url = "https://api.coinalyze.net/v1/open-interest-history"
#
#     # Coinalyze folosește timestamp în secunde (nu milisecunde ca Binance)
#     start_ts = int(pd.Timestamp(start_date).timestamp())
#     end_ts = int(pd.Timestamp(end_date).timestamp())
#
#     # Setăm header-ul pentru autentificare
#     headers = {
#         "api_key": api_key
#     }
#
#     # Parametrii cererii
#     params = {
#         "symbols": "BTCUSDT_PERP.A",  # .A înseamnă Agregat (toate exchange-urile)
#         "interval": "daily",
#         "from": start_ts,
#         "to": end_ts
#     }
#
#     print("⏳ Se descarcă Open Interest-ul agregat de la Coinalyze...")
#     response = requests.get(url, headers=headers, params=params)
#
#     # Verificăm dacă request-ul a avut succes
#     if response.status_code != 200:
#         print(f"Eroare API: {response.text}")
#         return pd.DataFrame()
#
#     data_json = response.json()
#
#     # Coinalyze returnează o listă. Extragem array-ul 'history' din primul element.
#     istoric = data_json[0]['history']
#
#     # Creăm DataFrame-ul
#     df = pd.DataFrame(istoric)
#
#     # Coinalyze oferă datele sub formă de OHLC (Open, High, Low, Close).
#     # Ne interesează valoarea OI la finalul zilei, adică 'c' (Close).
#     df['Open_Interest'] = df['c']
#
#     # Formatăm data și o setăm direct ca index
#     df['Date'] = pd.to_datetime(df['t'], unit='s').dt.strftime('%Y-%m-%d')
#     df.set_index('Date', inplace=True)
#
#     # Păstrăm doar coloana curată de Open Interest
#     df = df[['Open_Interest']]
#
#     return df
#
#
# # Rulăm funcția (pune cheia ta reală aici)
# CHEIE_API = "9a6ff123-05d5-4a69-b430-a3b6ab0a43af"
# df_oi = extrage_oi_coinalyze(CHEIE_API, "2021-01-01", "2026-01-31")
#
# print(df_oi)
# df_oi.to_csv("Data/btc_open_interest.csv")

# print("Descarcare date S&P 500...")
# sp500_data = yf.download('^GSPC', start='2021-01-01', end='2026-01-31')

# df_sp500 = pd.DataFrame(sp500_data['Close'])
# df_sp500.index = pd.to_datetime(df_sp500.index)

# df_sp500.rename(columns={'^GSPC': 'sp500_close'}, inplace=True)
# df_sp500.to_csv("Data/sp500_close.csv")

df_ohlcv = pd.read_csv('Data/btc_CHLOV.csv', index_col=0)
df_funding_rate = pd.read_csv('Data/btc_funding_rate.csv', index_col=0)
df_open_interest = pd.read_csv('Data/btc_open_interest.csv', index_col=0)
df_fear_greed = pd.read_csv('Data/btc_fear_and_greed_index.csv', index_col=0)
df_sp500 = pd.read_csv('Data/sp500_close.csv', index_col=0)

df_data = df_ohlcv.join([df_funding_rate, df_open_interest, df_fear_greed, df_sp500], how='left')
df_data = df_data.ffill()
df_data = df_data.bfill()
df_data.to_csv("Data/btc_final.csv")