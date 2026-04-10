import pandas as pd
from statsmodels.tsa.stattools import adfuller

def run_adf_test(series, name, feature):
    print(f"--- ADF Test for {name} ({feature}) ---")
    series_clean = series.dropna()
    result = adfuller(series_clean)
    print(f"ADF Statistic: {result[0]:.6f}")
    print(f"p-value: {result[1]:.6f}")
    print("Critical Values:")
    for key, value in result[4].items():
        print(f"\t{key}: {value:.6f}")
        
    if result[1] <= 0.05:
        print("Result: Strong evidence against the null hypothesis (p <= 0.05). Reject the null hypothesis.")
        print("Conclusion: The time series DOES NOT have a unit root and IS STATIONARY.")
    else:
        print("Result: Weak evidence against the null hypothesis (p > 0.05).")
        print("Conclusion: The time series HAS a unit root and IS NON-STATIONARY.")
    print("\n")

if __name__ == "__main__":
    # Test 1: Close prices from the raw datasets
    btc_path = "Data/btc_final.csv"
    eth_path = "Data/eth_final.csv"
    
    btc_df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    run_adf_test(btc_df['Close'], "Bitcoin (BTC)", "Close Price")
    
    eth_df = pd.read_csv(eth_path, index_col=0, parse_dates=True)
    run_adf_test(eth_df['Close'], "Ethereum (ETH)", "Close Price")

    # Test 2: Log Returns from the XGBoost datasets
    btc_xgb_path = "v2/btc_xgb_dataset_v2.csv"
    eth_xgb_path = "v2/eth_xgb_dataset_v2.csv"
    
    btc_xgb_df = pd.read_csv(btc_xgb_path, index_col=0, parse_dates=True)
    run_adf_test(btc_xgb_df['target_log_return'], "Bitcoin (BTC)", "target_log_return")
    
    eth_xgb_df = pd.read_csv(eth_xgb_path, index_col=0, parse_dates=True)
    run_adf_test(eth_xgb_df['target_log_return'], "Ethereum (ETH)", "target_log_return")
