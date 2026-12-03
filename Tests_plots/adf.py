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
    # Test 1: Close price from the raw dataset
    btc_path = "Data/btc_final.csv"
    btc_df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    run_adf_test(btc_df['Close'], "Bitcoin (BTC)", "Close Price")

    # Test 2: Log Returns
    btc_ar_path = "AR/ar_dataset.csv"
    btc_ar_df = pd.read_csv(btc_ar_path, index_col=0, parse_dates=True)
    run_adf_test(btc_ar_df['target_log_return'], "Bitcoin (BTC)", "target_log_return (AR)")
