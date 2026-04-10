import pandas as pd
import matplotlib.pyplot as plt

def plot_close_prices():
    btc_path = "v2/btc_xgb_dataset_v2.csv"
    eth_path = "v2/eth_xgb_dataset_v2.csv"
    
    btc_df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    eth_df = pd.read_csv(eth_path, index_col=0, parse_dates=True)

    plt.figure(figsize=(14, 10))

    # Bitcoin Plot
    plt.subplot(2, 1, 1)
    plt.plot(btc_df.index, btc_df['target_log_return'], color='#f7931a', linewidth=0.5, label='BTC')
    plt.title('Bitcoin (BTC) Randament logaritmic', fontsize=14, fontweight='bold')
    plt.xlabel('Dată', fontsize=12)
    plt.ylabel('Randament logaritmic', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # Ethereum Plot
    plt.subplot(2, 1, 2)
    plt.plot(eth_df.index, eth_df['target_log_return'], color='#627eea', linewidth=0.5, label='ETH')
    plt.title('Ethereum (ETH) Randament logaritmic', fontsize=14, fontweight='bold')
    plt.xlabel('Dată', fontsize=12)
    plt.ylabel('Randament logaritmic', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    plot_close_prices()
