import pandas as pd
import matplotlib.pyplot as plt

def plot_close_prices():
    # Assuming the script is run from the App directory (e.g. python Tests_plots/close_price_plot.py)
    btc_path = "Data/btc_final.csv"
    eth_path = "Data/eth_final.csv"
    
    btc_df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    eth_df = pd.read_csv(eth_path, index_col=0, parse_dates=True)

    plt.figure(figsize=(14, 10))

    # Bitcoin Plot
    plt.subplot(2, 1, 1)
    plt.plot(btc_df.index, btc_df['Close'], color='#f7931a', linewidth=1.5, label='BTC')
    plt.title('Bitcoin (BTC) Preț de închidere', fontsize=14, fontweight='bold')
    plt.xlabel('Dată', fontsize=12)
    plt.ylabel('Preț (USD)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # Ethereum Plot
    plt.subplot(2, 1, 2)
    plt.plot(eth_df.index, eth_df['Close'], color='#627eea', linewidth=1.5, label='ETH')
    plt.title('Ethereum (ETH) Preț de închidere', fontsize=14, fontweight='bold')
    plt.xlabel('Dată', fontsize=12)
    plt.ylabel('Preț (USD)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    plot_close_prices()
