import pandas as pd
import matplotlib.pyplot as plt

def plot_log_returns():
    btc_path = "AR/ar_dataset.csv"
    btc_df = pd.read_csv(btc_path, index_col=0, parse_dates=True)

    plt.figure(figsize=(14, 10))
    plt.plot(btc_df.index, btc_df['target_log_return'], color='#f7931a', linewidth=0.5, label='BTC')
    plt.title('Bitcoin (BTC) Randament logaritmic', fontsize=14, fontweight='bold')
    plt.xlabel('Dată', fontsize=12)
    plt.ylabel('Randament logaritmic', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    plot_log_returns()
