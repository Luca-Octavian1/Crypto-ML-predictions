import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Variabilele de baza (fara lag-uri sau medii pe 7 zile)
base_cols = [
    'target_log_return', # Targetul
    'log_return', 
    'daily_range', 
    'volume_change', 
    'oi_change', 
    'fng_value', 
    'funding_rate', 
    'sp500_log_return',
    'macd_line', 
    'macd_histogram', 
    # 'rsi_14', 
    # 'bollinger_b_pct'
]

def plot_correlation_matrix():
    print("Incarcare date...")
    df = pd.read_csv("Multivariate/mltv_dataset.csv", index_col=0, parse_dates=True)
    
    # Asiguram ca toate coloanele exista (pentru siguranta)
    existing_cols = [col for col in base_cols if col in df.columns]
    df_base = df[existing_cols].dropna()
    
    # Calculam corelatia Spearman (mai robusta la outliers financiari decat Pearson)
    corr_matrix = df_base.corr(method='spearman')
    
    # Afisam corelatia fiecarei variabile cu targetul (daca exista)
    if 'target_log_return' in corr_matrix.columns:
        target_corr = corr_matrix['target_log_return'].drop('target_log_return').sort_values(ascending=False)
        print("\n--- Corelatia Spearman cu target_log_return ---")
        print(target_corr)
    
    # Plot heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, 
                linewidths=.5, cbar_kws={"shrink": .8})
    plt.title('Matricea de Corelatie Spearman - Variabile de Baza')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_correlation_matrix()
