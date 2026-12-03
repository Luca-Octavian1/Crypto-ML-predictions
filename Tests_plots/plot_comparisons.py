import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.ticker import FormatStrFormatter

def plot_log_return(model_name):
    """
    Genereaza graficul comparativ pentru log_return.
    Parametrul model_name poate lua valorile: 'xgboost', 'gru' sau 'lstm'.
    """
    model_name = model_name.lower()
    valid_models = ['xgboost', 'gru', 'lstm']
    
    if model_name not in valid_models:
        print(f"Eroare: model_name trebuie sa fie unul dintre {valid_models}")
        return

    df = pd.read_csv("all_predictions.csv", index_col=0, parse_dates=True)
    
    col_ar = f"{model_name}_ar_log_return"
    col_mv = f"{model_name}_mv_log_return"

    if col_ar not in df.columns or col_mv not in df.columns:
        print(f"Eroare: Nu s-au gasit ambele predictii pentru {model_name} in all_predictions.csv")
        return

    # Eliminam valorile lipsa pentru a asigura o curba continua pe datele comune
    plot_df = df[['real_log_return', col_ar, col_mv]].dropna()

    print(f"Se genereaza graficul Log Return [{model_name.upper()}] pentru perioada: {plot_df.index[0].date()} -> {plot_df.index[-1].date()}")

    plt.figure(figsize=(14, 6))
    plt.plot(plot_df.index, plot_df['real_log_return'], label='Log Return Real', color='grey', linewidth=0.8)
    plt.plot(plot_df.index, plot_df[col_ar], label=f'{model_name.upper()} AR', color='red', linewidth=1, alpha=0.8)
    plt.plot(plot_df.index, plot_df[col_mv], label=f'{model_name.upper()} Multivariate', color='blue', linewidth=1, alpha=0.8)
    
    plt.xlabel('Data')
    plt.ylabel('Log Return')
    plt.title(f'Comparatie Log Return: Real vs {model_name.upper()} (Autoregresiv & Multivariate)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Salvare la rezolutie inalta (300 DPI) in acelasi folder cu scriptul
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(base_dir, f"{model_name}_log_return_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graficul a fost salvat cu succes in: {save_path}")
    
    plt.show()


def plot_close_price(model_name):
    """
    Genereaza graficul comparativ pentru closing_price.
    Parametrul model_name poate lua valorile: 'xgboost', 'gru' sau 'lstm'.
    """
    model_name = model_name.lower()
    valid_models = ['xgboost', 'gru', 'lstm']
    
    if model_name not in valid_models:
        print(f"Eroare: model_name trebuie sa fie unul dintre {valid_models}")
        return

    df = pd.read_csv("all_predictions.csv", index_col=0, parse_dates=True)
    
    col_ar = f"{model_name}_ar_price"
    col_mv = f"{model_name}_mv_price"

    if col_ar not in df.columns or col_mv not in df.columns:
        print(f"Eroare: Nu s-au gasit ambele predictii pentru {model_name} in all_predictions.csv")
        return

    # Eliminam valorile lipsa
    plot_df = df[['real_price', col_ar, col_mv]].dropna()

    print(f"Se genereaza graficul Close Price [{model_name.upper()}] pentru perioada: {plot_df.index[0].date()} -> {plot_df.index[-1].date()}")

    plt.figure(figsize=(14, 6))
    plt.plot(plot_df.index, plot_df['real_price'], label='Pret Real (Close)', color='grey', linewidth=0.8)
    plt.plot(plot_df.index, plot_df[col_ar], label=f'{model_name.upper()} AR', color='red', linewidth=1, alpha=0.8)
    plt.plot(plot_df.index, plot_df[col_mv], label=f'{model_name.upper()} Multivariate', color='blue', linewidth=1, alpha=0.8)
    
    plt.xlabel('Data')
    plt.ylabel('Pret BTC (USD)')
    plt.title(f'Comparatie Pret: Real vs {model_name.upper()} (Autoregresiv & Multivariate)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Salvare la rezolutie inalta (300 DPI) in acelasi folder cu scriptul
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(base_dir, f"{model_name}_close_price_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graficul a fost salvat cu succes in: {save_path}")
    
    plt.show()


def plot_investment(model_name, model_type='ar'):
    """
    Genereaza graficul comparativ pentru evolutia investitiei (Model vs Naiv).
    """
    model_name = model_name.lower()
    valid_models = ['xgboost', 'gru', 'lstm']
    
    if model_name not in valid_models:
        print(f"Eroare: model_name trebuie sa fie unul dintre {valid_models}")
        return

    df = pd.read_csv("all_predictions.csv", index_col=0, parse_dates=True)
    
    col_pred = f"{model_name}_{model_type}_log_return"

    if col_pred not in df.columns:
        print(f"Eroare: Nu s-a gasit predictia {col_pred} in all_predictions.csv")
        return

    # Eliminam valorile lipsa
    plot_df = df[['real_log_return', col_pred]].dropna().copy()

    # Strategia Naiva: Buy & Hold
    plot_df['Naive_Cumulative'] = np.exp(plot_df['real_log_return'].cumsum())

    # Strategia Modelului: Long/Short (1x) conform scriptului de test
    simple_rets = np.exp(plot_df['real_log_return']) - 1
    positions = np.where(plot_df[col_pred] > 0, 1, -1)
    plot_df['Model_Cumulative'] = (1 + positions * simple_rets).cumprod()

    print(f"Se genereaza graficul Evolutiei Investitiei [{model_name.upper()} {model_type.upper()}] pentru perioada: {plot_df.index[0].date()} -> {plot_df.index[-1].date()}")

    plt.figure(figsize=(13, 7))
    plt.plot(plot_df.index, plot_df['Naive_Cumulative'], label='Naiv (Buy & Hold)', color='grey', linewidth=1)
    plt.plot(plot_df.index, plot_df['Model_Cumulative'], label=f'{model_name.upper()} AR Strategy', color='green', linewidth=1.5)
    
    plt.xlabel('Data')
    plt.ylabel('Multiplicator Investitie Initiala')
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    plt.title(f'Evolutie Investitie: Naiv vs {model_name.upper()} Autoregresiv')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Salvare la rezolutie inalta (300 DPI) in acelasi folder cu scriptul
    save_path = f"Tests_plots/{model_name}_{model_type}_investment_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graficul a fost salvat cu succes in: {save_path}")
    
    plt.show()

if __name__ == "__main__":

    # plot_log_return('xgboost')
    # plot_close_price('xgboost')
    plot_investment('xgboost', 'ar')
    
    # plot_log_return('lstm')
    # plot_close_price('lstm')
    
    # plot_log_return('gru')
    # plot_close_price('gru')
