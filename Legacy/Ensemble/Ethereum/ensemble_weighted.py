import pandas as pd
import numpy as np
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import os

print("=== Faza 1: Citirea si Alinierea predictiilor OOF ===")

# 1. Citim OOF predictions
xgb_oof = pd.read_csv("Ensemble/Ethereum/xgb_oof.csv", index_col=0, parse_dates=True)
gru_oof = pd.read_csv("Ensemble/Ethereum/gru_oof.csv", index_col=0, parse_dates=True)

# 2. Aliniem OOF predictions
# GRU are un timeshift din cauza time_steps, asa ca vom face un inner join
oof_merged = xgb_oof.join(gru_oof, how='inner', lsuffix='_xgb', rsuffix='_gru')
oof_merged = oof_merged.dropna()

y_real_oof = oof_merged['Real_log_return_xgb']
pred_xgb_oof = oof_merged['Pred_log_return_xgb']
pred_gru_oof = oof_merged['Pred_log_return_gru']

print(f"Date aliniate pentru tuning ansamblu (OOF): {len(oof_merged)} zile.")

print("\n=== Faza 2: Optimizarea ponderii W cu Optuna pe OOF ===")

# Suprimam log-urile optuna pentru a avea o consola curata
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective_ensemble(trial):
    # Cautam W intre 0.0 si 1.0
    w = trial.suggest_float('w', 0.0, 1.0)
    
    # Formula ansamblului
    pred_ensemble = w * pred_xgb_oof + (1 - w) * pred_gru_oof
    
    # Minimizam MAE global pe perioada ansamblului OOF
    mae = mean_absolute_error(y_real_oof, pred_ensemble)
    return mae

study_ensemble = optuna.create_study(direction='minimize')
study_ensemble.optimize(objective_ensemble, n_trials=500) # Dureaza o secunda, testam 500 combinatii

best_w = study_ensemble.best_params['w']
print("\nRezultate Optimizare Ansamblu pe OOF:")
print(f"Ponderea Ideala (w) pentru XGBoost gasita: {best_w:.4f} ({(best_w*100):.2f}%)")
print(f"Ponderea derivata (1-w) pentru GRU:        {1-best_w:.4f} ({((1-best_w)*100):.2f}%)")
print(f"Cel mai mic MAE teoretic atins:            {study_ensemble.best_value:.5f}")


print("\n=== Faza 3: Evaluarea pe Setul Held-Out (Test) ===")
# 1. Citim test predictions
xgb_test = pd.read_csv("Ensemble/Ethereum/eth_xgb_prices.csv", index_col=0, parse_dates=True)
gru_test = pd.read_csv("Ensemble/Ethereum/eth_gru_prices.csv", index_col=0, parse_dates=True)

# 2. Aliniem setul de test
test_merged = xgb_test.join(gru_test, how='inner', lsuffix='_xgb', rsuffix='_gru')
test_merged = test_merged.dropna()

y_real_test = test_merged['real_log_return']
actual_price = test_merged['actual_price']  # Pretul real absolut
pred_xgb_test = test_merged['pred_log_return']
pred_gru_test = test_merged['Pred_log_return']


# 3. Aplicam W gasit de Optuna
pred_ensemble_test = best_w * pred_xgb_test + (1 - best_w) * pred_gru_test

# Calculam pretul absolut al ansamblului: predicted = actual_price * exp(pred_log_ret - real_log_ret)
# E o conversie safe folosind relatia: Pret_Start_Zi = Pret_End_zi / exp(Real_Log_Return)
close_today = actual_price / np.exp(y_real_test)
pred_ensemble_price = close_today * np.exp(pred_ensemble_test)


# 4. Metricile finale
mae_ens = mean_absolute_error(y_real_test, pred_ensemble_test)
rmse_ens = np.sqrt(mean_squared_error(y_real_test, pred_ensemble_test))
mape_ens = mean_absolute_percentage_error(actual_price, pred_ensemble_price) * 100

mae_naive = mean_absolute_error(y_real_test, np.zeros(len(y_real_test)))

pred_direction = np.sign(pred_ensemble_test)
real_direction = np.sign(y_real_test)
da_ens = np.mean(pred_direction == real_direction) * 100

print(f"\nPerformanta pe Test Set - Perioada: {test_merged.index[0].date()} -> {test_merged.index[-1].date()} ({len(test_merged)} zile)")
print("="*60)
print(f"MAE Naive:    {mae_naive:.5f}")
print(f"MAE XGBoost:  {mean_absolute_error(y_real_test, pred_xgb_test):.5f}")
print(f"MAE GRU:      {mean_absolute_error(y_real_test, pred_gru_test):.5f}")
print(f"MAE Ansamblu: {mae_ens:.5f}  <=== REZULTAT FINAL")
print(f"")
print(f"RMSE Ansamblu: {rmse_ens:.5f}")
print(f"MAPE Ansamblu (Preturi): {mape_ens:.2f}%")
print(f"Directional Accuracy Ansamblu: {da_ens:.2f}%  <=== REZULTAT FINAL")

# Benchmark directionaly accuracy separat
da_xgb = np.mean(np.sign(pred_xgb_test) == real_direction) * 100
da_gru = np.mean(np.sign(pred_gru_test) == real_direction) * 100
print(f"\nBenchmark DA separat: XGBoost: {da_xgb:.2f}% | GRU: {da_gru:.2f}%")
print("="*60)

# Salvare in CSV
ans_prices = pd.DataFrame({
    'Real_log_return': y_real_test,
    'Pred_log_return': pred_ensemble_test,
    'Real_Close': actual_price,
    'Predicted_Close': pred_ensemble_price
}, index=test_merged.index)
# ans_prices.to_csv("Ensemble/eth_ensemble_prices.csv")


# Plot: Pret Real vs Pret Prezis
plt.figure(figsize=(14, 6))
plt.plot(test_merged.index, actual_price, label='Pret Real', linewidth=1)
plt.plot(test_merged.index, pred_ensemble_price, label='Pret Prezis Ansamblu', linewidth=1, alpha=0.7)
plt.xlabel('Data')
plt.ylabel('Pret eth (USD)')
plt.title('Ansamblu Weighted Average: Pret Real vs Pret Prezis (Held-Out)')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
# plt.show()

# Plot: Log Return Prezis vs Real
plt.figure(figsize=(14, 6))
plt.plot(test_merged.index, y_real_test, label='Log Return Real', linewidth=1)
plt.plot(test_merged.index, pred_ensemble_test, label='Log Return Prezis Ansamblu', linewidth=1, alpha=0.7)
plt.xlabel('Data')
plt.ylabel('Log Return')
plt.title('Ansamblu Weighted Average: Log Return Real vs Prezis (Held-Out)')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
