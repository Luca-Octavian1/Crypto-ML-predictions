import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
import optuna
import matplotlib.pyplot as plt

df = pd.read_csv("xgb/btc_xgb_dataset.csv", index_col=0, parse_dates=True)
df_close = pd.read_csv("Data/btc_final.csv", index_col=0, parse_dates=True)['Close']
y = df['target_log_return']
X = df.drop(columns=['target_log_return'])


select_cols = [
    'log_return', 'log_return_lag_1', 'log_return_lag_2','daily_range_lag_1',
    'volume_change', 'oi_change', 'fng_value', 'funding_rate', 'funding_rate_lag_1',
    'log_return_7d', 'volatility_7d', 'ewma_vol_7d', 'ewma_vol_14d',
    'range_7d', 'range_14d', 'volume_change_7d', 'oi_change_7d', 'sp500_log_return', 
    'sp500_log_return_lag_2', 'sp500_log_return_14d', 'ewma_sp500_log_return_7d'
]
X = X[select_cols]

# Evitam impartirea la zero setam valoarea minima a volatilitatii la 1e-8
volatility_7d = df['volatility_7d'].clip(lower=1e-8)
y_original = y.copy()
y = y_original / volatility_7d  # Noul target devine scorul Z

CROSS_VAL_SIZE = 55  # marime fixa a ferestrei de cross-validare pentru antrenare si prezicere

# 80% date de antrenare, 20% date de test
test_ratio = 0.20
split_index = int(len(X) * (1 - test_ratio))

X_tune = X.iloc[:split_index]
y_tune = y.iloc[:split_index]
X_test_final = X.iloc[split_index:]
y_test_final = y.iloc[split_index:]

print(f"Date totale: {len(X)}")
print(f"Date tuning (Optuna + Expanding Window): {len(X_tune)} ({X_tune.index[0].date()} -> {X_tune.index[-1].date()})")
print(f"Date test held-out: {len(X_test_final)} ({X_test_final.index[0].date()} -> {X_test_final.index[-1].date()})")

# Walk-forward (expanding window) validation pe datele de tuning
n_splits = 5
tss = TimeSeriesSplit(n_splits)


def train_and_predict_expanding(X_all, y_all, y_real_all, vol_all, test_start_idx, test_end_idx, params, collect_importances=False):
    """
    Antrenare cu expanding window: pentru fiecare zi din test, antreneaza pe TOATE datele anterioare
    (minus ultimele CROSS_VAL_SIZE zile, folosite ca set de cross-validare pentru early stopping).
    X_all, y_all: datele COMPLETE pt antrenament (z-scores)
    y_real_all, vol_all: return-ul logaritmic real si volatilitatea, folosite EXCLUSIV dupa predictie pt rescalare
    """
    all_predictions_real = []
    all_real = []
    all_importances = []

    for t in range(test_start_idx, test_end_idx):
        train_end = t - CROSS_VAL_SIZE
        cv_start = t - CROSS_VAL_SIZE
        cv_end = t

        X_train = X_all.iloc[:train_end]
        y_train = y_all.iloc[:train_end]
        X_cv = X_all.iloc[cv_start:cv_end]
        y_cv = y_all.iloc[cv_start:cv_end]
        X_test_day = X_all.iloc[[t]]
        
        # Extragem valorile reale pt rescalarea si evaluarea finala a zilei t
        y_real_day = y_real_all.iloc[t]
        vol_day = vol_all.iloc[t]

        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_cv_scaled = scaler.transform(X_cv)
        X_test_scaled = scaler.transform(X_test_day)

        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_cv_scaled, y_cv)],
            verbose=False
        )

        # Predicția modelului este un Z-score
        pred_z = model.predict(X_test_scaled)[0]
        
        # Rescalăm predicția la log_return
        pred_real = pred_z * vol_day

        all_predictions_real.append(pred_real)
        all_real.append(y_real_day)

        if collect_importances:
            all_importances.append(model.feature_importances_)

    return np.array(all_predictions_real), np.array(all_real), all_importances


# functia obiectiv - expanding window pe datele de tuning (optimizare scorul Z)
def objective(trial):
    param = {
        'n_estimators': 1000,
        'objective': 'reg:squarederror',
        'early_stopping_rounds': 50,

        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 2, 5),
        'min_child_weight': trial.suggest_int('min_child_weight', 5, 25),
        'gamma': trial.suggest_float('gamma', 0.0, 0.3),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 3.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 3.0, log=True)
    }

    all_predictions = []
    all_real = []

    # Walk-forward doar pe X_tune, y_tune
    for fold, (train_index, test_index) in enumerate(tss.split(X_tune)):

        X_train_full = X_tune.iloc[train_index]
        y_train_full = y_tune.iloc[train_index]

        X_test = X_tune.iloc[test_index]
        y_test = y_tune.iloc[test_index]

        cross_val_size = int(len(X_train_full) * 0.15)
        X_train = X_train_full.iloc[:-cross_val_size]
        y_train = y_train_full.iloc[:-cross_val_size]

        X_cross_val = X_train_full.iloc[-cross_val_size:]
        y_cross_val = y_train_full.iloc[-cross_val_size:]

        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_cross_val_scaled = scaler.transform(X_cross_val)
        X_test_scaled = scaler.transform(X_test)

        xgb_model = xgb.XGBRegressor(**param)
        xgb_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_cross_val_scaled, y_cross_val)],
            verbose=False
        )
        y_pred = xgb_model.predict(X_test_scaled)

        # Eroarea MAE per fold pe scorul Z
        fold_mae = mean_absolute_error(y_test, y_pred)
        trial.report(fold_mae, fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

        all_predictions.extend(y_pred)
        all_real.extend(y_test)

    # MAE global pe scorul Z
    return mean_absolute_error(all_real, all_predictions)


if __name__ == "__main__":
    # # --- 1. Tuning ---
    # print("Se intializeaza Optuna pentru hyperparameter tuning (Expanding Window)")
    # study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
    # study.optimize(objective, n_trials=200)
    # print("\n" + "=" * 40)
    # print("Tuning Complet! Cele mai bune rezultate:")
    # print("=" * 40)
    # print(f"Cel mai bun MAE (Z-score): {study.best_value:.5f}")
    # print("Cei mai buni hiperparametri:")
    
    # for key, value in study.best_params.items():
    #     print(f"    '{key}': {value},")

    # --- 2. Evaluarea Finala pe setul held-out (Expanding Window, zi cu zi) ---
    best_params = {
        'n_estimators': 1000,
        'objective': 'reg:squarederror',
        'early_stopping_rounds': 50,
        'learning_rate': 0.08924369218740674,
        'max_depth': 5,
        'min_child_weight': 11,
        'gamma': 0.008081778244439225,
        'reg_alpha': 0.008348724776227083,
        'reg_lambda': 0.7435977057946339,
    }

    print("\nEvaluare finala cu Expanding Window pe setul held-out...")
    print(f"Se re-antreneaza modelul pe toate datele disponibile pentru fiecare din cele {len(X_test_final)} zile de test...")

    # Folosim TOATE datele (tune + test) ca sursa, dar prezicem doar indicii test
    # Pentru fiecare zi t, modelul se antreneaza pe TOATE datele de la inceput pana la t
    y_pred, y_real, importances = train_and_predict_expanding(
        X, y,
        y_real_all=y_original,
        vol_all=volatility_7d,
        test_start_idx=split_index,
        test_end_idx=len(X),
        params=best_params,
        collect_importances=True
    )

    test_indices = X_test_final.index

    # Metrici pe log returns
    final_mae = mean_absolute_error(y_real, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_real, y_pred))

    # MAPE calculat pe preturi absolute
    results = pd.DataFrame({
        'pred_log_return': y_pred,
        'real_log_return': y_real,
    }, index=test_indices)

    results['close_today'] = df_close.loc[results.index].values
    results['predicted_price'] = results['close_today'] * np.exp(results['pred_log_return'])
    results['actual_price'] = results['close_today'] * np.exp(results['real_log_return'])
    results.to_csv("Ansamblu/btc_xgb_prices.csv")

    final_mape = mean_absolute_percentage_error(results['actual_price'], results['predicted_price']) * 100

    # Baseline
    naive_mae = mean_absolute_error(y_real, np.zeros(len(y_real)))

    # Directional Accuracy
    pred_direction = np.sign(y_pred)
    real_direction = np.sign(y_real)
    directional_accuracy = np.mean(pred_direction == real_direction) * 100

    print("\n" + "=" * 40)
    print("REZULTATE FINALE - EXPANDING WINDOW (HELD-OUT)")
    print("=" * 40)
    print(f"Perioada test: {test_indices[0].date()} -> {test_indices[-1].date()} ({len(y_pred)} zile)")
    print(f"MAE Global: {final_mae:.5f}")
    print(f"MAE Naive: {naive_mae:.5f}")
    print(f"RMSE Global: {final_rmse:.5f}")
    print(f"MAPE Global: {final_mape:.2f}%")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    # --- Simulare Investitionala ---
    initial_capital = 100.0
    capital = initial_capital
    buy_and_hold_capital = initial_capital
    
    portfolio_values = []
    buy_and_hold_values = []
    
    for real_ret, pred_ret in zip(results['real_log_return'], results['pred_log_return']):
        simple_ret = np.exp(real_ret) - 1
        
        # Daca prezice crestere (> 0), luam pozitie Long (1x)
        # Daca prezice scadere (<= 0), luam pozitie Short (1x)
        position = 1 if pred_ret > 0 else -1
        
        capital *= (1 + position * simple_ret)
        
        # Pentru comparatie: strategia de a cumpara si a pastra
        buy_and_hold_capital *= (1 + simple_ret)
        
        portfolio_values.append(capital)
        buy_and_hold_values.append(buy_and_hold_capital)
        
    results['portfolio_value'] = portfolio_values
    results['buy_and_hold_value'] = buy_and_hold_values
    
    print(f"\n--- Simulare Investitionala Long/Short (Fara taxe) ---")
    print(f"Capital Initial: {initial_capital:.2f}")
    print(f"Valoare Finala (Model XGBoost Long/Short): {capital:.2f} ({(capital/initial_capital - 1)*100:.2f}%)")
    print(f"Valoare Finala (Buy & Hold): {buy_and_hold_capital:.2f} ({(buy_and_hold_capital/initial_capital - 1)*100:.2f}%)\n")

    # Feature importance (medie pe toate modelele)
    avg_importances = np.mean(importances, axis=0)

    feature_imp_df = pd.DataFrame({
        'Variabila': X.columns,
        'Importanta': avg_importances
    })

    feature_imp_df = feature_imp_df.sort_values(by='Importanta', ascending=False)
    print(feature_imp_df.to_string(index=False))

    plt.figure(figsize=(10, 6))
    plt.barh(feature_imp_df['Variabila'][:15][::-1], feature_imp_df['Importanta'][:15][::-1])
    plt.xlabel('Importanta Relativa Medie (Gain)')
    plt.title('Top 15 Variabile Bitcoin - Expanding Window (Agregat)')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    # plt.show()

    # Plot: Pret Real vs Pret Prezis
    plt.figure(figsize=(14, 6))
    plt.plot(results.index, results['actual_price'], label='Pret Real', linewidth=1)
    plt.plot(results.index, results['predicted_price'], label='Pret Prezis', linewidth=1, alpha=0.7)
    plt.xlabel('Data')
    plt.ylabel('Pret BTC (USD)')
    plt.title('XGBoost Expanding Window: Pret Real vs Pret Prezis (Held-Out)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    # plt.show()

    # Plot: Log Return Prezis vs Real
    plt.figure(figsize=(14, 6))
    plt.plot(results.index, results['real_log_return'], label='Log Return Real', linewidth=1)
    plt.plot(results.index, results['pred_log_return'], label='Log Return Prezis', linewidth=1, alpha=0.7)
    plt.xlabel('Data')
    plt.ylabel('Log Return')
    plt.title('XGBoost Expanding Window: Log Return Real vs Prezis (Held-Out)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
