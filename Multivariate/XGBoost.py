import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
import optuna
import matplotlib.pyplot as plt

selected_cols = [
    'log_return', 'log_return_lag_1', 'log_return_lag_2', 'ewma_vol_7d', 
    'daily_range', 'daily_range_lag_1', 'daily_range_lag_2', 'range_7d',
    'oi_change', 'oi_change_lag_1', 'oi_change_lag_2', 'oi_change_7d',
    'fng_value', 'fng_value_lag_1', 'fng_value_lag_2', 'fng_value_7d',
    'funding_rate', 'funding_rate_lag_1', 'funding_rate_lag_2', 'funding_rate_7d',
]

df = pd.read_csv("Multivariate/mltv_dataset.csv", index_col=0, parse_dates=True)
df_close = pd.read_csv("Data/btc_final.csv", index_col=0, parse_dates=True)['Close']
y = df['target_log_return']
X = df.drop(columns=['target_log_return'])
X = X[selected_cols]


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


def train_and_predict_expanding(X_all, y_all, y_real_all, test_start_idx, test_end_idx, params, collect_importances=False):
    """
    Antrenare cu expanding window: pentru fiecare zi din test, antreneaza pe TOATE datele anterioare
    (minus ultimele CROSS_VAL_SIZE zile, folosite ca set de cross-validare pentru early stopping).
    X_all, y_all: datele COMPLETE pt antrenament 
    y_real_all: return-ul logaritmic real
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

        pred_real = model.predict(X_test_scaled)[0]
        
        all_predictions_real.append(pred_real)
        all_real.append(y_real_day)

        if collect_importances:
            all_importances.append(model.feature_importances_)

    return np.array(all_predictions_real), np.array(all_real), all_importances


# functia obiectiv - expanding window pe datele de tuning 
def objective(trial):
    param = {
        'n_estimators': 1000,
        'objective': 'reg:squarederror',
        'early_stopping_rounds': 50,

        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 2, 8),
        'min_child_weight': trial.suggest_int('min_child_weight', 3, 15),
        'gamma': trial.suggest_float('gamma', 0, 1e-4),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 0.1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 0.1, log=True),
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

        fold_mae = mean_absolute_error(y_test, y_pred)
        trial.report(fold_mae, fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

        all_predictions.extend(y_pred)
        all_real.extend(y_test)

    return mean_absolute_error(all_real, all_predictions)


def run_optuna():
    print("Se intializeaza Optuna pentru hyperparameter tuning (Expanding Window)")
    study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=200)
    print("\n" + "=" * 40)
    print("Tuning Complet! Cele mai bune rezultate:")
    print("=" * 40)
    print(f"Cel mai bun MAE: {study.best_value:.5f}")
    print("Cei mai buni hiperparametri:")
    
    for key, value in study.best_params.items():
        print(f"    '{key}': {value},")


def run_final_test(cv_set=False):
    if cv_set == False:
        print("\n--- Evaluare pe Setul de Test Held-Out ---")
        print(f"Se re-antreneaza modelul pe toate datele disponibile pentru fiecare din cele {len(X_test_final)} zile de test...")
        
    # Folosim TOATE datele (tune + test) ca sursa, dar prezicem doar indicii test
    # Pentru fiecare zi t, modelul se antreneaza pe TOATE datele de la inceput pana la t
        y_pred, y_real, importances = train_and_predict_expanding(
            X, y,
            y_real_all=y.copy(),
            test_start_idx=split_index,
            test_end_idx=len(X),
            params=best_params,
            collect_importances=True
        )
        test_indices = X_test_final.index
    else:
        print("\n--- Evaluare pe Setul de Cross-Validation (Ultimul Fold) ---")
        tss = TimeSeriesSplit(n_splits=5)
        splits = list(tss.split(X_tune))
        train_index, val_index = splits[-1]
        val_start_index = val_index[0]
        
        print(f"Se re-antreneaza modelul pentru fiecare din cele {len(val_index)} zile din ultimul fold CV...")
        
        y_pred, y_real, importances = train_and_predict_expanding(
            X_tune, y_tune,
            y_real_all=y_tune.copy(),
            test_start_idx=val_start_index,
            test_end_idx=len(X_tune),
            params=best_params,
            collect_importances=True
        )
        test_indices = X_tune.iloc[val_start_index:len(X_tune)].index

    # Metrici pe log returns
    final_mae = mean_absolute_error(y_real, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_real, y_pred))

    # MAPE calculat pe preturi absolute
    results = pd.DataFrame({
        'pred_log_return': y_pred,
        'real_log_return': y_real,
    }, index=test_indices)

    results['close_today'] = df_close.loc[results.index].values
    results['pred_price'] = results['close_today'] * np.exp(results['pred_log_return'])
    results['real_price'] = results['close_today'] * np.exp(results['real_log_return'])

    final_mape = mean_absolute_percentage_error(results['real_price'], results['pred_price']) * 100

    # Baseline
    naive_mae = mean_absolute_error(y_real, np.zeros(len(y_real)))

    # Directional Accuracy
    pred_direction = np.sign(y_pred)
    real_direction = np.sign(y_real)
    directional_accuracy = np.mean(pred_direction == real_direction) * 100

    print("\n" + "=" * 40)
    print("REZULTATE FINALE - EXPANDING WINDOW")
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

    # Salvare rezultate in all_predictions.csv
    master_df = pd.read_csv("all_predictions.csv", index_col=0, parse_dates=True)
        
    if 'real_log_return' not in master_df.columns:
        master_df['real_log_return'] = results['real_log_return']
        master_df['real_price'] = results['real_price']
    else:
        master_df['real_log_return'] = master_df['real_log_return'].combine_first(results['real_log_return'])
        master_df['real_price'] = master_df['real_price'].combine_first(results['real_price'])
        
    master_df['xgboost_mv_log_return'] = results['pred_log_return']
    master_df['xgboost_mv_price'] = results['pred_price']
    
    master_df.to_csv("all_predictions.csv")
    print(f"Predictiile xgboost_mv au fost salvate in all_predictions.csv!")

    # Feature importance (medie pe toate modelele)
    avg_importances = np.mean(importances, axis=0)

    feature_imp_df = pd.DataFrame({
        'Variabila': X.columns,
        'Importanta': avg_importances
    })

    feature_imp_df = feature_imp_df.sort_values(by='Importanta', ascending=False)
    
    # --- Agregare Importanta pe Variabila de Baza ---
    base_mapping = {
        'log_return': 'log_return',
        'log_return_lag_1': 'log_return',
        'log_return_lag_2': 'log_return',

        'daily_range': 'daily_range',
        'daily_range_lag_1': 'daily_range',
        'daily_range_lag_2': 'daily_range',
        'range_7d': 'daily_range',

        'volume_change': 'volume_change',
        'volume_change_lag_1': 'volume_change',
        'volume_change_lag_2': 'volume_change',
        'volume_change_7d': 'volume_change',

        'oi_change': 'oi_change',
        'oi_change_lag_1': 'oi_change',
        'oi_change_lag_2': 'oi_change',
        'oi_change_7d': 'oi_change',

        'fng_value': 'fng_value',
        'fng_value_lag_1': 'fng_value',
        'fng_value_lag_2': 'fng_value',
        'fng_value_7d': 'fng_value',

        'funding_rate': 'funding_rate',
        'funding_rate_lag_1': 'funding_rate',
        'funding_rate_lag_2': 'funding_rate',
        'funding_rate_7d': 'funding_rate',

        'sp500_log_return': 'sp500_log_return',
        'sp500_log_return_lag_1': 'sp500_log_return',
        'sp500_log_return_lag_2': 'sp500_log_return',
        'sp500_log_return_7d': 'sp500_log_return',

        'macd_line': 'macd',
        'macd_histogram': 'macd'
    }
    
    feature_imp_df['Base_Variable'] = feature_imp_df['Variabila'].map(base_mapping)
    
    # Grupăm și sumăm importanțele
    agg_imp_df = feature_imp_df.groupby('Base_Variable')['Importanta'].sum().reset_index()
    agg_imp_df = agg_imp_df.sort_values(by='Importanta', ascending=False)

    print("\n--- Importanta Individuala a fiecarui Feature ---")
    print(feature_imp_df[['Variabila', 'Importanta']].to_string(index=False))
    
    print("\n--- Importanta AGREGATA pe Variabila de Baza ---")
    print(agg_imp_df.to_string(index=False))

    # Plot Importanta Agregata
    plt.figure(figsize=(10, 6))
    plt.barh(agg_imp_df['Base_Variable'][::-1], agg_imp_df['Importanta'][::-1], color='teal')
    plt.xlabel('Importanta Relativa Medie Agregata (Gain Sum)')
    plt.title('Top Variabile de Baza - XGBoost')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    # plt.show()

    # Plot: Pret Real vs Pret Prezis
    plt.figure(figsize=(14, 6))
    plt.plot(results.index, results['real_price'], label='Pret Real', linewidth=1)
    plt.plot(results.index, results['pred_price'], label='Pret Prezis', linewidth=1, alpha=0.7)
    plt.xlabel('Data')
    plt.ylabel('Pret BTC (USD)')
    plt.title('XGBoost Expanding Window: Pret Real vs Pret Prezis')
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
    plt.title('XGBoost Expanding Window: Log Return Real vs Prezis')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # run_optuna()

    best_params = {
        'n_estimators': 1000,
        'objective': 'reg:squarederror',
        'early_stopping_rounds': 50,
        'learning_rate': 0.005012590732069271,
        'max_depth': 5,
        'min_child_weight': 8,
        'gamma': 3.6614443306462426e-05,
        'reg_alpha': 0.0002887525228362305,
        'reg_lambda': 0.017907564199566857,
    }

 
    # run_final_test(cv_set=True)
    run_final_test()
