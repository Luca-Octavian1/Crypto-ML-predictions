import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, accuracy_score
from sklearn.model_selection import TimeSeriesSplit
import optuna
import matplotlib.pyplot as plt

df = pd.read_csv("xgb/btc_xgb_dataset.csv", index_col=0, parse_dates=True)
df_close = pd.read_csv("Data/btc_final.csv", index_col=0, parse_dates=True)['Close']
y = df['target_log_return']
X = df.drop(columns=['target_log_return'])


select_cols = [
    'log_return', 'log_return_lag_1', 'log_return_lag_2',
    'daily_range_lag_1', 'daily_range_lag_2',
    'volume_change_lag_1', 'volume_change_lag_2', 'oi_change_lag_1',
    'oi_change_lag_2', 'fng_value_lag_1',
    'funding_rate',
    'log_return_14d', 'volatility_7d', 'volume_change_7d',
    'volume_change_14d', 'oi_change_7d', 'oi_change_14d',
    'funding_rate_7d', 'macd_line',
    'macd_histogram', 'rsi_14', 'bollinger_b_pct', 'sp500_log_return',
    'sp500_log_return_lag_1', 'sp500_log_return_14d',
    'ewma_sp500_log_return_7d'
]
X = X[select_cols]


y_original = y.copy()
y = np.where(y_original > 0, 1, 0)
y = pd.Series(y, index=y_original.index)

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
    X_all, y_all: datele COMPLETE pt antrenament (clase 0/1)
    y_real_all: return-ul logaritmic real, folosit EXCLUSIV dupa predictie pt calculare finala a acuratetii
    """
    all_predictions_real = []
    all_real = []
    all_importances = []
    all_probabilities = []

    for t in range(test_start_idx, test_end_idx):
        train_end = t - CROSS_VAL_SIZE
        cv_start = t - CROSS_VAL_SIZE
        cv_end = t

        X_train = X_all.iloc[:train_end]
        y_train = y_all.iloc[:train_end]
        X_cv = X_all.iloc[cv_start:cv_end]
        y_cv = y_all.iloc[cv_start:cv_end]
        X_test_day = X_all.iloc[[t]]
        
        # Extragem valorile reale pt evaluarea finala a zilei t
        y_real_day = y_real_all.iloc[t]

        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_cv_scaled = scaler.transform(X_cv)
        X_test_scaled = scaler.transform(X_test_day)

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_cv_scaled, y_cv)],
            verbose=False
        )

        # Predicția modelului este clasa (0 sau 1)
        pred_class = model.predict(X_test_scaled)[0]
        
        # Probabilitatea pentru clasa 1 (creștere) ideală pentru mediere (soft voting) cu algoritmii GRU
        pred_prob = model.predict_proba(X_test_scaled)[0][1]
        
        # -1 daca log_return prezis e negativ si 1 daca este pozitiv
        pred_real = 1 if pred_class == 1 else -1

        all_predictions_real.append(pred_real)
        all_probabilities.append(pred_prob)
        all_real.append(1 if y_real_day > 0 else -1)

        if collect_importances:
            all_importances.append(model.feature_importances_)

    return np.array(all_predictions_real), np.array(all_real), all_importances, np.array(all_probabilities)


# functia obiectiv - expanding window pe datele de tuning (optimizare Acuratete)
def objective(trial):
    param = {
        'n_estimators': 1000,
        'objective': 'binary:logistic',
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

        xgb_model = xgb.XGBClassifier(**param)
        xgb_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_cross_val_scaled, y_cross_val)],
            verbose=False
        )
        y_pred = xgb_model.predict(X_test_scaled)

        # Acuratete per fold
        fold_acc = accuracy_score(y_test, y_pred)
        trial.report(fold_acc, fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

        all_predictions.extend(y_pred)
        all_real.extend(y_test)

    # Acuratetea globala pe validation folds
    return accuracy_score(all_real, all_predictions)


if __name__ == "__main__":
    # # --- 1. Tuning ---
    # print("Se intializeaza Optuna pentru hyperparameter tuning (Expanding Window)")
    # study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
    # study.optimize(objective, n_trials=200)
    # print("\n" + "=" * 40)
    # print("Tuning Complet! Cele mai bune rezultate:")
    # print("=" * 40)
    # print(f"Cea mai buna Acuratete de cross-validare: {study.best_value:.5f}")
    # print("Cei mai buni hiperparametri:")
    
    # for key, value in study.best_params.items():
    #     print(f"    '{key}': {value},")

    # --- 2. Evaluarea Finala pe setul held-out (Expanding Window, zi cu zi) ---
    best_params = {
        'n_estimators': 1000,
        'objective': 'binary:logistic',
        'early_stopping_rounds': 50,
        'learning_rate': 0.010705512175649853,
        'max_depth': 5,
        'min_child_weight': 24,
        'gamma': 0.257926012654827,
        'reg_alpha': 0.019792528053851708,
        'reg_lambda': 0.1330646361474851,
    }

    print("\nEvaluare finala cu Expanding Window pe setul held-out...")
    print(f"Se re-antreneaza modelul pe toate datele disponibile pentru fiecare din cele {len(X_test_final)} zile de test...")

    # Folosim TOATE datele (tune + test) ca sursa, dar prezicem doar indicii test
    # Pentru fiecare zi t, modelul se antreneaza pe TOATE datele de la inceput pana la t
    y_pred, y_real, importances, y_probs = train_and_predict_expanding(
        X, y,
        y_real_all=y_original,
        test_start_idx=split_index,
        test_end_idx=len(X),
        params=best_params,
        collect_importances=True
    )

    test_indices = X_test_final.index

    # Putem salva și un DataFrame cu rezultatele pentru a-l citi în GRU mai târziu
    results = pd.DataFrame({
        'Date': test_indices,
        'XGB_Class_Predict': y_pred,
        'XGB_Class_Prob_Up': y_probs,
        'Real_Direction': y_real
    }).set_index('Date')
    results.to_csv("xgb_predictii_si_probabilitati.csv")
    print("\nProbabilitățile au fost extrase și salvate în 'xgb_predictii_si_probabilitati.csv'!")

    # Directional Accuracy (acuratetea propriu-zisa la -1/1)
    pred_direction = np.sign(y_pred)
    real_direction = np.sign(y_real)
    directional_accuracy = np.mean(pred_direction == real_direction) * 100

    print("\n" + "=" * 40)
    print("REZULTATE FINALE CLASIFICARE - EXPANDING WINDOW (HELD-OUT)")
    print("=" * 40)
    print(f"Perioada test: {test_indices[0].date()} -> {test_indices[-1].date()} ({len(y_pred)} zile)")
    print(f"Acuratete pe setul de test (Directional Accuracy): {directional_accuracy:.2f}%")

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

    # # Plot: Predictii clasa
    # plt.figure(figsize=(14, 6))
    # plt.plot(test_indices, y_real, label='Clasa Reala (-1/1)', marker='o', linestyle='', alpha=0.5)
    # plt.plot(test_indices, y_pred, label='Clasa Prezisa (-1/1)', marker='x', linestyle='', alpha=0.5)
    # plt.xlabel('Data')
    # plt.ylabel('Semn Return (Directie)')
    # plt.title('XGBoost Classification: Directie Reala vs. Prezisa')
    # plt.legend()
    # plt.grid(axis='y', linestyle='--', alpha=0.5)
    # plt.tight_layout()
    # plt.show()
