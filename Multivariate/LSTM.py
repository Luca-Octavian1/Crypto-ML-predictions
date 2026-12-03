import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import optuna
from sklearn.model_selection import TimeSeriesSplit
import random

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Utilizare device: {device}")

selected_cols = [
    'log_return', 'daily_range', 'oi_change', 'fng_value', 'funding_rate', 'ewma_vol_7d'
    ]

df = pd.read_csv("Multivariate/mltv_dataset.csv", index_col=0, parse_dates=True)
df_close = pd.read_csv("Data/btc_final.csv", index_col=0, parse_dates=True)['Close']
y = df['target_log_return']
X = df.drop(columns=['target_log_return'])
X = X[selected_cols]

# 80% date de antrenare, 20% date de test
test_ratio = 0.20
split_index = int(len(X) * (1 - test_ratio))

X_tune = X.iloc[:split_index]
y_tune = y.iloc[:split_index]
X_test_final = X.iloc[split_index:]
y_test_final = y.iloc[split_index:]

print(f"Date totale: {len(X)}")
print(f"Date tuning: {len(X_tune)} ({X_tune.index[0].date()} -> {X_tune.index[-1].date()})")
print(f"Date test held-out: {len(X_test_final)} ({X_test_final.index[0].date()} -> {X_test_final.index[-1].date()})")


def create_sequences(X, y, time_steps):
    """
    Transforms the data into sequences for the neural network
    """
    Xs, ys = [], []
    for i in range(len(X)-time_steps+1):
        Xs.append(X[i:(i+time_steps)])
        ys.append(y[i+time_steps-1])
    return np.array(Xs), np.array(ys)


class LuongAttention(nn.Module):
    def __init__(self, hidden_size):
        super(LuongAttention, self).__init__()
        self.W_a = nn.Linear(hidden_size, hidden_size) # to compute scores

    def forward(self, hidden, encoder_outputs):
        # hidden: (num_layers (1), batch_size, hidden_size)
        # encoder_outputs: (batch_size, time_steps, hidden_size)
        hidden = hidden.squeeze(0)  # (batch_size, hidden_size)
        energy = self.W_a(encoder_outputs)  # (batch_size, time_steps, hidden_size)
        hidden_unsqueeze = hidden.unsqueeze(2)  # (batch_size, hidden_size, 1)
        score = torch.bmm(energy, hidden_unsqueeze) # (batch_size, time_steps, 1)
        attention_weights = torch.softmax(score, dim=1) # (batch_size, time_steps, 1)
        context_vector = attention_weights * encoder_outputs  # (batch_size, time_steps, hidden_size)
        context_vector = torch.sum(context_vector, dim=1)  # (batch_size, hidden_size)

        return context_vector, attention_weights


class LSTMModel(nn.Module):
    """
    Model LSTM imbunatatit cu mecanism Luong Attention (General) si Concatenare
    """
    def __init__(self, input_size, units, dropout_rate):
        super(LSTMModel, self).__init__()
        # batch_first=True asigură input de tip (batch, seq, feature) ca în Keras
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=units, batch_first=True)
        self.attention = LuongAttention(hidden_size=units)
        self.dropout = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(units * 2, 1)

    def forward(self, x):
        # x shape: (batch_size, time_steps, features)
        # out shape: (batch_size, time_steps, hidden_size)
        out, (hidden, cell) = self.lstm(x)
        
        context_vector, attn_weights = self.attention(hidden, out)
        hidden_squeezed = hidden.squeeze(0)
        
        concat_vector = torch.cat((context_vector, hidden_squeezed), dim=1)
        
        out = self.dropout(concat_vector)
        out = self.dense(out)
        return out


def train_pytorch_model(model, train_loader, val_loader, learning_rate, epochs, patience, weight_decay):
    """
    Manual training loop
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float('inf')
    best_weights = None
    epochs_no_improve = 0
    
    for epoch in range(epochs):

        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions.squeeze(-1), y_batch) # squeeze to remove the last dimension (that was 1)
            loss.backward()
            optimizer.step()
            

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = model(X_batch)
                batch_loss = criterion(predictions.squeeze(-1), y_batch) # returns the mean of the errors
                val_loss += batch_loss.item() * X_batch.size(0) # returns the whole error    
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break
                
    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model


def walk_forward_test(X_full, y_full, start_test_index, time_steps, params, step=7, verbose=True):
    """
    Go through the data, retrains a model every 7 days, outputs
    the predictions and the real values
    """
    pred_values = []
    real_values = []
    
    for i in range(start_test_index, len(X_full), step):
        if verbose:
            print(f'\n---Antrenare model pentru zilele: {i-start_test_index}-{i-start_test_index+step}')

        X_train_window = X_full.iloc[:i]
        y_train_window = y_full.iloc[:i]
        
        X_test_window = X_full.iloc[i - time_steps+1 : i + step]
        y_test_window = y_full.iloc[i - time_steps+1 : i + step]

        val_size = int(len(X_train_window) * 0.15)
        train_size = len(X_train_window) - val_size

        scaler = RobustScaler()
        scaler.fit(X_train_window.iloc[:train_size])

        X_train_scaled = scaler.transform(X_train_window)
        X_test_scaled = scaler.transform(X_test_window)
        # Convert to numpy array
        y_train_scaled = y_train_window.values
        y_test_scaled = y_test_window.values

        X_train_seq_full, y_train_seq_full = create_sequences(X_train_scaled, y_train_scaled, time_steps)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, time_steps)

        if len(X_test_seq) == 0:
            break
        
        X_train_seq = X_train_seq_full[:-val_size]
        y_train_seq = y_train_seq_full[:-val_size]
        X_val_seq = X_train_seq_full[-val_size:]
        y_val_seq = y_train_seq_full[-val_size:]

        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), 
                                      torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), 
                                    torch.tensor(y_val_seq, dtype=torch.float32))
        test_dataset = TensorDataset(torch.tensor(X_test_seq, dtype=torch.float32), 
                                     torch.tensor(y_test_seq, dtype=torch.float32))

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        # Instantierea modelului
        input_size = X_train_seq.shape[2]
        model = LSTMModel(input_size=input_size, units=params['units'], dropout_rate=params['dropout_rate'])
        model = model.to(device)

        # Antrenarea modelului
        model = train_pytorch_model(model, train_loader, val_loader, 
                                    learning_rate=params['learning_rate'], 
                                    epochs=100, patience=5,
                                    weight_decay=params['weight_decay'])
        
        # Testare / Previziuni
        model.eval()
        batch_preds = []
        with torch.no_grad():
            for X_batch, _ in test_loader:
                X_batch = X_batch.to(device)
                preds = model(X_batch)
                batch_preds.extend(preds.cpu().numpy().flatten())
                
        pred_values.extend(batch_preds)
        real_values.extend(y_test_seq)

    return np.array(pred_values), np.array(real_values)


def cross_validate_lstm(trial, units, dropout_rate, learning_rate, weight_decay, time_steps):
    tss = TimeSeriesSplit(n_splits=5)
    maes = []
    
    # Folosim splitul pe setul de tuning (X_tune, y_tune)
    for step, (train_index, val_index) in enumerate(tss.split(X_tune)):
        X_train_fold = X_tune.iloc[train_index]
        y_train_fold = y_tune.iloc[train_index]
        
        val_start = val_index[0]
        val_end = val_index[-1]
        
        # Ne întoarcem cu (time_steps - 1) zile înainte de prima zi de validare
        context_start = max(0, val_start - time_steps + 1)
        
        X_val_fold_extended = X_tune.iloc[context_start : val_end + 1]
        y_val_fold_extended = y_tune.iloc[context_start : val_end + 1]
        
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_fold)
        X_val_scaled = scaler.transform(X_val_fold_extended)
        
        y_train_scaled = y_train_fold.values
        y_val_scaled = y_val_fold_extended.values
        
        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, time_steps)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, time_steps)

        
        # Ignoram foldurile unde numarul de time_steps este mai mare decat dimensiunea setului curent
        if len(X_val_seq) == 0 or len(X_train_seq) == 0:
            continue
            
        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32), 
                                      torch.tensor(y_train_seq, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32), 
                                    torch.tensor(y_val_seq, dtype=torch.float32))
                                    
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        input_size = X_train_seq.shape[2]
        model = LSTMModel(input_size=input_size, units=units, dropout_rate=dropout_rate).to(device)
        
        model = train_pytorch_model(model, train_loader, val_loader, 
                                    learning_rate=learning_rate, epochs=100, patience=5,
                                    weight_decay=weight_decay)
                                    
        # Evaluam performanta pe fold-ul de validare (aflam MAE-ul)
        model.eval()
        fold_loss = 0.0
        criterion = nn.L1Loss()
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                batch_loss = criterion(preds.squeeze(-1), y_batch)
                fold_loss += batch_loss.item() * X_batch.size(0)
        
        fold_mae = fold_loss / len(val_loader.dataset)
        maes.append(fold_mae)
        
        # ===== Pruning Optuna =====
        trial.report(fold_mae, step)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    if not maes:
        # Penalizare daca parametrii invalideaza modelul pe folduri
        return float('inf')
        
    return np.mean(maes)


def objective(trial):
    params = {
        'units': trial.suggest_int('units', 32, 128),
        'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.35),
        'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.01, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 0.00001, 0.01, log=True),
        'time_steps': 7
    }
    
    return cross_validate_lstm(trial, **params)

def run_optuna():
    print("Se intializeaza Optuna pentru hyperparameter tuning (TimeSeriesSplit)")
    study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=50)
    print("\n" + "=" * 40)
    print("Tuning Complet! Cele mai bune rezultate:")
    print("=" * 40)
    print(f"Cel mai bun MAE: {study.best_value:.5f}")
    print("Cei mai buni hiperparametri:")
    for key, value in study.best_params.items():
        print(f"    '{key}': {value},")

def evaluate_params_on_validation(params, seed):
    seed_everything(seed)
    
    tss = TimeSeriesSplit(n_splits=5)
    splits = list(tss.split(X_tune))
    train_index, val_index = splits[-1]
    val_start_index = val_index[0]
    
    # Rulam fara a face spam in consola
    pred_values, real_values = walk_forward_test(
        X_tune, y_tune, val_start_index, 
        time_steps=params['time_steps'], params=params, verbose=False
    )
    
    mae = mean_absolute_error(real_values, pred_values)
    da = np.mean(np.sign(real_values) == np.sign(pred_values)) * 100
    
    # Simulare investitionala
    test_dates = X_tune.iloc[val_start_index:].index[:len(pred_values)]
    
    initial_capital = 100.0
    capital = initial_capital
    
    for real_ret, pred_ret in zip(real_values, pred_values):
        simple_ret = np.exp(real_ret) - 1
        position = 1 if pred_ret > 0 else -1
        capital *= (1 + position * simple_ret)
        
    simulated_return = (capital / initial_capital - 1) * 100
    
    return da, mae, simulated_return


def run_robustness_tuning(n_iterations=10, optuna_trials=50):
    output_file = "Multivariate/Tuning_results/lstm.txt"
    seeds_to_test = [105, 10, 15, 1, 5]
    
    with open(output_file, "w") as f:
        f.write("=== REZULTATE TUNING ROBUST LSTM ===\n\n")
    
    for i in range(n_iterations):
        print(f"\n{'='*50}")
        print(f"[{i+1}/{n_iterations}] Incepere optimizare Optuna ({optuna_trials} trials)...")
        
        # Setam un seed aleator pentru Optuna, ca sa caute "in the wild"
        random_seed = random.randint(0, 100000)
        seed_everything(random_seed)
        
        # Suprimam logurile standard Optuna sa nu umplem consola prea mult
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=optuna_trials)
        
        best_params = study.best_params
        best_params['time_steps'] = 7
        
        print(f"[{i+1}/{n_iterations}] Optuna (Seed {random_seed}) a terminat. MAE best: {study.best_value:.5f}")
        print(f"Parametri: {best_params}")
        print(f"Incepere evaluare pe {len(seeds_to_test)} seed-uri fixe: {seeds_to_test}")
        
        da_list, mae_list, ret_list = [], [], []
        
        for seed in seeds_to_test:
            print(f"  -> Evaluare pe seed: {seed} ...", end="", flush=True)
            da, mae, ret = evaluate_params_on_validation(best_params, seed)
            da_list.append(da)
            mae_list.append(mae)
            ret_list.append(ret)
            print(f" Gata! (DA: {da:.2f}%, Ret: {ret:.2f}%)")
            
        da_mean, da_std = np.mean(da_list), np.std(da_list)
        mae_mean, mae_std = np.mean(mae_list), np.std(mae_list)
        ret_mean, ret_std = np.mean(ret_list), np.std(ret_list)
        
        print(f"[{i+1}/{n_iterations}] REZULTATE FINALE ITERATIA {i+1}:")
        print(f"  DA: {da_mean:.2f}% (+/- {da_std:.2f}%) | Ret: {ret_mean:.2f}% (+/- {ret_std:.2f}%)")
        
        # Scriere in fisier txt
        with open(output_file, "a") as f:
            f.write(f"Iteratia {i+1}:\n")
            f.write(f"Seed antrenare Optuna: {random_seed}\n")
            f.write(f"Parametri: {best_params}\n")
            f.write(f"DA: Medie = {da_mean:.2f}%, StdDev = {da_std:.2f}%\n")
            f.write(f"MAE: Medie = {mae_mean:.5f}, StdDev = {mae_std:.5f}\n")
            f.write(f"Simulare Investitionala (Profit/Pierdere %): Medie = {ret_mean:.2f}%, StdDev = {ret_std:.2f}%\n")
            f.write("-" * 50 + "\n")
            
    print(f"\nTuning complet! Rezultatele au fost salvate in {output_file}")

def run_final_test(cv_set=False, plot=True, verbose=True):
    if cv_set == False:
        if verbose: print(f"\n--- Evaluare pe Setul de Test Held-Out ---")
        pred_values, real_values = walk_forward_test(X, y, split_index, time_steps=best_params['time_steps'], params=best_params, verbose=verbose)
        test_dates = X_test_final.index[:len(pred_values)]
    else:
        if verbose: print(f"\n--- Evaluare pe Setul de Cross-Validation (Ultimul Fold) ---")
        tss = TimeSeriesSplit(n_splits=5)
        splits = list(tss.split(X_tune))
        train_index, val_index = splits[-1]
        val_start_index = val_index[0]
        
        pred_values, real_values = walk_forward_test(X_tune, y_tune, val_start_index, time_steps=best_params['time_steps'], params=best_params, verbose=verbose)
        test_dates = X_tune.iloc[val_start_index:].index[:len(pred_values)]
    
    mae_test = mean_absolute_error(real_values, pred_values)
    mae_naive = mean_absolute_error(real_values, np.zeros(len(real_values)))
    rmse_test = np.sqrt(np.mean((real_values - pred_values)**2))
    da_test = np.mean(np.sign(real_values) == np.sign(pred_values)) * 100
    
    if verbose:
        print(f"MAE Test: {mae_test:.5f}")
        print(f"MAE Naive: {mae_naive:.5f}")
        print(f"RMSE Test: {rmse_test:.5f}")
        print(f"Directional Accuracy Test: {da_test:.2f}%")

    real_close = df_close.loc[test_dates].values

    # Deplasăm indexul cu o zi înainte pentru că valorile calculate reprezintă prețurile pentru T+1
    # target_dates = test_dates + pd.Timedelta(days=1)

    df_prices = pd.DataFrame({
        'Real_log_return': real_values,
        'Pred_log_return': pred_values,
        'Real_Close': np.exp(real_values) * real_close,
        'Predicted_Close': np.exp(pred_values) * real_close 
    }, index=test_dates)
    # }, index=target_dates)
    mape_test = np.mean(np.abs((df_prices['Real_Close'] - df_prices['Predicted_Close']) / df_prices['Real_Close'])) * 100
    if verbose:
        print(f"MAPE Test (Preturi): {mape_test:.2f}%")

    # --- Simulare Investitionala ---
    initial_capital = 100.0
    capital = initial_capital
    buy_and_hold_capital = initial_capital
    
    portfolio_values = []
    buy_and_hold_values = []
    
    for real_ret, pred_ret in zip(df_prices['Real_log_return'], df_prices['Pred_log_return']):
        simple_ret = np.exp(real_ret) - 1
        
        # Daca prezice crestere (> 0), luam pozitie Long (1x)
        # Daca prezice scadere (<= 0), luam pozitie Short (1x)
        position = 1 if pred_ret > 0 else -1
        
        capital *= (1 + position * simple_ret)
        
        # Pentru comparatie: strategia de a cumpara si a pastra
        buy_and_hold_capital *= (1 + simple_ret)
        
        portfolio_values.append(capital)
        buy_and_hold_values.append(buy_and_hold_capital)
        
    df_prices['Portfolio_Value'] = portfolio_values
    df_prices['Buy_and_Hold_Value'] = buy_and_hold_values
    
    simulated_return = (capital / initial_capital - 1) * 100
    
    if verbose:
        print(f"\n--- Simulare Investitionala Long/Short (Fara taxe) ---")
        print(f"Capital Initial: {initial_capital:.2f}")
        print(f"Valoare Finala (Model LSTM Long/Short): {capital:.2f} ({simulated_return:.2f}%)")
        print(f"Valoare Finala (Buy & Hold): {buy_and_hold_capital:.2f} ({(buy_and_hold_capital/initial_capital - 1)*100:.2f}%)\n")

    # Salvare rezultate in all_predictions.csv
    master_df = pd.read_csv("all_predictions.csv", index_col=0, parse_dates=True)
        
    if 'real_log_return' not in master_df.columns:
        master_df['real_log_return'] = df_prices['Real_log_return']
        master_df['real_price'] = df_prices['Real_Close']
    else:
        master_df['real_log_return'] = master_df['real_log_return'].combine_first(df_prices['Real_log_return'])
        master_df['real_price'] = master_df['real_price'].combine_first(df_prices['Real_Close'])
        
    master_df['lstm_mv_log_return'] = df_prices['Pred_log_return']
    master_df['lstm_mv_price'] = df_prices['Predicted_Close']
    
    master_df.to_csv("all_predictions.csv")
    if verbose:
        print(f"Predictiile lstm_mv au fost salvate in all_predictions.csv!")

    if plot:
        # Plot: Log Return Prezis vs Real
        plt.figure(figsize=(14, 6))
        plt.plot(df_prices.index, df_prices['Real_log_return'], label='Log Return Real', linewidth=1)
        plt.plot(df_prices.index, df_prices['Pred_log_return'], label='Log Return Prezis', linewidth=1, alpha=0.7)
        plt.xlabel('Data')
        plt.ylabel('Log Return')
        plt.title('LSTM Expanding Window (PyTorch): Log Return Real vs Prezis')
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()

    return mae_test, rmse_test, mape_test, da_test, simulated_return


def run_multiple_tests(n_runs=10):
    output_file = "Multivariate/Test_results/lstm_results.txt"
    
    maes, rmses, mapes, das, rets = [], [], [], [], []
    
    with open(output_file, "w") as f:
        f.write("=== REZULTATE TEST MULTIPLU LSTM ===\n\n")
    
    seeds = [2026, 226, 206, 202, 62, 26, 20, 22, 6, 2]
    
    print(f"\nIncepere {n_runs} rulari pe setul de test cu seeds fixe:")
    for i in range(n_runs):
        current_seed = seeds[i] if i < len(seeds) else random.randint(0, 100000)
        seed_everything(current_seed)
        
        print(f"  -> Evaluare pe seed: {current_seed} ... ", end="", flush=True)
        
        mae, rmse, mape, da, ret = run_final_test(cv_set=False, plot=False, verbose=False)
        
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        das.append(da)
        rets.append(ret)
        
        print(f"Gata! (DA: {da:.2f}%, Ret: {ret:.2f}%)")
        
        with open(output_file, "a") as f:
            f.write(f"Seed: {current_seed} | DA: {da:.2f}% | Ret: {ret:.2f}% | MAE: {mae:.5f} | RMSE: {rmse:.5f} | MAPE: {mape:.2f}%\n")
            
    da_mean = np.mean(das)
    mae_mean = np.mean(maes)
    rmse_mean = np.mean(rmses)
    mape_mean = np.mean(mapes)
    ret_mean = np.mean(rets)
    
    print(f"\n=== REZULTATE MEDII ({n_runs} RUN-URI) ===")
    print(f"MAE:  {mae_mean:.5f}")
    print(f"RMSE: {rmse_mean:.5f}")
    print(f"MAPE: {mape_mean:.2f}%")
    print(f"DA:   {da_mean:.2f}%")
    print(f"Ret:  {ret_mean:.2f}%")
    
    with open(output_file, "a") as f:
        f.write("\n=== REZULTATE MEDII ===\n")
        f.write(f"MAE:  {mae_mean:.5f}\n")
        f.write(f"RMSE: {rmse_mean:.5f}\n")
        f.write(f"MAPE: {mape_mean:.2f}%\n")
        f.write(f"DA:   {da_mean:.2f}%\n")
        f.write(f"Ret:  {ret_mean:.2f}%\n")



if __name__ == "__main__":

    # run_robustness_tuning(n_iterations=10, optuna_trials=50)
    
    best_params = {
        'units': 54, 
        'dropout_rate': 0.28404080305432666, 
        'learning_rate': 0.0047189684630870804, 
        'weight_decay': 0.008740444934092297, 
        'time_steps': 7
    }
    
    # run_multiple_tests()
    
    seed_everything(2004)
    run_final_test()