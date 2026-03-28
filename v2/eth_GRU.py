import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
import optuna
import matplotlib.pyplot as plt
import copy

# ===== CONFIG =====
CROSS_VAL_SIZE = 55      # marime fixa cross-validare (zile)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# ===== 1. INCARCARE DATE =====
df = pd.read_csv("v2/eth_gru_dataset_v2.csv", index_col=0, parse_dates=True)
df_close = pd.read_csv("Data/eth_final.csv", index_col=0, parse_dates=True)['Close']

y = df['target_log_return']
X = df.drop(columns=['target_log_return'])

# Eliminam variabilele lag (GRU-ul vede secvente de zile, nu are nevoie de lag-uri manuale)
lag_cols = [c for c in X.columns if '_lag_' in c]
X = X.drop(columns=lag_cols)

print(f"Variabile folosite ({len(X.columns)}): {list(X.columns)}")

# ===== 2. SPLIT 80/20 =====
test_ratio = 0.20
split_index = int(len(X) * (1 - test_ratio))

X_tune = X.iloc[:split_index]
y_tune = y.iloc[:split_index]
X_test_final = X.iloc[split_index:]
y_test_final = y.iloc[split_index:]

print(f"Date totale: {len(X)}")
print(f"Date tuning: {len(X_tune)} ({X_tune.index[0].date()} -> {X_tune.index[-1].date()})")
print(f"Date test held-out: {len(X_test_final)} ({X_test_final.index[0].date()} -> {X_test_final.index[-1].date()})")


# ===== 3. FUNCTII UTILITARE =====

def create_sequences(X_arr, y_arr, seq_len):
    """
    Creeaza secvente de lungime seq_len din datele X (numpy array 2D) si y (numpy array 1D).
    Returneaza tensori PyTorch: X_seq (N, seq_len, n_features), y_seq (N,)
    """
    Xs, ys = [], []
    for i in range(seq_len - 1, len(X_arr)):
        Xs.append(X_arr[i - seq_len + 1:i + 1])
        ys.append(y_arr[i])
    return torch.FloatTensor(np.array(Xs)), torch.FloatTensor(np.array(ys))


# ===== 4. MODELUL GRU =====

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, fc_size=32):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.attention = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.fc_head = nn.Sequential(
            nn.Linear(hidden_size, fc_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_size, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        gru_out, _ = self.gru(x)                # (batch, seq_len, hidden_size)
        
        # Calculate attention weights
        attn_weights = self.attention(gru_out)  # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        
        # Multiply and sum to create context vector
        context_vector = torch.sum(attn_weights * gru_out, dim=1) # (batch, hidden_size)
        
        # Pass context vector to FC head instead of last_hidden
        out = self.fc_head(context_vector)        # (batch, 1)
        return out.squeeze(-1)                    # (batch,)


# ===== 5. ANTRENARE =====

class BraveLoss(nn.Module):
    def __init__(self, dir_weight=0.1, var_weight=0.5):
        super(BraveLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.dir_weight = dir_weight
        self.var_weight = var_weight

    def forward(self, y_pred, y_true):
        # 1. MSE clasic (pt acuratețea generală a prețului)
        loss_mse = self.mse(y_pred, y_true)
        
        # 2. Penalizare mică și sigură pentru direcție greșită
        sign_penalty = torch.mean(torch.relu(-(y_pred * torch.sign(y_true))))
        
        # 3. Penalizarea "Timidității" (Flatness Penalty)
        # Calculăm volatilitatea predicțiilor pe acest batch
        if len(y_pred) > 1:
            std_pred = torch.std(y_pred)
            std_true = torch.std(y_true)
        else:
            std_pred = torch.tensor(0.0, device=y_pred.device)
            std_true = torch.tensor(0.0, device=y_true.device)
            
        # Daca predicțiile sunt mai "plate" (std mai mic) decât realitatea, penalizăm modelul!
        var_penalty = torch.relu(std_true - std_pred)
        
        return loss_mse + self.dir_weight * sign_penalty + self.var_weight * var_penalty

def train_model(model, train_loader, val_loader, lr, epochs=100, patience=15):
    """
    Antreneaza modelul cu early stopping pe validation loss (SignPenaltyLoss).
    Returneaza modelul cu cele mai bune ponderi.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Scheduler: scale LR by 0.5 if no val_loss improvement for 4 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=4
    )
    
    # Folosim funcția custom care penalizează dacă predicțiile devin 0 (prea plate)
    criterion = BraveLoss(dir_weight=0.1, var_weight=0.5)
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(y_batch)
        train_loss /= len(train_loader.dataset)

        # --- Validare ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_loss += loss.item() * len(y_batch)
        val_loss /= len(val_loader.dataset)
        
        # --- Update LR Scheduler ---
        scheduler.step(val_loss)

        # --- Early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ===== 6. EXPANDING WINDOW - PREDICTIE (OPTIMIZAT) =====

def train_and_predict_expanding(X_all, y_all, test_start_idx, test_end_idx, hparams, warm_start=True):
    """
    Expanding window cu warm-starting:
    - O data la 7 zile: Scalerul se re-fit-eaza pe toata istoria pana la ziua t.
    - Modelul se re-antreneaza tot o data la 7 zile folosind noul scaler.
    - Pentru zilele intermediare se foloseste scalerul si modelul din ultima antrenare.
    """
    seq_len = hparams['seq_len']
    hidden_size = hparams['hidden_size']
    num_layers = hparams['num_layers']
    dropout = hparams['dropout']
    fc_size = hparams['fc_size']
    lr = hparams['learning_rate']
    batch_size = hparams['batch_size']
    n_features = X_all.shape[1]

    y_vals = y_all.values

    scaler_X = RobustScaler()
    scaler_y = StandardScaler(with_mean=False)

    all_predictions = []
    all_real = []
    
    # Modelul este instantiat o singura data si tinut in memorie pentru zilele de non-training
    model = GRUModel(n_features, hidden_size, num_layers, dropout, fc_size).to(DEVICE)

    for t in range(test_start_idx, test_end_idx):
        days_tested = t - test_start_idx

        # Re-fit scaler si antrenam modelul la fiecare 7 zile
        if days_tested % 7 == 0:
            # Fit scaler pe toata istoria PANA in ziua t (exclusiv)
            # Observatie: .iloc[:t] include instantele 0, 1, ..., t-1
            X_train_full = X_all.iloc[:t].values
            y_train_full = y_all.iloc[:t].values.reshape(-1, 1)

            scaler_X = RobustScaler()
            scaler_y = StandardScaler(with_mean=False)
            
            # Identificam limita pt fit-ul scaler-ului (excludem datele de validare din early-stopping)
            train_limit_idx = len(X_train_full) - CROSS_VAL_SIZE
            if train_limit_idx > 0:
                scaler_X.fit(X_train_full[:train_limit_idx])
                scaler_y.fit(y_train_full[:train_limit_idx])
            else:
                scaler_X.fit(X_train_full)
                scaler_y.fit(y_train_full)

            # Transformam istoria pt a crea secventele de antrenare
            X_scaled_hist = scaler_X.transform(X_train_full)
            y_scaled_hist = scaler_y.transform(y_train_full).flatten()

            # Pre-calc secvente
            X_hist_seq, y_hist_seq = create_sequences(X_scaled_hist, y_scaled_hist, seq_len)
            
            # Impartim in antrenare vs validare
            cv_start_idx = len(X_hist_seq) - CROSS_VAL_SIZE
            if cv_start_idx < 1:
                continue

            X_train_seq = X_hist_seq[:cv_start_idx].to(DEVICE)
            y_train_seq = y_hist_seq[:cv_start_idx].to(DEVICE)
            
            X_cv_seq = X_hist_seq[cv_start_idx:].to(DEVICE)
            y_cv_seq = y_hist_seq[cv_start_idx:].to(DEVICE)

            if len(X_cv_seq) < 20:
                print(f"  [AVERTISMENT] Setul de validare are doar {len(X_cv_seq)} secvente (< 20). Early stopping poate fi instabil.")

            train_dataset = TensorDataset(X_train_seq, y_train_seq)
            val_dataset = TensorDataset(X_cv_seq, y_cv_seq)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            if not warm_start and days_tested > 0:
                # Daca nu folosim warm-starting, modelul este reinstantiat de la zero la fiecare re-antrenare
                model = GRUModel(n_features, hidden_size, num_layers, dropout, fc_size).to(DEVICE)

            # Daca e warm start si am avansat deja, antrenam cu mai putine epoci
            epochs_to_train = 10 if (warm_start and days_tested > 0) else 80

            model = train_model(model, train_loader, val_loader, lr, epochs=epochs_to_train, patience=8)

        # Pregatim secventa de test pt ziua t
        # (de la t - seq_len + 1 pana la t, lungime = seq_len)
        X_test_raw = X_all.iloc[t - seq_len + 1 : t + 1].values
        X_test_scaled = scaler_X.transform(X_test_raw)
        X_test_day = torch.FloatTensor(X_test_scaled).unsqueeze(0).to(DEVICE)

        model.eval()
        with torch.no_grad():
            pred_scaled = model(X_test_day).cpu().item()
            pred = scaler_y.inverse_transform([[pred_scaled]])[0][0]

        all_predictions.append(pred)
        all_real.append(y_vals[t])

        done = t - test_start_idx + 1
        total = test_end_idx - test_start_idx
        if done % 25 == 0 or done == 1:
            print(f"  Progres: {done}/{total} zile completate")

    return np.array(all_predictions), np.array(all_real)


# ===== 7. OPTUNA TUNING =====

def objective(trial):
    hparams = {
        'seq_len': trial.suggest_int('seq_len', 10, 60),
        'hidden_size': trial.suggest_int('hidden_size', 32, 128, step=16),
        'num_layers': trial.suggest_int('num_layers', 1, 3),
        'dropout': trial.suggest_float('dropout', 0.1, 0.5),
        'fc_size': trial.suggest_int('fc_size', 16, 64, step=16),
        'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
    }

    n_splits = 5
    tss = TimeSeriesSplit(n_splits)
    n_features = X_tune.shape[1]

    all_predictions = []
    all_real = []

    for fold, (train_index, test_index) in enumerate(tss.split(X_tune)):
        X_train_full = X_tune.iloc[train_index]
        y_train_full = y_tune.iloc[train_index]
        X_test_fold = X_tune.iloc[test_index]
        y_test_fold = y_tune.iloc[test_index]

        cross_val_size = int(len(X_train_full) * 0.15)
        X_train = X_train_full.iloc[:-cross_val_size]
        y_train = y_train_full.iloc[:-cross_val_size]
        X_cross_val = X_train_full.iloc[-cross_val_size:]
        y_cross_val = y_train_full.iloc[-cross_val_size:]

        # Scalare
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_cv_scaled = scaler.transform(X_cross_val)
        X_test_scaled = scaler.transform(X_test_fold)
        
        scaler_y = StandardScaler(with_mean=False)
        y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_cv_scaled = scaler_y.transform(y_cross_val.values.reshape(-1, 1)).flatten()
        y_test_scaled = scaler_y.transform(y_test_fold.values.reshape(-1, 1)).flatten()

        # Secvente de train
        X_tr_seq, y_tr_seq = create_sequences(X_train_scaled, y_train_scaled, hparams['seq_len'])
        # Secvente de CV - overlap de (seq_len - 1)
        overlap = hparams['seq_len'] - 1
        X_cv_combined = np.vstack([X_train_scaled[-overlap:], X_cv_scaled])
        y_cv_combined = np.concatenate([y_train_scaled[-overlap:], y_cv_scaled])
        X_cv_seq, y_cv_seq = create_sequences(X_cv_combined, y_cv_combined, hparams['seq_len'])

        # Secvente de test - context din antrenare + CV cu overlap de (seq_len - 1)
        X_train_cv_scaled = np.vstack([X_train_scaled, X_cv_scaled])
        y_train_cv_scaled = np.concatenate([y_train_scaled, y_cv_scaled])
        X_test_combined = np.vstack([X_train_cv_scaled[-overlap:], X_test_scaled])
        y_test_combined = np.concatenate([y_train_cv_scaled[-overlap:], y_test_scaled])
        X_te_seq, y_te_seq = create_sequences(X_test_combined, y_test_combined, hparams['seq_len'])

        # Sanity check: ne asiguram ca targeturile de intersectie (overlap) raman necalculate ca teste reale
        assert len(y_te_seq) == len(y_test_scaled), "Leakage de target! Numarul de teste din secventa difera de fold-ul real."

        if len(X_tr_seq) == 0 or len(X_cv_seq) == 0 or len(X_te_seq) == 0:
            continue

        train_loader = DataLoader(TensorDataset(X_tr_seq, y_tr_seq), batch_size=hparams['batch_size'], shuffle=True)
        val_loader = DataLoader(TensorDataset(X_cv_seq, y_cv_seq), batch_size=hparams['batch_size'], shuffle=False)

        model = GRUModel(n_features, hparams['hidden_size'], hparams['num_layers'],
                         hparams['dropout'], hparams['fc_size']).to(DEVICE)
        model = train_model(model, train_loader, val_loader, hparams['learning_rate'], epochs=80, patience=10)

        # Predictie pe test fold
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(X_te_seq.to(DEVICE)).cpu().numpy()
            y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_real_unscaled = scaler_y.inverse_transform(y_te_seq.numpy().reshape(-1, 1)).flatten()

        fold_da = np.mean((np.sign(y_pred) == np.sign(y_real_unscaled)) & (y_real_unscaled != 0)) * 100
        trial.report(fold_da, fold)
        if trial.should_prune():
            raise optuna.TrialPruned()

        all_predictions.extend(y_pred.tolist())
        all_real.extend(y_real_unscaled.tolist())

    if len(all_predictions) == 0:
        return 0.0

    pred_dir = np.sign(np.array(all_predictions))
    real_dir = np.sign(np.array(all_real))
    return np.mean((pred_dir == real_dir) & (real_dir != 0)) * 100


# ===== 8. MAIN =====

if __name__ == "__main__":
    # # --- 1. Tuning ---
    # print("Se initializeaza Optuna pentru hyperparameter tuning GRU...")
    # study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
    # study.optimize(objective, n_trials=50)
    # print("\n" + "=" * 40)
    # print("Tuning Complet! Cele mai bune rezultate:")
    # print("=" * 40)
    # print(f"Cel mai bun DA: {study.best_value:.2f}%")
    # print("Cei mai buni hiperparametri:")
    # for key, value in study.best_params.items():
    #     print(f"    '{key}': {value},")

    # --- 2. Evaluare Finala pe setul held-out (Expanding Window, zi cu zi) ---
    best_hparams = {
        'seq_len': 44,
        'hidden_size': 112,
        'num_layers': 1,
        'dropout': 0.1273627592896265,
        'fc_size': 32,
        'learning_rate': 0.00012687374742278182,
        'batch_size': 16,
    }

    print("\nEvaluare finala cu Expanding Window pe setul held-out (GRU)...")
    print(f"Se antreneaza modelul GRU pe toate datele disponibile pentru fiecare din cele {len(X_test_final)} zile de test...")
    print(f"Hiperparametri: {best_hparams}")

    y_pred, y_real = train_and_predict_expanding(
        X, y,
        test_start_idx=split_index,
        test_end_idx=len(X),
        hparams=best_hparams,
        warm_start=True
    )

    test_indices = X_test_final.index[:len(y_pred)]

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

    final_mape = mean_absolute_percentage_error(results['actual_price'], results['predicted_price']) * 100

    # Baseline
    naive_mae = mean_absolute_error(y_real, np.zeros(len(y_real)))

    # Directional Accuracy
    pred_direction = np.sign(y_pred)
    real_direction = np.sign(y_real)
    directional_accuracy = np.mean((pred_direction == real_direction) & (real_direction != 0)) * 100

    print("\n" + "=" * 40)
    print("REZULTATE FINALE - GRU EXPANDING WINDOW (HELD-OUT)")
    print("=" * 40)
    print(f"Perioada test: {test_indices[0].date()} -> {test_indices[-1].date()} ({len(y_pred)} zile)")
    print(f"MAE Global: {final_mae:.5f}")
    print(f"MAE Naive: {naive_mae:.5f}")
    print(f"RMSE Global: {final_rmse:.5f}")
    print(f"MAPE Global: {final_mape:.2f}%")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    # Plot: Pret Real vs Pret Prezis
    plt.figure(figsize=(14, 6))
    plt.plot(results.index, results['actual_price'], label='Pret Real', linewidth=1)
    plt.plot(results.index, results['predicted_price'], label='Pret Prezis', linewidth=1, alpha=0.7)
    plt.xlabel('Data')
    plt.ylabel('Pret ETH (USD)')
    plt.title('GRU Expanding Window: Pret Real vs Pret Prezis (Held-Out)')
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
    plt.title('GRU Expanding Window: Log Return Real vs Prezis (Held-Out)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
