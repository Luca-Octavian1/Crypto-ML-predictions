# Bitcoin Next-Day Price Prediction: NAR vs. NARX

> A comparative Bachelor's Thesis study (_"Tehnici de Machine Learning pentru predicția prețului criptomonedelor"_) evaluating **XGBoost**, **GRU**, and **LSTM** for next-day Bitcoin return and price forecasting in both **Autoregressive (NAR)** and **Multivariate (NARX)** setups.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189FDD)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-3B82F6)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TimeSeriesSplit%20%26%20Scaling-F7931E?logo=scikitlearn&logoColor=white)

---

## 1. Overview

In 2025, the cryptocurrency market reached roughly **3 trillion USD** in capitalization, with **Bitcoin (BTC)** holding a **57.4%** market share. Because crypto markets alternate between periods of efficiency and inefficiency, this project tests whether ML/DL models can capture short-term patterns to outperform a **Naive (Random Walk / Buy & Hold)** baseline.

- **Two formulations:** **NAR** (historical BTC log returns only) vs. **NARX** (adding derivatives, sentiment, volatility, technical, and macroeconomic indicators).
- **Three architectures:** **XGBoost**, **GRU**, and **LSTM** — both recurrent neural architectures integrate a **General Luong Attention** mechanism to weight past timesteps.
- **Evaluation:** Expanding-window validation, leakage-free scaling, walk-forward retraining, multi-seed robustness testing for Deep Learning, and a Long/Short trading simulation.

---

## 2. Dataset & Feature Engineering

- **Period & Size:** Daily `BTC-USD` data from **Jan 1, 2021 – Jan 31, 2026** (1,857 raw rows → **1,849** AR rows and **1,837** Multivariate rows after lagging/rolling windows).
- **Data Sources (`data_extract_BTC.py`):** Yahoo Finance (`BTC-USD` OHLCV, S&P 500 `^GSPC`), Alternative.me (Fear & Greed Index), Binance Futures (`BTCUSDT` daily mean funding rate), and Coinalyze (aggregated perpetual Open Interest). Missing non-trading days are filled via `ffill`/`bfill`.
- **Target Variable:** Next-day logarithmic return, $r_{t+1} = \ln(\text{Close}_{t+1} / \text{Close}_t)$, verified stationary via the **Augmented Dickey-Fuller (ADF)** test (`Tests_plots/adf.py`). Predicted closing prices are reconstructed as $\widehat{\text{Close}}_{t+1} = \text{Close}_t \cdot e^{\hat{r}_{t+1}}$.
- **Features & Selection:**
  - _NAR:_ 7-day lookback of BTC `log_return`.
  - _NARX:_ 32 engineered features (price/range, volume, EWMA volatility, funding rate, Open Interest change, Fear & Greed, scale-invariant MACD, RSI-14, Bollinger %B, S&P 500 log return, plus lags and 7-day rolling stats). Using Spearman correlation and XGBoost gain importance, the final multivariate subset was narrowed to **6 core signals**: `log_return`, `daily_range`, `oi_change`, `fng_value`, `funding_rate`, and `ewma_vol_7d` (7-day sequences for GRU/LSTM; 20 lagged/rolling features for XGBoost).
- **Scaling:** `RobustScaler` fit strictly inside each expanding training window to avoid data leakage.

---

## 3. Methodology & Models

- **Chronological 80% / 20% Split:** Jan 2021 – Jan 2025 for tuning/CV; **Jan 26, 2025 – Jan 30, 2026** held-out test set (370 days AR / 368 days Multivariate).
- **Hyperparameter Tuning (Optuna + 5-Fold `TimeSeriesSplit`, minimizing MAE):**
  - _XGBoost:_ 200 trials with early stopping (`50` rounds).
  - _GRU & LSTM:_ 10 independent Optuna studies (50 trials each, `MedianPruner`) producing 10 candidate configs, validated across 5 fixed seeds on the last CV fold (`S6`) to pick stable final hyperparameters.
- **Walk-Forward Out-of-Sample Testing (7-day lookback for all models):**

| Model                | Framework | Key Setup                                                                                   | Walk-Forward Retraining     | Stability              |
| :------------------- | :-------- | :------------------------------------------------------------------------------------------ | :-------------------------- | :--------------------- |
| **Naive (Baseline)** | NumPy     | Random walk ($\hat{r}_{t+1} = 0$); Buy & Hold benchmark                                     | N/A                         | Deterministic          |
| **XGBoost**          | `xgboost` | Gradient-boosted trees (`reg:squarederror`), early stopping (last 55 days)                  | **Daily** (step = 1)        | Deterministic          |
| **GRU**              | `PyTorch` | Single-layer `GRU` + Dropout + Linear head; `Adam`, L2, `ReduceLROnPlateau`, early stopping | **Every 7 days** (step = 7) | Mean over **10 seeds** |
| **LSTM**             | `PyTorch` | Single-layer `LSTM` + Dropout + Linear head; same training loop as GRU                      | **Every 7 days** (step = 7) | Mean over **10 seeds** |

---

## 4. Results & Evaluation

Evaluated on the held-out test period (**Jan 2025 – Jan 2026**). GRU and LSTM figures are averaged across **10 fixed random seeds**.

### Prediction Error & Directional Accuracy

| Model            | Variant     | MAE (log-return) | RMSE (log-return) | MAPE (close price) |    DA (%)    |
| :--------------- | :---------- | :--------------: | :---------------: | :----------------: | :----------: |
| Naive (Baseline) | Random Walk |    `0.01552`     |     `0.02183`     |      `1.55%`       |      —       |
| **XGBoost**      | **NAR**     |  **`0.01549`**   |   **`0.02179`**   |    **`1.55%`**     | **`52.16%`** |
| GRU              | NAR         |    `0.01569`     |     `0.02195`     |      `1.57%`       |   `48.19%`   |
| LSTM             | NAR         |    `0.01567`     |     `0.02194`     |      `1.57%`       |   `49.30%`   |
| XGBoost          | NARX        |    `0.01564`     |     `0.02190`     |      `1.57%`       |   `50.00%`   |
| GRU              | NARX        |    `0.01629`     |     `0.02264`     |      `1.63%`       |   `49.86%`   |
| LSTM             | NARX        |    `0.01563`     |     `0.02194`     |      `1.57%`       |   `49.27%`   |

### Investment Simulation (1x Long/Short, No Fees)

Daily **1x Long/Short** simulation (100 USD initial capital): Long (+1x) if $\hat{r}_{t+1} > 0$, Short (-1x) otherwise, compared against **Buy & Hold**.

| Model              | Variant  | Mean DA (%)  | DA Std. Dev. |  Mean Return  | Return Std. Dev. | Return Range (10 seeds) |
| :----------------- | :------- | :----------: | :----------: | :-----------: | :--------------: | :---------------------: |
| Naive (Buy & Hold) | Baseline |      —       |      —       |   `-23.43%`   |        —         |            —            |
| **XGBoost**        | **NAR**  | **`52.16%`** |      —       | **`+16.04%`** |        —         |      Deterministic      |
| GRU                | NAR      |   `48.19%`   |   `1.54%`    |   `-0.28%`    |     `26.31%`     |  `[-42.66%, +35.65%]`   |
| LSTM               | NAR      |   `49.30%`   |   `1.92%`    |   `+13.28%`   |     `28.55%`     |  `[-25.25%, +58.17%]`   |
| **XGBoost**        | **NARX** |   `50.00%`   |      —       | **`+16.30%`** |        —         |      Deterministic      |
| GRU                | NARX     |   `49.86%`   |   `2.54%`    |   `+13.02%`   |     `38.18%`     |  `[-31.81%, +64.91%]`   |
| LSTM               | NARX     |   `49.27%`   |   `1.27%`    |   `-18.17%`   |     `28.24%`     |  `[-53.24%, +43.32%]`   |

### Visual Comparisons

![XGBoost Log Return Comparison](Tests_plots/xgboost_log_return_comparison.png)

![XGBoost AR Investment Comparison](Tests_plots/xgboost_ar_investment_comparison.png)

<details>
<summary><strong>More plots (Close Price &amp; GRU / LSTM comparisons)</strong></summary>

- **XGBoost Close Price:** ![XGBoost Close Price](Tests_plots/xgboost_close_price_comparison.png)
- **LSTM Log Return:** ![LSTM Log Return](Tests_plots/lstm_log_return_comparison.png)
- **LSTM Close Price:** ![LSTM Close Price](Tests_plots/lstm_close_price_comparison.png)
- **GRU Log Return:** ![GRU Log Return](Tests_plots/gru_log_return_comparison.png)
- **GRU Close Price:** ![GRU Close Price](Tests_plots/gru_close_price_comparison.png)

</details>

---

## 5. Key Takeaways

- **XGBoost NAR was the strongest overall model:** The only model to beat the Naive baseline on both MAE (`0.01549` vs. `0.01552`) and RMSE (`0.02179` vs. `0.02183`), achieving the top DA (`52.16%`) and a deterministic **+16.04%** return vs. **-23.43%** Buy & Hold.
- **Exogenous features (NARX) only clearly helped GRU:** Multivariate inputs improved GRU's DA (`48.19% → 49.86%`) and mean return (`-0.28% → +13.02%`), while adding noise for XGBoost and degrading LSTM returns (`+13.28% → -18.17%`).
- **High variance in Deep Learning:** GRU and LSTM returns varied heavily across random seeds (`std. dev. 26%–38%`), confirming the importance of multi-seed evaluation on noisy financial time series.

---

## 6. Project Structure

```text
.
├── data_extract_BTC.py         # Fetches & merges BTC OHLCV, derivatives, sentiment, and S&P 500 data
├── all_predictions.csv         # Aggregated test predictions (log return & close price) for all models
├── col_list.txt                # Reference list of candidate engineered features
├── Data/                       # Raw source CSVs and merged daily dataset (btc_final.csv)
├── AR/                         # Autoregressive (NAR) pipeline
│   ├── ar_dataset.py           # Builds AR/ar_dataset.csv (7-day lagged log returns)
│   ├── XGBoost.py              # Optuna tuning & daily walk-forward XGBoost training/evaluation
│   ├── GRU.py                  # Robustness tuning & 7-day walk-forward PyTorch GRU evaluation
│   ├── LSTM.py                 # Robustness tuning & 7-day walk-forward PyTorch LSTM evaluation
│   ├── Tuning_results/         # Multi-iteration Optuna tuning logs
│   └── Test_results/           # 10-seed test evaluation logs
├── Multivariate/               # Multivariate (NARX) pipeline
│   ├── mltv_dataset.py         # Builds Multivariate/mltv_dataset.csv (32 engineered features)
│   ├── XGBoost.py              # Optuna tuning, feature importance & daily walk-forward evaluation
│   ├── GRU.py                  # Robustness tuning & 7-day walk-forward PyTorch GRU evaluation
│   ├── LSTM.py                 # Robustness tuning & 7-day walk-forward PyTorch LSTM evaluation
│   ├── Tuning_results/         # Multi-iteration Optuna tuning logs
│   └── Test_results/           # 10-seed test evaluation logs
└── Tests_plots/                # ADF tests, Spearman correlation, EDA scripts & comparison plots (.png)
```

---

## 7. Tech Stack & Getting Started

**Tech Stack:** Python 3.11+ · PyTorch · XGBoost · scikit-learn · Optuna · pandas · NumPy · statsmodels · yfinance · Matplotlib · Seaborn

```bash
git clone https://github.com/Luca-Octavian1/Crypto-ML-predictions.git
cd Crypto-ML-predictions
pip install pandas numpy scikit-learn xgboost torch optuna statsmodels yfinance requests matplotlib seaborn
```

Run scripts from the **repository root** (pre-built datasets are already in `Data/`, `AR/`, and `Multivariate/`):

```bash
# Run model evaluations (uncomment tuning / multi-seed functions in __main__ if needed)
python AR/XGBoost.py
python AR/GRU.py
python AR/LSTM.py
python Multivariate/XGBoost.py
python Multivariate/GRU.py
python Multivariate/LSTM.py

# Generate comparison plots
python Tests_plots/plot_comparisons.py
```

---

## 8. Limitations & Future Work

- **Trading Costs:** Incorporate realistic exchange fees, funding costs, slippage, and return-threshold filtering into the backtest.
- **Reducing DL Variance:** Explore evolutionary hyperparameter optimization for GRU/LSTM and multi-seed ensembling.
- **Rigor & Horizon:** Establish a stricter mathematical/risk framework (Sharpe ratio, max drawdown, probabilistic intervals) and test multi-step horizons or hybrid architectures.
