import pandas as pd
import os

btc_path = "Multivariate/mltv_dataset.csv"

df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    
    # Afișăm numărul de linii și coloane
print(f"Număr de linii: {df.shape[0]}")
print(f"Număr de coloane: {df.shape[1]}")
    
    
    
