import pandas as pd
import os

btc_path = "v2/btc_gru_dataset_v2.csv"

# Ne asigurăm că calea este corectă indiferent de unde rulăm scriptul
if not os.path.exists(btc_path):
    btc_path = "../" + btc_path

# Importăm dataframe-ul

df = pd.read_csv(btc_path, index_col=0, parse_dates=True)
    
    # Afișăm numărul de linii și coloane
print(f"Număr de linii: {df.shape[0]}")
print(f"Număr de coloane: {df.shape[1]}")
    
    
    
