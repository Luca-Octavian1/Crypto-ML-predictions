import pandas as pd
import numpy as np

df = pd.read_csv("ModelFinal/btc_xgb_predictions.csv", index_col=0, parse_dates=True)

# Selectăm primele 10 coloane (care conțin probabilitățile de creștere de la cele 10 modele)
prob_cols = df.columns[:10]

# Calculăm media probabilităților pentru fiecare rând (folosită pentru tie-break)
df['mean_prob_up'] = df[prob_cols].mean(axis=1)

# Modelăm votarea fiecărui algoritm: 1 dacă prob > 0.5, altfel -1
votes = np.where(df[prob_cols] > 0.5, 1, -1)

# Suma voturilor pe fiecare rând:
# E.g. dacă 6 votează "1" și 4 "-1", suma va fi +2.
# Dacă 5 votează "1" și 5 "-1", suma va fi 0 (egalitate).
df['vote_sum'] = votes.sum(axis=1)

# Logica de decizie: 
# Dacă suma voturilor nu e 0, semnul sumei ne dă decizia majorității (1 sau -1)
# Dacă suma e 0 (egalitate 5 la 5), decidem după media probabilităților tuturor algoritmilor
df['ensemble_pred'] = np.where(
    df['vote_sum'] != 0, 
    np.sign(df['vote_sum']), 
    np.where(df['mean_prob_up'] > 0.5, 1, -1)
)

# Calculăm Acuratețea Direcțională (DA)
correct_predictions = (df['ensemble_pred'] == df['real_direction']).sum()
total_predictions = len(df)
da = correct_predictions / total_predictions

print(f"Detalii ansamblu (primele 5 rânduri):")
print(df[['mean_prob_up', 'vote_sum', 'ensemble_pred', 'real_direction']].head())
print("\n" + "="*40)
print(f"Predictii corecte: {correct_predictions} din {total_predictions}")
print(f"Acuratete Directionala (DA) Ansamblu: {da * 100:.2f}%")
print("="*40)