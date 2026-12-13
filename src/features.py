"""
features.py : construction des variables explicatives et de la cible (phase 5).
Règle d'or : à l'instant t, on n'utilise QUE des informations connues à t ou avant.
"""
import numpy as np
import pandas as pd

HORIZON = 24                      # on prédit PM2.5 dans 24 h
LAGS = [1, 3, 6, 12, 24, 48]      # choisis d'après l'autocorrélation
WINDOWS = [3, 6, 24]              # moyennes glissantes (heures)
TARGET = "target_pm2_5_24h"
WEATHER = ["temperature", "humidity", "wind_speed", "pressure", "precipitation"]


def build_features(df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Pollution actuelle et passée
    out["pm2_5"] = df["pm2_5"]
    out["pm10"] = df["pm10"]
    for lag in LAGS:
        out[f"pm2_5_lag_{lag}"] = df["pm2_5"].shift(lag)       # shift positif = passé
    for w in WINDOWS:
        out[f"pm2_5_mean_{w}h"] = df["pm2_5"].rolling(w).mean()  # fenêtre vers le passé

    # Météo à l'instant t
    for col in WEATHER:
        out[col] = df[col]
    angle = np.deg2rad(df["wind_direction"])   # 359° et 1° sont voisins : sin/cos
    out["wind_dir_sin"] = np.sin(angle)
    out["wind_dir_cos"] = np.cos(angle)

    # Heure (cyclique) : même heure à t et à t+24 h
    hour = df.index.hour
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Calendrier du jour PRÉDIT (connu à l'avance, donc pas de fuite)
    target_time = df.index + pd.Timedelta(hours=HORIZON)
    out["month"] = target_time.month
    out["dayofweek"] = target_time.day_of_week
    out["is_weekend"] = (target_time.day_of_week >= 5).astype(int)

    # Cible : PM2.5 dans 24 h (shift négatif = futur, uniquement pour la cible)
    if with_target:
        out[TARGET] = df["pm2_5"].shift(-HORIZON)

    return out.dropna()


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "data" / "processed" / "tunis_clean.csv"
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    data = build_features(df)

    print("Forme :", data.shape)
    print("Colonnes :", list(data.columns))
    print("Lignes perdues (début et fin de série) :", len(df) - len(data))

    # Contrôles anti-fuite : la cible et un lag pointent vers les bonnes heures
    t = data.index[1000]
    assert data.loc[t, TARGET] == df.loc[t + pd.Timedelta(hours=24), "pm2_5"]
    assert data.loc[t, "pm2_5_lag_24"] == df.loc[t - pd.Timedelta(hours=24), "pm2_5"]
    print("Contrôles anti-fuite : OK")