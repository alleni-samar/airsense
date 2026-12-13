"""
preprocess.py : Phase 3 d'AirSense.
Nettoie data/raw/<ville>_raw.csv et écrit data/processed/<ville>_clean.csv.

Usage :
    python src/preprocess.py --city tunis
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Noms alignés sur le dictionnaire de données du cahier des charges
RENAME = {
    "time": "datetime",
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "surface_pressure": "pressure",
}

# Seuils physiques (min, max) : au-delà, la mesure est impossible
PHYSICAL_LIMITS = {
    "pm2_5": (0, 1000),        # µg/m³
    "pm10": (0, 1500),         # µg/m³
    "temperature": (-30, 60),  # °C
    "humidity": (0, 100),      # %
    "wind_speed": (0, 60),     # m/s
    "wind_direction": (0, 360),  # degrés
    "pressure": (850, 1100),   # hPa
    "precipitation": (0, 200),  # mm par heure
}
MAX_GAP_HOURS = 6  # on ne comble que les trous de 6 h ou moins


def load_raw(city: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / f"{city}_raw.csv", parse_dates=["time"])
    return df.rename(columns=RENAME)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)
    df = df.drop_duplicates(subset="datetime", keep="first")
    print(f"Doublons supprimés : {n_before - len(df)}")
    return df


def complete_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """Impose une grille horaire complète : les heures absentes deviennent des NaN."""
    df = df.sort_values("datetime").set_index("datetime")
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", name="datetime")
    n_missing_hours = len(full_index) - len(df)
    print(f"Heures absentes de la grille : {n_missing_hours}")
    return df.reindex(full_index)


def apply_physical_limits(df: pd.DataFrame) -> pd.DataFrame:
    """Valeurs physiquement impossibles -> NaN (puis traitées comme des manquantes)."""
    for col, (low, high) in PHYSICAL_LIMITS.items():
        invalid = df[col].notna() & ~df[col].between(low, high)
        if invalid.sum() > 0:
            print(f"  {col} : {invalid.sum()} valeurs hors [{low}, {high}] -> NaN")
        df.loc[invalid, col] = np.nan
    return df


def report_iqr_outliers(df: pd.DataFrame, cols=("pm2_5", "pm10")) -> None:
    """Détecte les valeurs extrêmes par IQR, SANS les supprimer (voir explication)."""
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        upper = q3 + 1.5 * (q3 - q1)
        n = (df[col] > upper).sum()
        print(f"  {col} : seuil IQR = {upper:.1f} µg/m³ -> {n} pics ({n / len(df):.1%})")


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolation temporelle limitée aux petits trous."""
    return df.interpolate(method="time", limit=MAX_GAP_HOURS, limit_direction="both")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nettoyage des données AirSense")
    parser.add_argument("--city", default="tunis")
    args = parser.parse_args()

    df = load_raw(args.city)
    print(f"Données brutes : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    df = remove_duplicates(df)
    df = complete_time_index(df)

    print("Contrôle des seuils physiques :")
    df = apply_physical_limits(df)

    print("Valeurs extrêmes (IQR, signalées seulement) :")
    report_iqr_outliers(df)

    n_na_before = int(df.isna().sum().sum())
    df = fill_missing(df)
    n_na_after = int(df.isna().sum().sum())
    print(f"Valeurs manquantes : {n_na_before} avant -> {n_na_after} après interpolation")

    df = df.astype("float64")  # typage uniforme des colonnes numériques
    rate = df.isna().mean().max() * 100
    status = "OK" if rate < 1 else "ATTENTION : au-dessus du seuil de 1 %"
    print(f"Taux max de manquantes par colonne : {rate:.2f} % ({status})")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{args.city}_clean.csv"
    df.to_csv(out)  # l'index datetime est sauvegardé
    print(f"\nSauvegardé : {out} ({df.shape[0]} lignes)")


if __name__ == "__main__":
    main()