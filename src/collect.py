"""
collect.py : Phase 2 d'AirSense.
Collecte la pollution et la météo (Open-Meteo), les fusionne et les
sauvegarde en CSV dans data/raw/.

Usage :
    python src/collect.py --city tunis --start 2024-01-01 --end 2025-12-31
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

# --- Configuration -----------------------------------------------------------
CITIES = {  # nom : (latitude, longitude)
    "tunis": (36.8065, 10.1815),
    "sfax": (34.7406, 10.7603),
    "sousse": (35.8256, 10.6084),
}
URL_AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
URL_METEO = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Africa/Tunis"  # fuseau unique pour les deux sources
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


# --- Extract -----------------------------------------------------------------
def fetch_json(url: str, params: dict, retries: int = 3, timeout: int = 60) -> dict:
    """Appelle une API avec délai d'attente et nouvelles tentatives."""
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()  # lève une erreur si HTTP 4xx/5xx
            return response.json()
        except requests.RequestException as err:
            print(f"  Tentative {attempt}/{retries} échouée : {err}")
            if attempt < retries:
                time.sleep(2 ** attempt)  # attente 2 s, puis 4 s...
    raise RuntimeError(f"API injoignable : {url}")


def fetch_air(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": "pm2_5,pm10",
        "start_date": start, "end_date": end,
        "timezone": TIMEZONE,
    }
    return pd.DataFrame(fetch_json(URL_AIR, params)["hourly"])


def fetch_weather(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ("temperature_2m,relative_humidity_2m,wind_speed_10m,"
                   "wind_direction_10m,surface_pressure,precipitation"),
        "start_date": start, "end_date": end,
        "timezone": TIMEZONE,
        "wind_speed_unit": "ms",  # vent en m/s (par défaut l'API donne des km/h)
    }
    return pd.DataFrame(fetch_json(URL_METEO, params)["hourly"])


# --- Transform minimal (la vraie transformation sera en phase 3) --------------
def merge_sources(air: pd.DataFrame, meteo: pd.DataFrame) -> pd.DataFrame:
    """Fusionne pollution et météo sur l'horodatage."""
    for df in (air, meteo):
        df["time"] = pd.to_datetime(df["time"])
    return pd.merge(air, meteo, on="time", how="inner", validate="one_to_one")


# --- Load --------------------------------------------------------------------
def save_raw(df: pd.DataFrame, name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collecte des données AirSense")
    parser.add_argument("--city", default="tunis", choices=CITIES.keys())
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()

    lat, lon = CITIES[args.city]
    print(f"Collecte pour {args.city} ({lat}, {lon}) : {args.start} -> {args.end}")

    air = fetch_air(lat, lon, args.start, args.end)
    meteo = fetch_weather(lat, lon, args.start, args.end)
    print(f"Pollution : {len(air)} lignes | Météo : {len(meteo)} lignes")

    merged = merge_sources(air, meteo)
    path = save_raw(merged, f"{args.city}_raw")

    print(f"\nFusion : {len(merged)} lignes, {merged.shape[1]} colonnes -> {path}")
    print("Valeurs manquantes :\n", merged.isna().sum())
    print("Période :", merged["time"].min(), "->", merged["time"].max())


if __name__ == "__main__":
    main()