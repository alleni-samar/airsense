import requests
import pandas as pd

LAT, LON = 36.8065, 10.1815   # Tunis
START, END = "2025-01-01", "2025-12-31"

# --- Pollution ---
url_air = "https://air-quality-api.open-meteo.com/v1/air-quality"
params_air = {
    "latitude": LAT, "longitude": LON,
    "hourly": "pm2_5,pm10",
    "start_date": START, "end_date": END,
    "timezone": "Africa/Tunis",
}
r = requests.get(url_air, params=params_air, timeout=60)
print("Pollution -> statut HTTP :", r.status_code)
if r.ok:
    df = pd.DataFrame(r.json()["hourly"])
    print("Lignes :", len(df))
    print("Premières lignes :")
    print(df.head())
    print("Valeurs manquantes :")
    print(df.isna().sum())
    print("Période réelle :", df["time"].min(), "->", df["time"].max())
else:
    print("Erreur :", r.text)

# --- Météo ---
url_meteo = "https://archive-api.open-meteo.com/v1/archive"
params_meteo = {
    "latitude": LAT, "longitude": LON,
    "start_date": START, "end_date": END,
    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure,precipitation",
    "timezone": "Africa/Tunis",
}
r2 = requests.get(url_meteo, params=params_meteo, timeout=60)
print("\nMétéo -> statut HTTP :", r2.status_code)
if r2.ok:
    dfm = pd.DataFrame(r2.json()["hourly"])
    print("Lignes :", len(dfm))
    print(dfm.isna().sum())
else:
    print("Erreur :", r2.text)