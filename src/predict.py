"""
predict.py : prévision PM2.5 à +24 h (phase 6).

Usage :
    python src/predict.py --source local   # données locales (hors ligne)
    python src/predict.py --source api     # dernières données Open-Meteo
    python src/predict.py                  # API, avec repli local si elle échoue
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import requests

import estimators  # noqa: F401  (nécessaire pour recharger le modèle sauvegardé)
from collect import CITIES, TIMEZONE
from features import build_features
from preprocess import RENAME

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"

URL_AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
URL_METEO = "https://api.open-meteo.com/v1/forecast"
HISTORY_DAYS = 4   # 96 h d'historique : le plus long lag est de 48 h

# Seuils d'alerte en µg/m³ : (limite haute, niveau, couleur).
# PROPOSITION de départ (valeur guide OMS 24 h = 15 ; seuil 35 courant dans les normes).
# À vérifier sur les sites officiels et à citer dans le rapport.
ALERT_LEVELS = [
    (15, "Bon", "#2e9e5b"),
    (35, "Moyen", "#f0a030"),
    (float("inf"), "Mauvais", "#d64545"),
]


def alert_level(pm25: float) -> tuple[str, str]:
    for limit, label, color in ALERT_LEVELS:
        if pm25 <= limit:
            return label, color


def fetch_recent_api(city: str) -> pd.DataFrame:
    """Derniers jours de pollution et de météo depuis l'API (timeouts courts)."""
    lat, lon = CITIES[city]
    common = {"latitude": lat, "longitude": lon, "timezone": TIMEZONE,
              "past_days": HISTORY_DAYS, "forecast_days": 1}

    air = requests.get(URL_AIR, params={**common, "hourly": "pm2_5,pm10"}, timeout=(5, 20))
    air.raise_for_status()
    meteo = requests.get(URL_METEO, params={
        **common, "wind_speed_unit": "ms",
        "hourly": ("temperature_2m,relative_humidity_2m,wind_speed_10m,"
                   "wind_direction_10m,surface_pressure,precipitation"),
    }, timeout=(5, 20))
    meteo.raise_for_status()

    df = pd.merge(pd.DataFrame(air.json()["hourly"]),
                  pd.DataFrame(meteo.json()["hourly"]), on="time", how="inner")
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns=RENAME).set_index("datetime")

    # On ne garde que le passé : l'API renvoie aussi des heures à venir
    now = pd.Timestamp.now(tz=TIMEZONE).floor("h").tz_localize(None)
    return df[df.index <= now].dropna().astype("float64")


def load_local_recent(city: str, n_hours: int = 120) -> pd.DataFrame:
    """Mode secours : les dernières heures du fichier nettoyé."""
    path = ROOT / "data" / "processed" / f"{city}_clean.csv"
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    return df.tail(n_hours)


def predict_next_24h(city: str = "tunis", source: str = "auto") -> dict:
    bundle = joblib.load(MODEL_PATH)

    used = source
    if source == "local":
        df = load_local_recent(city)
    else:
        try:
            df = fetch_recent_api(city)
            used = "api"
        except (requests.RequestException, KeyError, ValueError) as err:
            if source == "api":
                raise
            print(f"API indisponible ({type(err).__name__}) : bascule sur les données locales")
            df = load_local_recent(city)
            used = "local"

    feats = build_features(df, with_target=False)
    if feats.empty:
        raise RuntimeError("Historique trop court pour construire les variables")

    last = feats.iloc[[-1]]                       # la dernière heure disponible
    pred = max(float(bundle["model"].predict(last[bundle["features"]])[0]), 0.0)
    label, color = alert_level(pred)
    t = last.index[0]

    return {
        "city": city,
        "source": used,
        "model": bundle["name"],
        "current_time": t,
        "current_pm25": float(last["pm2_5"].iloc[0]),
        "forecast_time": t + pd.Timedelta(hours=24),
        "forecast_pm25": pred,
        "level": label,
        "color": color,
        "history": df["pm2_5"].tail(96),          # 4 derniers jours, pour la courbe
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prévision PM2.5 à +24 h")
    parser.add_argument("--city", default="tunis", choices=CITIES.keys())
    parser.add_argument("--source", default="auto", choices=["auto", "api", "local"])
    args = parser.parse_args()

    r = predict_next_24h(args.city, args.source)
    print(f"Source des données : {r['source']} | Modèle : {r['model']}")
    print(f"Dernière heure connue : {r['current_time']} -> PM2.5 = {r['current_pm25']:.1f} µg/m³")
    print(f"Prévision pour {r['forecast_time']} : {r['forecast_pm25']:.1f} µg/m³ -> niveau {r['level']}")